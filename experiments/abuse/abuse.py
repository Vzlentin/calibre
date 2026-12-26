#!/usr/bin/env python3
"""Call every public function of the core with bad input, and list what it does not refuse.

    ./abuse.py                   run every try, and print the faults
    ./abuse.py --seed 7          other random mixes
    ./abuse.py --only replay     the functions whose name starts with `replay`
    ./abuse.py --write           also write the counts into README.md

Each try is a process of its own, with a limit on its time and its memory. The status is 1 when a fault is
not in `FAULTS`, when the core refuses a usual input, or when a function has fewer refusals than its row in
README.md. A fault of `FAULTS` that no try shows any more is only a line in the output.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fnmatch import fnmatchcase
from itertools import zip_longest
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
README = HERE / "README.md"
CPU_SECONDS = 2
WALL_SECONDS = 300
"""Only for a try that waits without work. A busy machine must not turn a slow try into a fault."""
MEMORY_MB = 1000
JOBS = 8
"""Tries at the same time, each with up to `MEMORY_MB`."""
MIXES = 40
"""Random mixes for each setting of a function."""
SEED = 1
"""Gives the counts of README.md."""
NO_TRY = 3
OVER = "over the limit of time or memory"
"""One outcome for both limits: a try can use up both, and the load of the machine says which one comes first."""

ENDED = "wrong: a series that ended before the origin has a forecast as if it ended at the origin"

FAULTS: dict[str, list[tuple[str, ...]]] = {
    "A series that ended gets a forecast": [
        ("forecast", "panel=ended panel=single", ENDED),
        ("BootstrapEnsemble.forecast", "longest=ended", f"{ENDED}, and errors with later origins than its rows"),
    ],
    "A best model without a forecast hides the others": [("combine", "forecasts=hole forecasts=row-missing", "wrong: models with a forecast give none")],
    "The window is too short for the level": [
        ("replay CalibratorStepper.*", "window=1 level=below1", "wrong: the window is too short for the level, so every bound is infinite"),
    ],
    "A long history for MinTShrink": [("fit_reconciler", "origins=year-of-hours", OVER)],
    "A count that is too large": [
        ("*", "horizon=1e9 models=1e9 models=1e15 max_estimators=1e9 max_estimators=1e15 n_boot=1e9 n_boot=1e15 n_boot=max"
         " grid=1e9 grid=1e15 grid=max trees=1e9 trees=1e15 trees=max decisions=1e9 decisions=max", OVER),
        ("forecast", "horizon=1e15", "arena_out_of_memory in forecast"),
        ("PolicyStepper.new rollout rollout_closed_loop", "lead_time=max review=max",
         "integer_overflow in Policy_for_OrderUpTo", "integer_overflow in Policy_for_ProjectedOrderUpTo"),
        ("Timeline.*", "lead_time=max", *(f"integer_overflow in Timeline.{name}" for name in ("new", "settlements", "scored"))),
    ],
    "A position outside of an array": [
        ("Outlook.step", "node=past node=max h=0 h=past h=1e9 h=1e15 h=max",
         *(f"{trap} in {place}" for trap in ("bounds_check", "integer_overflow") for place in ("Outlook.step", "steps_at"))),
    ],
    "Bounds that a user fills himself": [
        ("Bounds.* Outlook.step PolicyStepper.new rollout", "bounds=cells-empty", "bounds_check in Bounds.of"),
        ("Bounds.*", "bounds=cells-short", "wrong: bounds with too few cells give the values of other cells"),
        ("Bounds.last", "bounds=no-origins", "integer_overflow in Bounds.last"),
    ],
    "Sums above the limit of f32": [
        ("rollout RolloutResult.* rollout_closed_loop", "*=high *=limits", "wrong: finite units give a stock that is not finite", "wrong: finite units give a cost that is not finite"),
        ("rollout RolloutResult.* rollout_closed_loop", "holding=1e30 shortage=1e30", "wrong: finite units give a cost that is not finite"),
    ],
    "A level that rounds to 0 or 1": [("UnitCosts.critical_ratio", "holding=* shortage=*", "wrong: a level that `replay` refuses")],
}
"""The titles of README.md, and what the tries show for each: the functions, the inputs that cause it, then the outcomes.

A `*` stands for any text of a function or an input, and an outcome is exact. A try whose inputs are all others is a new
fault, also with a known outcome."""

ROW = re.compile(r"^\| `([\w.]+)` \| (.*?) \| \d* \| (\d*) \| [\d, ]*\|$", re.M)
"""A function of the table in README.md: its name, what it takes and its refusals."""

TOGETHER = (
    ("* method=ConformalPid*", "pending=flipped seed=late"),
    ("* method=RollingSplit", "quantile-set=one score=UpperQuantiles"),
    ("* method=Aci-law", "as-observed=flipped score=Absolute"),
    ("* method=Aci-law", "forecast-floor=tiny power=2 scale=Forecast seed=good"),
    ("* method=OnlineRiskControl", "loss=Linear score=UpperQuantiles"),
    ("* method=Bci*", "scale=Forecast score=UpperQuantiles"),
    ("replay method=RollingSplit", "score=Cqr target=span"),
    ("replay method=RollingSplit", "forecasts=row-short levels=short"),
    ("replay method=RiskControl", "lower=flipped lower-values=equal score=Asymmetric"),
    ("CalibratorStepper.* method=RollingSplit", "delays=empty points=empty"),
    ("combine combiner=ExpWeights loss=Mae", "forecasts=row-short models=one strata=short"),
    ("combine combiner=Weighing", "forecasts=high weight=1e300"),
    ("GlobalForecaster.*", "covariates=empty dates=none lags=none means=none"),
    ("GlobalForecaster.*", "counts=flipped panel=minus"),
    ("GlobalForecaster.forecast loss=*", "panel=equal scaled=flipped"),
    ("Booster.fit loss=Squared", "x=empty y=empty"),
    ("* method=MinTShrink", "history=equal tree=total"),
    ("replay *", "level=tiny seed=good"),
    ("CalibratorStepper.*", "level=tiny seed=good"),
    ("rollout_closed_loop *", "level=tiny seed=good"),
    ("rollout_closed_loop method=ConformalPid policy=OrderUpTo", "holding=1e30 lr=1e30"),
    ("Timeline.*", "default-horizon=flipped lead_time=max"),
)
"""Inputs that are only bad together, by function and setting. No bad value alone reaches these refusals and faults."""

RIGHT_REFUSALS = tuple(f"CalibratorStepper.* method={name}" for name in ("NexCp", "EnbPi", "Spci", "RiskControl"))
"""Usual inputs that the core has to refuse: only `replay` takes these methods."""


@dataclass(frozen=True)
class Try:
    function: str
    words: tuple[str, ...]
    """Inputs that are not the usual ones, as `name=label`."""
    choices: tuple[str, ...]
    offers: dict[str, list[str]]
    """Labels of each choice and input that the try met."""
    met: tuple[str, ...]
    outcome: str
    """`fine`, `refused: REASON`, or what is wrong."""

    @property
    def is_fault(self) -> bool:
        """A refusal of the usual input is one too: it hides every other try of the function."""
        if self.outcome.startswith("refused: "):
            return not self.words and not any(fnmatchcase(self.command, form) for form in RIGHT_REFUSALS)
        return self.outcome != "fine"

    @property
    def is_mix(self) -> bool:
        return any(word.startswith("salt=") for word in self.words)

    @property
    def unusual(self) -> list[str]:
        """The words that turn an input. A `salt` only draws other usual data."""
        return sorted(word for word in self.words if not word.startswith("salt="))

    @property
    def fault(self) -> str:
        """What identifies the fault. A try that hits a limit has no place in the code, so its inputs name it."""
        return f"{self.function}: {self.outcome}" + (f" with {' '.join(self.unusual)}" if self.outcome == OVER else "")

    @property
    def command(self) -> str:
        return " ".join((self.function, *self.choices, *self.words))


def resident_mb(pid: int) -> float:
    done = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(done.stdout or 0) / 1024


def watch(program: Path, words: tuple[str, ...]) -> tuple[str, str | int]:
    """The lines of a run, and its status, or `OVER` when it hit a limit."""
    with tempfile.TemporaryFile("w+") as lines:
        # One thread: with more, tasks race to stop first, and the place of the trap changes from run to run.
        process = subprocess.Popen(
            ["sh", "-c", f'ulimit -t {CPU_SECONDS}; exec "$0" "$@"', program, *words],
            stdout=subprocess.DEVNULL, stderr=lines, env=os.environ | {"BLOOD_THREADS": "1"},
        )
        status: str | int = OVER
        for _ in range(WALL_SECONDS * 50):
            try:
                status = process.wait(0.02)
                break
            except subprocess.TimeoutExpired:
                if resident_mb(process.pid) > MEMORY_MB:
                    status = OVER
                    break
        process.kill()
        process.wait()
        lines.seek(0)
        return lines.read(), status


def run(program: Path, function: str, words: tuple[str, ...]) -> Try | None:
    """One try, `None` when the program has none for the function."""
    text, status = watch(program, (function, *words))
    if status == NO_TRY:
        return None
    offers, choices, turned, met = {}, [], [], []
    for kind, name, label, labels in re.findall(r"^(choice|input) (\S+?)=(\S+) of (.*)$", text, re.M):
        offers[name] = labels.split()
        if kind == "choice":
            choices.append(f"{name}={label}")
        else:
            met.append(name)
            if label != "usual":
                turned.append(f"{name}={label}")
    salt = [word for word in words if word.startswith("salt=")]
    last = text.strip().splitlines()[-1] if text.strip() else ""
    trap = re.search(r"^blood trap: (\w+)(?: in (?:\w+:)?([\w.]+))?", text, re.M)
    place = (trap[2] if trap and trap[2] else "an unknown place").removeprefix("calibre.")
    if isinstance(status, str):
        outcome = status
    elif trap and (trap[1], place) == ("requires_violation", function):
        outcome = "refused: the `requires` of the function"
    elif trap:
        outcome = f"{trap[1]} in {place}"
    elif status == -24 or status == 128 + 24:
        outcome = OVER
    elif status == 0 and (last == "fine" or last.startswith(("refused: ", "wrong: "))):
        outcome = last
    else:
        outcome = f"status {status}: {last}"
    return Try(function, tuple(turned + salt), tuple(choices), offers, tuple(met), outcome)


def smallest(program: Path, found: Try) -> Try:
    """The try with only the inputs that the fault needs."""
    for word in found.words:
        less = run(program, found.function, (*found.choices, *(w for w in found.words if w != word)))
        if less and less.outcome == found.outcome:
            found = less
    return found


def settings(program: Path, function: str, fixed: tuple[str, ...] = ()) -> list[Try]:
    """One usual try for each combination of the choices."""
    usual = run(program, function, fixed)
    if usual is None:
        return []
    known = {word.split("=")[0] for word in fixed}
    for choice in usual.choices:
        name = choice.split("=")[0]
        if name not in known:
            return [t for label in usual.offers[name] for t in settings(program, function, (*fixed, f"{name}={label}"))]
    return [usual]


def alone(pool: ThreadPoolExecutor, program: Path, usual: Try) -> list[Try]:
    """Each label of each input with the others as usual, then the inputs that such a label adds."""
    seen = set(usual.met)
    found: list[Try] = []
    level = [(usual, name) for name in usual.met]
    while level:
        words = [(*t.choices, *t.words, f"{name}={label}") for t, name in level for label in t.offers[name]]
        done = [t for t in pool.map(lambda w: run(program, usual.function, w), words) if t]
        found += done
        level = []
        for t in done:
            level += [(t, name) for name in t.met if name not in seen]
            seen.update(t.met)
    return found


def mixed(pool: ThreadPoolExecutor, program: Path, usual: Try, singles: list[Try], seed: int) -> list[Try]:
    """Two to four labels that are good alone, on other data."""
    good = [t.words for t in singles if t.outcome == "fine"]
    if not good:
        return []
    random = Random(f"{seed} {usual.command}")
    words = []
    for _ in range(MIXES):
        picked = {word.split("=")[0]: word for one in random.sample(good, min(len(good), random.randint(2, 4))) for word in one}
        words.append((*usual.choices, *picked.values(), f"salt={random.randrange(1, 1000)}"))
    return [t for t in pool.map(lambda w: run(program, usual.function, w), words) if t]


def tries(pool: ThreadPoolExecutor, program: Path, function: str, seed: int) -> list[Try]:
    found = []
    for usual in settings(program, function):
        found.append(usual)
        if usual.outcome != "fine":
            continue
        singles = alone(pool, program, usual)
        together = [(*usual.choices, *words.split()) for form, words in TOGETHER if fnmatchcase(usual.command, form)]
        found += singles + [t for t in pool.map(lambda w: run(program, function, w), together) if t] + mixed(pool, program, usual, singles, seed)
    return list(pool.map(lambda t: smallest(program, t) if t.is_fault and len(t.words) > 1 else t, found))


def public_functions() -> list[str]:
    listing = subprocess.run(["blood", "map", "--sig", "calibre.*"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return re.findall(r"^  pub fn ([\w.]+)", listing, re.M)


def shows(t: Try, form: tuple[str, ...]) -> bool:
    functions, inputs, *outcomes = form
    return (
        t.outcome in outcomes
        and any(fnmatchcase(t.function, name) for name in functions.split())
        and any(fnmatchcase(word, cause) for word in t.unusual for cause in inputs.split())
    )


def number_of(t: Try) -> int:
    """Position of the fault of a try in README.md, 0 when it is new. A fault on the usual input is always new."""
    return next((i for i, forms in enumerate(FAULTS.values(), 1) if any(shows(t, form) for form in forms)), 0)


def check_titles() -> None:
    """The numbers of the output and of the table are those of README.md only when both have the same titles in the same order."""
    titles = re.findall(r"^### (\d+)\. (.*)$", README.read_text(), re.M)
    for i, (mine, given) in enumerate(zip_longest(FAULTS, titles), 1):
        if given != (str(i), mine):
            sys.exit(f"fault {i} is `{mine}` in abuse.py and `{'. '.join(given or ())}` in README.md")


def report(done: list[Try], whole: bool) -> bool:
    """Print the faults in the order of README.md, with the shortest try of each form. True when all are known.

    Only a run of the `whole` core can tell that a fault is gone.
    """
    found: dict[int, dict[str, str]] = defaultdict(dict)
    for t in sorted((t for t in done if t.is_fault), key=lambda t: (len(t.command), t.command)):
        found[number_of(t)].setdefault(t.fault, t.command)
    for number, title in enumerate(FAULTS, 1):
        if number not in found and not whole:
            continue
        print(f"\n{number}. {title}" + ("" if number in found else ": no try shows it any more"))
        for fault, command in sorted(found[number].items()):
            print(f"   abuse {command}\n      {fault.split(': ', 1)[1]}")
    if found[0]:
        print("\nNEW")
        for fault, command in sorted(found[0].items()):
            print(f"   abuse {command}\n      {fault.split(': ', 1)[1]}")
    return not found[0]


def counts(functions: list[str], done: list[Try]) -> dict[str, tuple[int, int, str]]:
    """Tries and refusals of each function, and the numbers of its faults.

    The refusals leave out the random mixes, so they are the same with each seed.
    """
    out = {}
    for function in functions:
        own = [t for t in done if t.function == function]
        numbers = sorted({number_of(t) for t in own if t.is_fault})
        refused = sum(t.outcome.startswith("refused: ") and not t.is_mix for t in own)
        out[function] = len(own), refused, ", ".join(map(str, numbers))
    return out


def report_lost(table: dict[str, tuple[int, int, str]]) -> bool:
    """Print the functions with fewer refusals than their row of README.md. True when there is none.

    A try that the core stops refusing can look fine, so only the count shows it.
    """
    due = {name: int(refused) for name, _, refused in ROW.findall(README.read_text()) if refused}
    lost = [(name, refused) for name, (_, refused, _) in table.items() if refused < due.get(name, 0)]
    if lost:
        print("\nFEWER REFUSALS")
        for name, refused in lost:
            print(f"   {name}: {refused}, and {due[name]} in README.md")
    return not lost


def filled(table: dict[str, tuple[int, int, str]]) -> str:
    """README.md with the counts in its rows, and a row for a function that has none."""
    text = README.read_text()
    rows = {name: takes for name, takes, _ in ROW.findall(text)}
    lines = [f"| `{name}` | {rows.get(name, '')} | {tried} | {refused} | {numbers} |" for name, (tried, refused, numbers) in table.items()]
    before, after = text.split("<!-- counts -->\n")[::2]
    head = "| Function | What it takes | Tries | Refused | Faults |\n|---|---|---:|---:|---|\n"
    return f"{before}<!-- counts -->\n{head}" + "\n".join(lines) + f"\n<!-- counts -->\n{after}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=SEED, help="seed of the random mixes")
    parser.add_argument("--only", default="", help="start of the names of the functions")
    parser.add_argument("--write", action="store_true", help="write the counts into README.md")
    args = parser.parse_args()
    usual = not args.only and args.seed == SEED
    if args.write and not usual:
        parser.error("--write needs every function and the usual seed")
    check_titles()
    functions = [name for name in public_functions() if name.startswith(args.only)]
    if not functions:
        sys.exit(f"no public function starts with `{args.only}`" if args.only else "`blood map` lists no public function of the core")
    done: list[Try] = []
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(JOBS) as pool:
        program = Path(folder) / "abuse"
        subprocess.run(["blood", "build", "abuse.main", "-o", program], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        for i, function in enumerate(functions):
            print(f"{i + 1}/{len(functions)} {function}", file=sys.stderr)
            done += tries(pool, program, function, args.seed)
    print(f"seed {args.seed}, {MIXES} mixes for each setting, {len(done)} tries of {len(functions)} functions")
    known = report(done, whole=not args.only)
    table = counts(functions, done)
    missed = [name for name, (tried, _, _) in table.items() if tried == 0]
    print(f"\nfunctions without a try: {', '.join(missed) or 'none'}")
    kept = report_lost(table)
    if args.write:
        README.write_text(filled(table))
    elif usual and filled(table) != README.read_text():
        print("the table of README.md is out of date: run ./abuse.py --write")
    return 0 if known and kept else 1


if __name__ == "__main__":
    sys.exit(main())
