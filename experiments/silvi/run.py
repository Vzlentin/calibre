#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["lightgbm==4.7.0", "numpy==2.5.4", "pandas==2.3.3", "psutil==7.1.3"]
# ///
"""Time `calibre.Booster`, silvi and LightGBM on the same rows, with the same settings.

    ./run.py                          build, make the data, race every case, print the tables of the README
    ./run.py --cases housing m5-1m    some cases
    ./run.py --table                  print the tables of the runs that are already there

It needs `blood` 0.0.22, `uv`, a checkout of silvi that has the commit SILVI, and the M5 files in `~/data/m5`.
Everything it writes goes to `--work`: a workspace with copies of `core`, `cases` and silvi, the programs, the data
(5 GB) and `runs.jsonl`, one line for each run.

A round runs every library of a case once, in turns, on one draw and with one number of threads. Only whole rounds count, so a
round that stopped, or that lacks a library, runs again from its start. So does one with a run during which the other programs took
more than `--busy` percent of the machine. Of two rounds the quieter one counts.

A run goes on from the rounds of the same code. Each line holds a digest of the sources of the programs, the settings of the case,
the parts of this script that make the data and the fits, and the housing file when the case has one. Rounds with another digest
don't count, also for `--table`.

All the cases take about an hour and a half on a quiet machine. Each run waits, for `--wait` seconds at most, until the other
programs leave three quarters of the machine free. On a Mac, run it in an open terminal: macOS keeps a detached process
on the slow cores.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import inspect
import io
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "python"))

from m5_accuracy import HORIZON, M5  # noqa: E402

SILVI = "80ae138"
CUTOFF = 1941
TEST_ROWS = 200_000
BLOOD = Path.home() / ".blood/bin/blood"


@dataclass(frozen=True)
class Case:
    """Settings of both libraries, and what runs. `rows` is the number of training rows that a draw takes from M5."""

    trees: int
    leaves: int
    min_leaf: int
    rate: float
    draws: int
    libraries: tuple[str, ...]
    """They run with each number of `threads`, where 0 is all."""
    extra: tuple[str, ...] = ()
    """They run with all threads."""
    threads: tuple[int, ...] = (1, 0)
    text: tuple[int, ...] = ()
    """Columns that hold the codes of at most 255 names."""
    rows: int = 0
    distinct: bool = False
    """Add `NOISE` to the features, so that almost no row has the code of the row before."""
    shuffled: bool = False
    """Put the training rows in a random order, and not series by series."""

    def turns(self, threads: int) -> tuple[str, ...]:
        """What a round runs, in order."""
        return self.libraries + (() if threads else self.extra)


ALL_ROWS = sys.maxsize
SAME = ("calibre", "silvi", "lightgbm")
OWN = ("calibre-drawn", "calibre-tweedie", "silvi-text", "silvi-stopped")
M5_CASE = dict(leaves=63, min_leaf=100, rate=0.1, draws=5, text=(1, 4, 5, 6, 7))
CASES = {
    "housing": Case(300, 31, 20, 0.1, 10, SAME, ("lightgbm-6", "calibre-drawn", "silvi-text", "silvi-stopped"), text=(8,)),
    "m5-100k": Case(100, libraries=SAME, extra=("lightgbm-6", *OWN), rows=100_000, **M5_CASE),
    "m5-1m": Case(100, libraries=(*SAME, "silvi-parts", "silvi-singles", "calibre-columns"), extra=("lightgbm-6", "silvi-shares", *OWN), rows=1_000_000, **M5_CASE),
    "m5-10m": Case(50, libraries=SAME, extra=("lightgbm-6", "silvi-parts", "silvi-singles"), rows=10_000_000, **M5_CASE),
    "m5-all": Case(10, libraries=(*SAME, "silvi-parts", "silvi-singles"), threads=(0,), rows=ALL_ROWS, **M5_CASE),
    "m5-1m-shuffled": Case(100, libraries=(*SAME, "calibre-columns"), threads=(1,), rows=1_000_000, shuffled=True, **M5_CASE),
    "m5-1m-distinct": Case(100, libraries=(*SAME, "calibre-columns"), threads=(1,), rows=1_000_000, distinct=True, **M5_CASE),
    "m5-100k-long": Case(200, libraries=("calibre", "silvi", "silvi-stopped"), threads=(0,), rows=100_000, **M5_CASE),
    "housing-100": Case(300, 31, 20, 0.1, 100, ("calibre", "silvi", "silvi-text", "lightgbm-6"), threads=(0,), text=(8,)),
}

NOISE = np.full(20, 1e-3, "<f4")
"""Width of the noise of each column of M5 for `Case.distinct`. It is under the smallest step of most columns. The price and the item
have more values than bins, and need a wide one to leave their bin."""
NOISE[[0, 3]] = 5, 600
MOST_REPEATS = 0.1
"""Largest share of repeated codes in a column of a distinct case. Missing values repeat in up to 7% of the rows, and get no noise."""

# The histograms of `Booster`, counted one column after another as silvi does, and not one row after another.
BY_ROW = """\
    for r in rows_of(b, leaf) {
        let slope = b.slopes[r.to_u64()]
        let pull = (slope.pull.to_f64() * units.pull).to_i64()
        let curve = (slope.curve.to_f64() * units.curve).to_i64()
        let row = codes[r.to_u64() * x.columns..(r.to_u64() + 1) * x.columns]
        for k in 0..drawn.len() {
            let at = k * CODES + row[drawn[k]].to_u64()
            let cell = cells[at]
            cells[at] = Sums { pull: cell.pull + pull, curve: cell.curve + curve }
        }
    }
"""
BY_COLUMN = """\
    let rows = rows_of(b, leaf)
    let own: Vec<Sums> = []
    for r in rows {
        let slope = b.slopes[r.to_u64()]
        own.push(Sums { pull: (slope.pull.to_f64() * units.pull).to_i64(), curve: (slope.curve.to_f64() * units.curve).to_i64() })
    }
    for k in 0..drawn.len() {
        for i in 0..rows.len() {
            let at = k * CODES + codes[rows[i].to_u64() * x.columns + drawn[k]].to_u64()
            cells[at] = cells[at].plus(own[i])
        }
    }
"""
# Timers around the histograms and the moving of the rows, inside of `grow`. The texts to find are as short as they can be.
TIMED_GROW = (
    ("pub struct Grown {\n", "pub struct Grown {\n    pub count_ns: u64\n    pub divide_ns: u64\n"),
    ("let grown = Grown { ", "let grown = Grown { count_ns: 0, divide_ns: 0, "),
    ("    consider(features, mut grown, mut growing, root, ",
     "    let start = std.perf.now_ns()\n    let whole = histograms(features, working, rows.fit)\n    grown.count_ns += std.perf.now_ns() - start\n"
     "    consider(features, mut grown, mut growing, root, "),
    ("move histograms(features, working, rows.fit)", "move whole"),
    ("        let fit = divide(", "        let before = std.perf.now_ns()\n        let fit = divide("),
    ("        let yes_is_smaller = ", "        grown.divide_ns += std.perf.now_ns() - before\n        let yes_is_smaller = "),
    ("        let smaller = histograms(", "        let middle = std.perf.now_ns()\n        let smaller = histograms("),
    ("        for feature in 0..larger.len()", "        grown.count_ns += std.perf.now_ns() - middle\n        for feature in 0..larger.len()"),
)
TIMED_PARTS = (
    ("    let grow: u64 = 0\n", "    let grow: u64 = 0\n    let count: u64 = 0\n    let divide: u64 = 0\n"),
    ("        grow += b - a\n", "        grow += b - a\n        count += grown.count_ns\n        divide += grown.divide_ns\n"),
    ('write_out("bins ', r'write_out("count $count\ndivide $divide\nbins '),
)
# The numbers of a table of silvi in `f32`. It still computes in `f64`.
SINGLES = (
    ("silvi/table.blood", (
        ("Numbers(Vec<f64>)", "Numbers(Vec<f32>)"),
        ("std.f64.is_nan(x)", "x.is_nan()"),
        ("(numbers: [f64]", "(numbers: [f32]"),
        ("std.f64.to_bits(x)", "x.to_f64().to_bits()"),
    )),
    ("silvi/bins.blood", (
        ("[if std.f64.is_nan(x)", "[if x.is_nan()"),
        ("bucket_of(cuts, x)", "bucket_of(cuts, x.to_f64())"),
        ("cuts_for(numbers: [f64]", "cuts_for(numbers: [f32]"),
        ("tally(numbers: [f64]", "tally(numbers: [f32]"),
        ("for x in sorted_present(numbers) {", "for single in sorted_present(numbers) {\n        let x = single.to_f64()"),
        ("sorted_present(numbers: [f64]) -> Vec<f64>", "sorted_present(numbers: [f32]) -> Vec<f32>"),
        ("!std.f64.is_nan(x)", "!x.is_nan()"),
        ("sort_f64(", "sort_f32("),
    )),
    ("silvi/outcome.blood", (("(column.name, numbers, ", "(column.name, [x.to_f64() for x in numbers], "),)),
    ("silvi/predict.blood", (
        ("{ x } else { std.f64.NAN } for x in actual", "{ x.to_f64() } else { std.f64.NAN } for x in actual"),
        ("actual.clone()", "[x.to_f64() for x in actual]"),
        (".Numbers(predicted.predictions.clone())", ".Numbers([x.to_f32() for x in predicted.predictions])"),
        ("{ numbers[row] }", "{ numbers[row].to_f64() }"),
    )),
    ("silvi/csv.blood", (
        (".Numbers(numbers), missing", ".Numbers([x.to_f32() for x in numbers]), missing"),
        ("std.f64.is_nan(numbers[row])", "numbers[row].is_nan()"),
    )),
    ("versus/main.blood", (
        ("numbers: Vec<f64> = [values[r * width + c].to_f64() for", "numbers: Vec<f32> = [values[r * width + c] for"),
        ("[v.to_f64() for v in y]", "[v for v in y]"),
    )),
)
# Code that never runs. The speed of a loop depends on its address: 128 bytes further, the same instructions can take 40% longer.
PAD = """
@inline(never)
priv fn pad{i}(x: u64) -> u64 {{
    let sum = x
    for k in 0..x {{ sum = (sum ^ (k * {i})) / 3 + {i} }}
    sum
}}
"""
PADS = (0, 8, 16, 24, 32)
"""How many times each build holds `PAD`. Each draw takes the next build, so that no library keeps a good or a bad address."""
PATCHES = {
    "calibre-columns": ("calibre", (("core/forecast/trees/trees.blood", ((BY_ROW, BY_COLUMN),)),)),
    "silvi-shares": ("silvi", (("silvi/kernel.blood", (("SHARE_ROWS: u64 = 65536", "SHARE_ROWS: u64 = 4096"),)),)),
    "silvi-singles": ("silvi", SINGLES),
    "silvi-parts": ("silvi-parts", (("silvi/grow.blood", TIMED_GROW), ("versus/main.blood", TIMED_PARTS))),
}
"""Libraries that are a changed copy: what `main.blood` calls them, then each file with texts in it and what replaces them."""
STEPS = {"bins": "bins", "grow": "grow", "count": "grow: histograms", "divide": "grow: moving the rows",
         "learn": "learn", "loss": "loss", "digest": "digest"}
"""What `silvi-parts` times, and its name in the table."""


def build(work: Path, checkout: Path) -> None:
    space = work / "workspace"
    shutil.rmtree(space, ignore_errors=True)
    space.mkdir(parents=True)
    for part in ("core", "cases"):
        shutil.copytree(ROOT / part, space / part)
    shutil.copytree(HERE, space / "versus", ignore=shutil.ignore_patterns("*.py", "*.md", "__pycache__"))
    archive = subprocess.run(["git", "-C", checkout, "archive", SILVI, "silvi"], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", space], input=archive, check=True)
    (space / "workspace.blood").write_text('Workspace { members: ["core", "cases", "silvi", "versus"], toolchain: "0.0.22" }\n')
    compile_program(space, "versus.features.main", work / "features")
    for place, pads in enumerate(PADS):
        used = " + ".join(["0u64", *(f"pad{i}(args.len())" for i in range(1, pads + 1))])
        padding = ("versus/main.blood", (
            ('TEXT..."', f'TEXT... ${{{used}}}"'),
            ("pub fn main()", "".join(PAD.format(i=i) for i in range(1, pads + 1)).lstrip() + "\npub fn main()"),
        ))
        for library, files in {"versus": (), **{library: files for library, (_, files) in PATCHES.items()}}.items():
            build_patched(space, library, (padding, *files), work / f"{library}-{place}")


def build_patched(space: Path, library: str, files: tuple, target: Path) -> None:
    """Compile the program with changed texts, then put them back."""
    originals = {file: (space / file).read_text() for file, _ in files}
    for file, changes in files:
        text = (space / file).read_text()
        for old, new in changes:
            if text.count(old) != 1:
                sys.exit(f"{file} does not hold once the text that {library} replaces: {old}")
            text = text.replace(old, new)
        (space / file).write_text(text)
    compile_program(space, "versus.main", target)
    for file, text in originals.items():
        (space / file).write_text(text)


def compile_program(space: Path, entry: str, target: Path) -> None:
    subprocess.run([BLOOD, "build", entry, "-o", target], cwd=space, check=True)


def digest_of(*parts: object) -> str:
    """A digest of the Blood sources, of how `build` makes programs of them, and of `parts`."""
    files = sorted(file for folder in (ROOT / "core", ROOT / "cases", HERE) for file in folder.rglob("*.blood"))
    sources = [f"{file.relative_to(ROOT)}\n{file.read_text()}" for file in files]
    made = hashlib.blake2b(digest_size=8)
    for part in (*sources, SILVI, PAD, PADS, inspect.getsource(build), inspect.getsource(build_patched), *parts):
        made.update(f"{part}\0".encode())
    return made.hexdigest()


def digest_of_tables() -> str:
    """What makes the tables of M5."""
    return digest_of(CUTOFF, inspect.getsource(words), inspect.getsource(m5_tables), (ROOT / "python/m5_accuracy.py").read_text())


def digest_of_case(name: str, checkout: Path) -> str:
    """What makes the runs of a case."""
    case = CASES[name]
    patches = [(library, PATCHES[library]) for library in case.libraries + case.extra if library in PATCHES]
    code = [inspect.getsource(part) for part in (housing_tables, Data, Memory, measure, fit_lightgbm, program_of, settings_of, repeats_of)]
    housing = b"" if case.rows else housing_file(checkout)
    return digest_of(digest_of_tables(), housing, case, patches, code, TEST_ROWS, NOISE.tolist(), lightgbm.__version__)


def words(*parts: tuple[str, np.ndarray]) -> bytes:
    """Arrays in the format of `cases.Words`, each after its length."""
    return b"".join(np.array([np.size(a)], "<u4").tobytes() + np.ravel(a).astype(form).tobytes() for form, a in parts)


def m5_tables(work: Path, folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The features `[C, R]` and the sales of the days before the cutoff, then of the 28 days after it."""
    store, sales, made = work / "m5.tables", work / "m5.sales.npy", work / "m5.digest"
    digest = digest_of_tables()
    if not made.exists() or made.read_text() != digest:
        m5 = M5(folder)
        case = m5.case(CUTOFF, 0, ahead=True)
        parts = [("<u4", case[k]) for k in ("days", "starts", "lengths")] + [("<f4", case["data"]), ("<u4", case["origins"]), ("<f4", case["covariates"])]
        (work / "m5.in").write_bytes(np.array([1], "<u4").tobytes() + words(*parts))
        subprocess.run([work / "features", work / "m5.in", work / "m5.part"], check=True)
        np.save(sales, m5.sales[:, CUTOFF : CUTOFF + HORIZON].T.ravel())
        (work / "m5.part").rename(store)
        made.write_text(digest)
    held, truth = np.memmap(store, "<f4", "r"), np.load(sales)
    at, found = 0, []
    while at < len(held):
        size = int(held[at : at + 1].view("<u4")[0])
        found.append(held[at + 1 : at + 1 + size])
        at += 1 + size
    x, y, *days = found
    series = len(truth) // HORIZON
    return x.reshape(-1, len(y)), y, np.concatenate([day.reshape(-1, series) for day in days], axis=1), truth


def housing_file(checkout: Path) -> bytes:
    """The housing data in the commit SILVI, whatever the checkout has in its folder."""
    return subprocess.run(["git", "-C", checkout, "cat-file", "blob", f"{SILVI}:data/california_housing.csv"], check=True, capture_output=True).stdout


def housing_tables(checkout: Path) -> tuple[np.ndarray, np.ndarray]:
    """The columns of the census, the last one the code of a text, and the value of the houses in 100,000 dollars."""
    table = pd.read_csv(io.BytesIO(housing_file(checkout)))
    table["ocean_proximity"] = table.ocean_proximity.astype("category").cat.codes
    y = table.pop("median_house_value").to_numpy("<f4") / 1e5
    return table.to_numpy("<f4"), y


class Data:
    """Writes the rows of a draw to `folder`, row by row."""

    def __init__(self, work: Path, checkout: Path, m5: Path) -> None:
        self.folder, self.work, self.checkout, self.m5 = work / "draw", work, checkout, m5
        self.folder.mkdir(exist_ok=True)

    def draw(self, name: str, seed: int) -> tuple[np.ndarray, int]:
        """The targets of the test rows, and the number of columns."""
        random, rows = np.random.default_rng(seed), CASES[name].rows
        if rows:
            x, y, test, truth = m5_tables(self.work, self.m5)
            taken = np.sort(random.choice(len(y), min(rows, len(y)), replace=False))
            held = np.sort(random.choice(len(truth), TEST_ROWS, replace=False))
            if CASES[name].shuffled:
                taken = random.permutation(taken)
            train, y, test, truth = np.stack([column[taken] for column in x], axis=1), y[taken], test[:, held].T, truth[held]
            if CASES[name].distinct:
                train, test = (part + NOISE * random.random(part.shape, "<f4") for part in (train, test))
        else:
            x, y = housing_tables(self.checkout)
            order = random.permutation(len(y))
            held, kept = order[: len(y) // 5], order[len(y) // 5 :]
            train, y, test, truth = x[kept], y[kept], x[held], y[held]
        for part, values in (("train_x", train), ("train_y", y), ("test_x", test)):
            np.ascontiguousarray(values).tofile(self.folder / part)
        return truth, train.shape[1]


class Memory:
    """Peak memory of another process, from a chosen moment on, in MB."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.library = ctypes.CDLL("/usr/lib/libproc.dylib") if sys.platform == "darwin" else None

    def restart(self) -> None:
        if self.library:
            self.library.proc_reset_footprint_interval(self.pid)
        else:
            Path(f"/proc/{self.pid}/clear_refs").write_text("5")

    def peak(self) -> float:
        if self.library:
            usage = (ctypes.c_uint64 * 64)()
            self.library.proc_pid_rusage(self.pid, 4, usage)
            return usage[35] / 1e6  # ri_interval_max_phys_footprint of rusage_info_v4
        status = Path(f"/proc/{self.pid}/status").read_text()
        return int(status.split("VmHWM:")[1].split()[0]) / 1e3


def wait_for_quiet(seconds: float) -> None:
    """Wait until three quarters of the machine are free."""
    end = time.monotonic() + seconds
    while psutil.cpu_percent(1) > 25 and time.monotonic() < end:
        pass


class Others:
    """How much of the machine the other programs take, in percent, while this one and its children run."""

    def __init__(self) -> None:
        self.began, self.used = time.monotonic(), self.now()

    def now(self) -> float:
        """CPU seconds that the others used."""
        all_times, own = psutil.cpu_times(), resource.getrusage(resource.RUSAGE_CHILDREN)
        return sum(all_times) - all_times.idle - own.ru_utime - own.ru_stime

    def share(self) -> float:
        # macOS counts the CPU seconds about once a second, so a short run needs a longer look.
        time.sleep(max(0.0, self.began + 3 - time.monotonic()))
        return round(max(100 * (self.now() - self.used) / (time.monotonic() - self.began) / psutil.cpu_count(), 0.0), 1)


def measure(command: list[object], threads: int) -> dict[str, float]:
    """Run a program that says `ready`, then the name and the nanoseconds of each step, and waits after some of them."""
    env = os.environ | ({"BLOOD_THREADS": str(threads)} if threads else {})
    with subprocess.Popen(list(map(str, command)), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as program:
        memory, found = Memory(program.pid), {}
        for line in program.stdout:
            step, *time_ns = line.split()
            if time_ns:
                found[f"{step}_s"] = int(time_ns[0]) / 1e9
            if step == "ready":
                memory.restart()
                found["data_mb"] = memory.peak()
            if step == "fit":
                found["fit_mb"] = memory.peak()
            if step in ("ready", "fit", "predict"):
                program.stdin.write("\n")
    if program.returncode:
        sys.exit(f"{command} failed")
    return found


def fit_lightgbm(library: str, folder: Path, width: int, trees: int, leaves: int, min_leaf: int, rate: float, seed: int) -> None:
    """The program that `measure` runs for LightGBM."""
    x, test = (np.fromfile(folder / name, "<f4").reshape(-1, width) for name in ("train_x", "test_x"))
    y = np.fromfile(folder / "train_y", "<f4")
    threads = {"lightgbm": int(os.environ.get("BLOOD_THREADS", "0")), "lightgbm-6": 6}[library]
    settings = dict(objective="regression", num_leaves=leaves, min_data_in_leaf=min_leaf, learning_rate=rate, max_bin=255,
                    data_random_seed=seed, num_threads=threads, verbosity=-1)
    pause("ready")
    start = time.perf_counter_ns()
    model = lightgbm.train(settings, lightgbm.Dataset(x, y), trees)
    pause(f"fit {time.perf_counter_ns() - start}")
    start = time.perf_counter_ns()
    points = model.predict(test, num_threads=threads)
    pause(f"predict {time.perf_counter_ns() - start}")
    points.astype("<f4").tofile(folder / "points")


def pause(done: str) -> None:
    print(done, flush=True)
    sys.stdin.readline()


def program_of(library: str, work: Path, seed: int) -> list[object]:
    if library.startswith("lightgbm"):
        return [sys.executable, __file__, "--lightgbm", library]
    program, name = (library, PATCHES[library][0]) if library in PATCHES else ("versus", library)
    return [work / f"{program}-{seed % len(PADS)}", name]


def settings_of(name: str, seed: int, folder: Path, width: int) -> list[object]:
    """The arguments of every program after the library. Each draw has its own seed for the fit."""
    case = CASES[name]
    return [folder, width, case.trees, case.leaves, case.min_leaf, case.rate, seed + 1, *case.text]


def repeats_of(name: str, seed: int, data: Data, settings: list[object]) -> list[float]:
    """For each column, the share of the training rows with the code of the row before, in the bins of silvi."""
    measure([*program_of("silvi-repeats", data.work, seed), *settings], 0)
    repeats = np.fromfile(data.folder / "points", "<f4").astype(float).round(4).tolist()
    if CASES[name].distinct and max(repeats) > MOST_REPEATS:
        sys.exit(f"{name} still has columns where the codes repeat: {repeats}")
    return repeats


def race(name: str, digest: str, data: Data, log: Path, wait: float, busiest: float) -> None:
    """Run the rounds that are missing, or that were too busy."""
    case, done = CASES[name], read_rounds(log, {name: digest})
    for seed in range(case.draws):
        wanted = [threads for threads in case.threads if (name, seed, threads) not in done or busy_of(done[name, seed, threads]) > busiest]
        if not wanted:
            continue
        truth, width = data.draw(name, seed)
        settings = settings_of(name, seed, data.folder, width)
        repeats = repeats_of(name, seed, data, settings)
        for threads in wanted:
            began = time.time_ns()
            for library in case.turns(threads):
                wait_for_quiet(wait)
                others = Others()
                found = measure([*program_of(library, data.work, seed), *settings], threads)
                busy = others.share()
                if "fit_s" in found:
                    points = np.fromfile(data.folder / "points", "<f4").astype(float)
                    found["rmse"] = float(np.sqrt(np.mean((points - truth) ** 2)))
                line = dict(case=name, digest=digest, draw=seed, threads=threads, round=began, library=library, busy=busy, **found, repeats=repeats)
                with log.open("a") as out:
                    out.write(json.dumps(line) + "\n")
                print(f"{name}  draw {seed}  {threads or 'all'} threads  {library:16s}  others {busy:.0f}%  "
                      + "  ".join(f"{key} {value:.4g}" for key, value in found.items()), flush=True)


def busy_of(runs: list[dict]) -> float:
    return max(run["busy"] for run in runs)


def read_rounds(log: Path, digests: dict[str, str]) -> dict[tuple[str, int, int], list[dict]]:
    """The runs of the quietest whole round of each case, draw and number of threads, among those that have the digest of their case."""
    rounds, found = {}, {}
    for run in map(json.loads, log.read_text().splitlines() if log.exists() else []):
        if (run["case"], run.get("digest")) in digests.items():
            rounds.setdefault((run["case"], run["draw"], run["threads"], run["round"]), []).append(run)
    for (name, seed, threads, _), runs in rounds.items():
        whole = tuple(run["library"] for run in runs) == CASES[name].turns(threads)
        if whole and ((name, seed, threads) not in found or busy_of(runs) < busy_of(found[name, seed, threads])):
            found[name, seed, threads] = runs
    return found


def spread(values: list[float], form: str) -> str:
    """The median, with the smallest and the largest value."""
    return f"{statistics.median(values):{form}} ({min(values):{form}} to {max(values):{form}})" if values else ""


class Runs:
    def __init__(self, rounds: dict[tuple[str, int, int], list[dict]]) -> None:
        self.rounds = rounds

    def values(self, case: str, library: str, threads: int, key: str) -> list[float]:
        """One value for each draw, in order."""
        return [run[key] for seed in range(CASES[case].draws) for run in self.rounds.get((case, seed, threads), []) if run["library"] == library]

    def spread(self, case: str, library: str, threads: int, key: str, form: str = ".3g") -> str:
        return spread(self.values(case, library, threads, key), form)

    def memory(self, case: str, library: str) -> list[str]:
        """Peak of a fit with all threads, then how much of the peak was not there before, with 1 thread and with all, in MB."""
        peaks, added = {}, {}
        for threads in (1, 0):
            peaks[threads], before = (self.values(case, library, threads, key) for key in ("fit_mb", "data_mb"))
            added[threads] = [peak - data for peak, data in zip(peaks[threads], before)]
        return [spread(values, ".0f") for values in (peaks[0], added[1], added[0])]

    def against(self, case: str, library: str, base: str, threads: int = 0) -> str:
        """Mean difference of the errors on the same draws, in percent, with its standard error."""
        mine, other = (np.array(self.values(case, name, threads, "rmse")) for name in (library, base))
        if len(mine) < 2 or len(mine) != len(other):
            return ""
        change = 100 * (mine / other - 1)
        return f"{change.mean():+.2f}% ± {change.std(ddof=1) / len(change) ** 0.5:.2f}"


def print_rows(titles: str, rows: list[list[str]]) -> None:
    """Print the rows that have a value after their two names, and nothing when there are none."""
    rows = [row for row in rows if any(row[2:])]
    if not rows:
        return
    print(f"\n| {titles} |\n|---|---|" + "---:|" * (len(rows[0]) - 2))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def print_tables(runs: Runs) -> None:
    plain = [name for name, case in CASES.items() if set(SAME) <= set(case.libraries) and not case.distinct and not case.shuffled]
    print_rows("| | RMSE | against LightGBM", [
        [name, library, runs.spread(name, library, 0, "rmse", ".4f"), "" if library == "lightgbm" else runs.against(name, library, "lightgbm")]
        for name in plain for library in SAME])
    print_rows("| | fit, 1 thread, s | fit, all threads, s | predict, 1 thread, s | predict, all threads, s"
               " | peak, all threads, MB | the fit adds, 1 thread, MB | the fit adds, all threads, MB", [
        [name, library, *(runs.spread(name, library, threads, key) for key in ("fit_s", "predict_s") for threads in (1, 0)), *runs.memory(name, library)]
        for name in plain for library in (*SAME, "lightgbm-6")])
    print_rows("| | RMSE | against the plain one | fit, all threads, s", [
        [name, library, runs.spread(name, library, 0, "rmse", ".4f"), runs.against(name, library, library.split("-")[0]) if "-" in library else "",
         runs.spread(name, library, 0, "fit_s")]
        for name in CASES if name != "housing-100" for library in CASES[name].turns(0)
        if library.split("-")[-1] in ("drawn", "tweedie", "text", "stopped") or name == "m5-100k-long"])
    pairs = [("silvi", "calibre"), ("silvi", "lightgbm-6"), ("silvi-text", "silvi")]
    print_rows("| | difference of the RMSE", [["housing-100", f"{a} against {b}", runs.against("housing-100", a, b)] for a, b in pairs])
    print_rows("| | RMSE | against silvi | fit, 1 thread, s | fit, all threads, s | the data before the fit, MB"
               " | the fit adds, 1 thread, MB | the fit adds, all threads, MB", [
        [name, library, runs.spread(name, library, 0, "rmse", ".4f"), runs.against(name, library, "silvi") if library != "silvi" else "",
         *(runs.spread(name, library, threads, "fit_s") for threads in (1, 0)), runs.spread(name, library, 0, "data_mb", ".0f"), *runs.memory(name, library)[1:]]
        for name in ("m5-1m", "m5-10m", "m5-all") for library in ("silvi", "silvi-singles")])
    orders = ("m5-1m", "m5-1m-shuffled", "m5-1m-distinct")
    print_rows("| | " + " | ".join(f"{name}, fit, 1 thread, s" for name in orders) + " | m5-1m, fit, all threads, s", [
        ["", library, *(runs.spread(name, library, 1, "fit_s") for name in orders), runs.spread("m5-1m", library, 0, "fit_s")]
        for library in (*SAME, "calibre-columns", "silvi-shares")])
    medians = {(library, name): statistics.median(runs.values(name, library, 1, "fit_s") or [0]) for library in ("calibre", "silvi", "calibre-columns") for name in orders}
    print_rows("| | " + " | ".join(orders), [
        [library, "times the median of `calibre`", *(f"{medians[library, name] / medians['calibre', name]:.1f}" if medians['calibre', name] else "" for name in orders)]
        for library in ("silvi", "calibre-columns")])
    repeats = {name: np.array(runs.values(name, "calibre", 1, "repeats")) for name in orders}
    print_rows("| | rows with the code of the row before, mean of the columns | columns where 90% of the rows have it", [
        [name, "", f"{shares.mean():.0%}", str((shares.mean(axis=0) > 0.9).sum())] for name, shares in repeats.items() if shares.size])
    print_rows("| | 1 thread, s | all threads, s", [
        [name, title, *(runs.spread(name, "silvi-parts", threads, f"{step}_s") for threads in (1, 0))]
        for name in ("m5-1m", "m5-10m", "m5-all") for step, title in STEPS.items()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--table", action="store_true", help="run nothing, and print the tables")
    parser.add_argument("--wait", type=float, default=20, help="longest wait before a run, in seconds")
    parser.add_argument("--busy", type=float, default=100, help="repeat the runs during which the others took a larger percentage")
    parser.add_argument("--work", type=Path, default=Path("/tmp/calibre-silvi"))
    parser.add_argument("--silvi", type=Path, default=Path("~/.cache/checkouts/github.com/liamnz/silvi"), help="checkout of silvi, only read")
    parser.add_argument("--data", type=Path, default=Path("~/data/m5"), help="folder with the M5 files")
    args = parser.parse_args()
    checkout = args.silvi.expanduser()
    log, digests = args.work / "runs.jsonl", {name: digest_of_case(name, checkout) for name in CASES}
    if not args.table:
        build(args.work, checkout)
        data = Data(args.work, checkout, args.data.expanduser())
        for name in args.cases:
            race(name, digests[name], data, log, args.wait, args.busy)
    rounds = read_rounds(log, digests)
    if not rounds:
        sys.exit(f"{log} has no whole round of this code")
    print_tables(Runs(rounds))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--lightgbm"]:
        library, folder, width, trees, leaves, min_leaf, rate, seed, *_ = sys.argv[2:]
        fit_lightgbm(library, Path(folder), int(width), int(trees), int(leaves), int(min_leaf), float(rate), int(seed))
    else:
        main()
