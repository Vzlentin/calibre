"""Check the design of the Blood code: which module may use which, what each one shows, and where the tests are.

    python3 python/lint.py            list what breaks a rule, and fail
    python3 python/lint.py --paid     delete the lines of `debts.txt` that the code has paid

The callers come from the compiler (`blood show --callers`), so a name in a comment or a local variable never counts.
`debts.txt` has what broke a rule on the day that the rule came. It only gets shorter: a new finding fails, and a paid debt that is
still in the file fails too.
"""

import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEBTS = ROOT / "python" / "debts.txt"


@dataclass(frozen=True)
class Module:
    """A folder or a file of `core/`. The longest matching path wins, so `conformal/methods` is no part of `conformal`."""

    uses: tuple[str, ...] = ()
    """The modules that it may use, and no other."""
    doors: tuple[str, ...] = ()
    """The files whose private names other modules may use. Of the rest, they only see what is `pub`."""
    socket: bool = False
    """It holds methods that a user could write: it uses what a user can use, and `numbers`."""


MODULES = {
    "numbers": Module(doors=("checks", "statistics", "least_squares")),
    "data": Module(uses=("numbers",), doors=("layout",)),
    "forecast": Module(uses=("numbers", "data")),
    "forecast/models": Module(uses=("numbers", "data", "forecast"), socket=True),
    "forecast/trees": Module(uses=("numbers",), doors=("booster",)),
    "forecast/global": Module(uses=("numbers", "data", "forecast", "forecast/trees")),
    "combine": Module(uses=("numbers", "data")),
    "combine/combiners": Module(uses=("numbers", "data", "combine"), socket=True),
    "reconcile": Module(uses=("numbers", "data", "reconcile/solve")),
    "reconcile/solve": Module(uses=("numbers", "data"), doors=("project",)),
    "reconcile/reconcilers": Module(uses=("numbers", "data", "reconcile"), socket=True),
    "conformal": Module(uses=("numbers", "data", "conformal/scores")),
    "conformal/scores": Module(uses=("numbers", "data"), doors=("scores", "score", "law")),
    "conformal/methods": Module(uses=("numbers", "data", "conformal", "conformal/scores"), socket=True),
    "inventory": Module(uses=("numbers", "data", "conformal", "conformal/scores")),
    "stats": Module(uses=("numbers",)),
}
FILE_LINES, FUNCTION_LINES, WIDTH = 400, 50, 160
TWIN = 20
"""Tokens of the shortest body that may not be there twice in `core/`, or twice in the programs and studies around it."""
SHOP = re.compile(r"\b(shops?|stock|sales|skus?|warehouses?|trucks?)\b", re.IGNORECASE)
"""Words of one trade. Only `inventory` may use them, outside of the comments: a forecast is also for energy or for traffic."""
HISTORY = re.compile(
    r"\b(previously|formerly|no longer|changed from|now (uses?|calls?|returns?|lives?|reads?|writes?)"
    r"|(was|were|has been|have been) (removed|deleted|renamed|replaced|moved)|for (backwards? )?compat(ibility)?|TODO|FIXME)\b",
    re.IGNORECASE,
)
DEFINITION = re.compile(r"^(pub |priv )?(fn|struct|enum|trait|const) ([\w.]+)")
FUNCTION = re.compile(r"^(\s*)(?:pub |priv )?fn ([\w.]+)")


@dataclass(frozen=True, order=True)
class Finding:
    rule: str
    where: str
    what: str
    why: str = ""

    def key(self) -> str:
        return f"{self.rule}\t{self.where}\t{self.what.strip()}".rstrip()


def module_of(path: str) -> str | None:
    """The module of a file, from its path in `core/` without the ending."""
    fits = [name for name in MODULES if path == name or path.startswith(f"{name}/")]
    return max(fits, key=len, default=None)


def code_of(line: str) -> str:
    """A line without its comment and the text of its strings."""
    return re.sub(r"//.*", "", re.sub(r'"(?:\\.|[^"\\])*"', '""', line))


def bodies(lines: list[str]) -> list[tuple[str, int, list[str]]]:
    """Each function, the line where it starts, and its body."""
    out = []
    for i, line in enumerate(lines):
        if not (head := FUNCTION.match(line)):
            continue
        end = i
        if line.rstrip().endswith("{"):
            end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith(head[1] + "}")), i)
            out.append((head[2], i, lines[i + 1 : end]))
        elif "{" in line:
            out.append((head[2], i, [line[line.index("{") :]]))
    return out


def graph_findings(homes: dict[str, tuple[str, bool]], users: dict[str, set[str]]) -> list[Finding]:
    """What a module may not use, and the files of one module that need each other. `homes` has the file of each name, and if it is `pub`."""
    out, needs = [], defaultdict(set)
    for name, (home, shown) in homes.items():
        for user in users.get(name, ()):
            if user == home:
                continue
            mine, other = module_of(user), module_of(home)
            if mine is None or other is None:
                continue
            if mine == other:
                needs[user].add(home)
                continue
            if other not in MODULES[mine].uses:
                out.append(Finding("arrow", user, f"{home}: {name}", f"{mine} may only use {', '.join(MODULES[mine].uses) or 'its own files'}"))
                continue
            opened = any(home == f"{other}/{door}" for door in MODULES[other].doors)
            if MODULES[mine].socket and other != "numbers" and not shown:
                out.append(Finding("socket", user, f"{home}: {name}", "a method of a user cannot reach this name, so ours may not"))
            elif not shown and not opened:
                out.append(
                    Finding("door", user, f"{home}: {name}", f"it is private to {other}, and its doors are: {', '.join(MODULES[other].doors) or 'none'}")
                )
    out += [
        Finding("cycle", ring[0], " ".join(ring[1:]), "these files need each other: split by concern, so that one is below the other") for ring in cycles(needs)
    ]
    return out


def cycles(needs: dict[str, set[str]]) -> list[list[str]]:
    """The groups of files that reach each other."""
    reach = {}
    for start in needs:
        seen, todo = set(), [start]
        while todo:
            for other in needs.get(todo.pop(), ()):
                if other not in seen:
                    seen.add(other)
                    todo.append(other)
        reach[start] = seen
    rings = {tuple(sorted({a} | {b for b in reach[a] if a in reach.get(b, ())})) for a in reach if a in reach[a]}
    return [list(ring) for ring in sorted(rings)]


def text_findings(path: str, text: str) -> list[Finding]:
    """What a file of `core/` says and how long it is. `path` has no ending."""
    out, lines = [], text.split("\n")
    if module_of(path) is None:
        out.append(Finding("module", path, "no module", "give its folder a line in `MODULES`"))
    if len(lines) - 1 > FILE_LINES:
        out.append(Finding("long-file", path, "", f"{len(lines) - 1} lines and {FILE_LINES} are allowed: split it by concern"))
    for name, _, body in bodies(lines):
        if len(body) + 2 > FUNCTION_LINES:
            out.append(Finding("long-function", path, name, f"{len(body) + 2} lines and {FUNCTION_LINES} are allowed"))
    for i, line in enumerate(lines):
        if (head := DEFINITION.match(line)) and head[1] == "pub " and not documented(lines, i):
            out.append(Finding("undocumented", path, head[3], "a public name needs a line with `///`"))
        if len(line) > WIDTH:
            out.append(Finding("wide", path, line.strip()[:60], f"line {i + 1} has {len(line)} characters and {WIDTH} are allowed"))
        if not path.startswith("inventory/") and (word := SHOP.search(line.partition("//")[0].replace("_", " "))):
            out.append(Finding("trade", path, word[0].lower(), f"line {i + 1}: only `inventory` may use a word of one trade"))
    return out


def documented(lines: list[str], at: int) -> bool:
    while at > 0 and lines[at - 1].startswith("@"):
        at -= 1
    return at > 0 and lines[at - 1].startswith("///")


def any_text_findings(path: str, text: str) -> list[Finding]:
    """What no Blood file of the repository may have."""
    out = []
    for i, line in enumerate(text.split("\n")):
        comment = line.partition("//")[2]
        if word := HISTORY.search(comment):
            out.append(Finding("history", path, word[0].lower(), f"line {i + 1}: say what the code does, not what it did"))
    return out


def twin_findings(files: dict[str, str]) -> list[Finding]:
    """The same body in two places."""
    found = defaultdict(list)
    for path, text in files.items():
        for name, _, body in bodies(text.split("\n")):
            tokens = re.findall(r"\w+|[^\w\s]", "\n".join(re.sub(r"//.*", "", line) for line in body))
            if len(tokens) >= TWIN:
                found[" ".join(tokens)].append(f"{path}:{name}")
    return [Finding("twin", min(places), " ".join(sorted(places)[1:]), "the same body twice: keep one") for places in found.values() if len(places) > 1]


def test_findings(files: dict[str, str], homes: dict[str, tuple[str, bool]], users: dict[str, set[str]]) -> list[Finding]:
    """Tests see the library as a user does, in `tests/`. Those in `core/tests/` are for the private parts of the file with the same path."""
    out = []
    reached = {user for name, (_, shown) in homes.items() if not shown for user in users.get(name, ())}
    for path in files:
        if not path.startswith("core/") or not path.endswith("_tests"):
            continue
        if not path.startswith("core/tests/"):
            out.append(Finding("test-place", path, "", "a test goes to `tests/`"))
        elif path.removeprefix("core/") not in reached:
            out.append(Finding("test-place", path, "", "it uses no private name, so it goes to `tests/`"))
        elif f"core/{path.removeprefix('core/tests/').removesuffix('_tests')}" not in files:
            out.append(Finding("test-place", path, "", "it has the name of no file of `core/`"))
    return out


def read_files() -> dict[str, str]:
    names = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.blood"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return {name.removesuffix(".blood"): (ROOT / name).read_text() for name in names if (ROOT / name).exists()}


def read_graph(core: dict[str, str]) -> tuple[dict[str, tuple[str, bool]], dict[str, set[str]]]:
    """The home of each name of `core/`, and the files that use it."""
    homes = {}
    for path, text in core.items():
        for line in text.split("\n"):
            if head := DEFINITION.match(line):
                homes[head[3]] = (path, head[1] != "priv ")
    names = [f"calibre.{name}" for name in homes]
    done = subprocess.run(["blood", "show", "--json", "--callers", *names], cwd=ROOT, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        sys.exit(f"blood show failed:\n{done.stderr[-2000:]}")
    users = defaultdict(set)
    for item in json.loads(done.stdout)["items"]:
        for caller in item["callers"]:
            if caller["file"].startswith("core/"):
                users[item["target"].removeprefix("calibre.")].add(caller["file"].removeprefix("core/").removesuffix(".blood"))
    if not users:
        sys.exit("blood show gave no caller at all: the check has nothing to read")
    return homes, users


def findings() -> list[Finding]:
    files = read_files()
    core = {
        path.removeprefix("core/"): text for path, text in files.items() if path.startswith("core/") and path != "core/package" and not path.endswith("_tests")
    }
    around = {path: text for path, text in files.items() if not path.startswith("core/") and not path.endswith("_tests")}
    homes, users = read_graph(core)
    out = graph_findings(homes, users) + twin_findings(core) + twin_findings(around) + test_findings(files, homes, users)
    for path, text in core.items():
        out += text_findings(path, text)
    for path, text in files.items():
        out += any_text_findings(path, text)
    return sorted(set(out))


def main() -> int:
    found = {finding.key(): finding for finding in findings()}
    debts = [line for line in DEBTS.read_text().split("\n") if line] if DEBTS.exists() else []
    if "--paid" in sys.argv:
        left = [line for line in debts if line in found]
        DEBTS.write_text("".join(f"{line}\n" for line in left))
        print(f"{len(debts) - len(left)} debts paid, {len(left)} left")
        debts = left
    new = [finding for key, finding in found.items() if key not in debts]
    paid = [line for line in debts if line not in found]
    for finding in new:
        print(f"{finding.rule}: {finding.where}: {finding.what}: {finding.why}")
    for line in paid:
        print(f"paid: {line.replace(chr(9), ': ')}: delete it with `python3 python/lint.py --paid`")
    print(f"design: {len(new)} new, {len(paid)} paid and still in debts.txt, {len(debts) - len(paid)} left to pay")
    return 1 if new or paid else 0


if __name__ == "__main__":
    sys.exit(main())
