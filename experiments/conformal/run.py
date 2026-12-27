"""Compare every conformal method of the core on the sales of VN2 and M5: the bounds, and the cost of the orders.

    export CALIBRE_PYTHON=~/Dev/calibre-python-fixed
    uv run --project $CALIBRE_PYTHON --frozen python experiments/conformal/run.py [--vn2 FOLDER] [--m5 FOLDER]

It builds the Blood program of this folder, fits each forecast once, and prints the tables of `README.md`. The forecasts
stay in `build/`. A row of each table is computed again with the Python calibre, which is not public yet.
"""

import argparse
import csv
import datetime
import hashlib
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import calibre
import numpy as np
import pandas as pd

POLICY = calibre.ProjectedOrderUpTo(2, round_orders=True)
"""The policy of `bounds.blood`: an order arrives after 2 weeks."""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = HERE / "build"
PROGRAM = BUILD / "conformal"

LEAD_TIME, STEP, HORIZON = 2, 3, 5
"""An order of week `t` arrives for week `t + STEP`. The names are those of `bounds.blood`."""
YEAR, YOUNG = 52, 13
"""The report covers a year. A series counts when its first sale is `YOUNG` weeks before it, or more."""
HOLDING, SHORTAGE = 0.2, 1.0
CRITICAL = SHORTAGE / (HOLDING + SHORTAGE)
LEVELS = (0.8, CRITICAL, 0.9)
LOWER = (0.6, 0.7)
"""More levels for `REFERENCE`, to tell the effect of a level from that of a method."""
MODELS = {"average": "average of 13 weeks", "trees": "boosted trees"}
SLOW = "SPCI"
"""It fits 100 trees per node and origin, so its bounds stay in `build/` too."""
ALONE, REFERENCE, TWIN = "Forecast alone", "Split", "Split interval"
"""The first one has no bound. The other costs are compared with those of `REFERENCE`. The upper end of `TWIN` is its bound, so it only shows as an interval."""
OFF = 0.05
"""A series is off when its coverage is further than this from the level."""
DRAWS, SPREAD = 2000, (2.5, 97.5)
"""Draws of the series for the range of a cost, and its percentiles."""
MINUTES = 10
ROUNDS = 5
RISE, FALL = "after a rise", "after a fall"
PYTHON, LOAD = "Python", "load average"
"""Lines of a timed round, next to those of the methods: the seconds of the Python calibre on `CHECKED`, and the load of the machine."""
CHECKED = {"vn2": "PID", "m5": "ACI"}
"""The method that the Python calibre runs again on each study."""
METHODS = {"PID": calibre.ConformalPID(), "ACI": calibre.ACI()}


@dataclass
class Trade:
    """Orders over consecutive origins, from a given stock."""

    first: int
    orders: int
    series: np.ndarray
    on_hand: np.ndarray
    in_transit: np.ndarray


@dataclass
class Study:
    """The sales of a set of series by week, and the origins of its forecasts."""

    name: str
    days: np.ndarray            # [T], first day of each week since 1970-01-01
    sales: np.ndarray           # [S, T]
    flags: np.ndarray           # [S, T], True in a week without stock, or empty
    attributes: list[list[str]]
    levels: list[list[int]]     # attributes of each level of the hierarchy
    labels: list[str]           # names of the levels, from the series to the total
    first: int                  # first origin
    early: int                  # origins that choose the settings, the last ones before the report
    trades: list[Trade] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.starts = (self.sales > 0).argmax(axis=1)
        self.origins = np.arange(self.first, self.sales.shape[1] - STEP)
        self.report = slice(len(self.origins) - YEAR, len(self.origins))
        # The sales of the last early target are known at the first origin of the report.
        end = self.report.start - STEP + 1
        self.choice = slice(end - self.early, end)
        self.kept = np.flatnonzero(self.starts <= self.origins[self.report.start] - YOUNG)
        # A neutral start: a week of recent sales in stock, and one in each week of transit.
        t = self.origins[self.report.start]
        week = np.ceil(self.sales[self.kept, t - YOUNG + 1 : t + 1].mean(axis=1))
        self.trades.insert(0, Trade(self.report.start, YEAR, self.kept, week, np.repeat(week, LEAD_TIME)))

    @property
    def folder(self) -> Path:
        return BUILD / self.name

    def words(self) -> bytes:
        """The fields that `read_study` reads, in its order."""
        inside = np.arange(self.sales.shape[1]) >= self.starts[:, None]
        parts = [array(self.days), array(self.starts), array(self.sales[inside], "<f4"), array(self.flags[inside] if self.flags.size else [])]
        parts.append(word(len(self.attributes)))
        parts += [array(np.unique(values, return_inverse=True)[1]) for values in self.attributes]
        parts.append(word(len(self.levels)))
        parts += [array(level) for level in self.levels]
        parts += [word(self.first), word(len(self.origins)), word(len(self.trades))]
        for t in self.trades:
            parts += [word(t.first), word(t.orders), array(t.series), array(t.on_hand, "<f4"), array(t.in_transit, "<f4")]
        return b"".join(parts)


def word(x: int) -> bytes:
    return np.array([x], "<u4").tobytes()


def array(values: Iterable, form: str = "<u4") -> bytes:
    values = np.ravel(values).astype(form)
    return word(values.size) + values.tobytes()


def rows(path: Path) -> list[list[str]]:
    with path.open(newline="") as lines:
        return list(csv.reader(lines))


def since_1970(text: str) -> int:
    return (datetime.date.fromisoformat(text) - datetime.date(1970, 1, 1)).days


def vn2(folder: Path) -> Study:
    sold = rows(folder / "week_8_sales.csv")
    keys = [tuple(row[:2]) for row in sold[1:]]
    tables = {}
    for name in ("in_stock", "initial_state", "master"):
        head, *body = rows(folder / f"week_0_{name}.csv")
        by_key = {tuple(row[:2]): row for row in body}
        tables[name] = head, [by_key[key] for key in keys]
    head, body = tables["in_stock"]
    if head != sold[0]:
        sys.exit("the weeks of the VN2 files differ")
    flags = np.array([[cell == "False" for cell in row[2:]] for row in body])
    head, body = tables["master"]
    groups = ["Store", "ProductGroup", "Division", "Department", "DepartmentGroup"]
    attributes = [[row[head.index(name)] for row in body] for name in groups]
    head, body = tables["initial_state"]
    stock, *transit = (np.array([float(row[head.index(name)]) for row in body]) for name in ("End Inventory", "In Transit W+1", "In Transit W+2"))
    days = np.array([since_1970(day) for day in sold[0][2:]])
    study = Study("vn2", days, np.array([row[2:] for row in sold[1:]], np.float32), flags, attributes, [[a] for a in range(len(groups))],
                  ["series", *groups, "total"], first=52, early=26)
    # The six decisions of the competition are the last origins, from its own stock.
    study.trades.append(Trade(len(study.origins) - 6, 6, np.arange(len(keys)), stock, np.stack(transit, axis=1)))
    return study


def m5(folder: Path) -> Study:
    head, *body = rows(folder / "sales_train_evaluation.csv")
    names = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    start = head.index("d_1")
    weeks = (len(head) - start) // 7
    # The first day is a Saturday, as in the weeks of Walmart. The two days after the last whole week go.
    sales = np.array([row[start : start + 7 * weeks] for row in body], np.float32).reshape(len(body), weeks, 7).sum(axis=2)
    levels = [[4], [3], [2], [1], [4, 2], [4, 1], [3, 2], [3, 1], [0], [0, 4]]
    labels = ["series", *(" x ".join(names[a].removesuffix("_id") for a in level) for level in levels), "total"]
    return Study("m5", since_1970("2011-01-29") + 7 * np.arange(weeks), sales, np.empty(0), [[row[head.index(name)] for row in body] for name in names],
                 levels, labels, first=116, early=52)


def prepare(study: Study) -> None:
    """Fit the forecasts of a study, unless they are there for the same sales and the same program."""
    words, done = study.words(), study.folder / "done"
    key = hashlib.sha256(words + PROGRAM.read_bytes()).hexdigest()
    if done.exists() and done.read_text() == key:
        return
    shutil.rmtree(study.folder, ignore_errors=True)
    study.folder.mkdir(parents=True)
    (study.folder / "study").write_bytes(words)
    start = time.perf_counter()
    program("fit", study.folder)
    done.write_text(key)
    print(f"{study.name}: fitted the forecasts in {time.perf_counter() - start:.0f} s", file=sys.stderr)


class Bench:
    """What the measures of a study and a model read."""

    def __init__(self, study: Study, model: str) -> None:
        self.study, self.model = study, model
        width = len(study.origins)
        self.level = np.fromfile(study.folder / "level", "<f4").astype(int)
        self.points = np.fromfile(study.folder / model, "<f4").reshape(-1, HORIZON, width)
        self.sales = np.fromfile(study.folder / "truth", "<f4").reshape(len(self.points), -1)
        self.point = self.points[:, STEP - 1]
        self.truth = self.sales[:, study.origins + STEP]
        count = len(study.sales)
        # A week without stock hides the demand of a series. Almost every group has a series without stock, so a group counts all.
        self.seen = np.isfinite(self.truth) & np.isfinite(self.point)
        if study.flags.size:
            self.seen[:count] &= ~study.flags[:, study.origins + STEP]
        self.seen[np.setdiff1d(np.arange(count), study.kept)] = False
        self.groups = self.cut(count)
        self.early_rise = self.changed(study.choice)[RISE]

    def cut(self, count: int) -> dict[str, np.ndarray]:
        """Cells `[N, YEAR]` of the report in each group: the levels, the rare series, and the weeks after a change of a series."""
        study, report = self.study, self.study.report
        seen = self.seen[:, report]
        groups = {label: seen & (self.level == k)[:, None] for k, label in enumerate(study.labels)}
        first = study.origins[report.start]
        # The weeks before the first sale are NaN, so a new product is not rare because it is new.
        window = self.sales[:count, first - YEAR + 1 : first + 1]
        rare = (window == 0).sum(axis=1) > np.isfinite(window).sum(axis=1) / 2
        groups["rare"] = seen & np.append(rare, np.zeros(len(seen) - count, bool))[:, None]
        for name, cells in self.changed(report).items():
            groups[name] = np.pad(cells, ((0, len(seen) - count), (0, 0)))
        return groups

    def changed(self, origins: slice) -> dict[str, np.ndarray]:
        """Cells `[S, O]` of the series after a sudden change of their sales. A launch is not a change."""
        study, count = self.study, len(self.study.sales)
        # Both averages only read the sales up to the origin.
        sums = np.cumsum(np.pad(np.nan_to_num(self.sales[:count]), ((0, 0), (1, 0))), axis=1)
        at = study.origins[origins] + 1
        now, before = (sums[:, at] - sums[:, at - 4]) / 4, (sums[:, at - 4] - sums[:, at - 4 - YOUNG]) / YOUNG
        cells = self.seen[:count, origins] & (np.maximum(now, before) >= 5) & (study.starts[:, None] <= at - 4 - YOUNG)
        return {RISE: cells & (now >= 2 * before), FALL: cells & (now <= before / 2)}

    def loss(self, upper: np.ndarray, level: float, origins: slice) -> float:
        """Mean pinball loss of the series. Without a finite bound, the policy orders up to the forecast, so that counts."""
        count = len(self.study.sales)
        seen = self.seen[:count, origins]
        bound = np.where(np.isfinite(upper), upper, self.point)[:count, origins][seen].astype(float)
        gap = self.truth[:count, origins][seen] - bound
        return float(np.maximum(level * gap, (level - 1) * gap).mean())


@dataclass
class Measures:
    """An entry at one level, over the report."""

    coverage: float             # share of the weeks of the series at or below the bound
    off: float                  # share of the series that are more than OFF from the level
    height: float               # units between the forecast and a finite bound
    loss: float
    early: float                # the loss of the early period
    early_rise: float           # share of its weeks after a rise with a finite bound that held
    groups: dict[str, float]    # coverage of each group, where an infinite bound counts as held
    open: dict[str, float]      # share of the weeks of each group without a finite bound
    costs: list[np.ndarray]     # [B] of each trade
    interval: tuple[float, float] | None = None  # coverage, and width of a finite one


def shares(cells: np.ndarray, groups: dict[str, np.ndarray]) -> dict[str, float]:
    """The share of true cells in each group."""
    return {name: float(cells[group].mean()) if group.any() else np.nan for name, group in groups.items()}


def measure(b: Bench, level: float, upper: np.ndarray, lower: np.ndarray | None, costs: list[np.ndarray]) -> Measures:
    report, count = b.study.report, len(b.study.sales)
    late, seen = upper[:, report], b.seen[:count, report]
    held = b.truth[:, report] <= late
    share = (held[:count] & seen).sum(axis=1)[b.study.kept] / seen.sum(axis=1)[b.study.kept]
    infinite = ~np.isfinite(late)
    finite = ~infinite[:count] & seen
    interval = None
    if lower is not None:
        low, high = lower[:count, report], late[:count]
        closed = np.isfinite(low) & finite
        interval = float((held[:count] & (b.truth[:count, report] >= low))[seen].mean()), float((high - low)[closed].mean())
    soon = upper[:count, b.study.choice]
    risen = float((np.isfinite(soon) & (b.truth[:count, b.study.choice] <= soon))[b.early_rise].mean())
    return Measures(float(held[:count][seen].mean()), float((np.abs(share - level) > OFF).mean()),
                    float((late[:count] - b.point[:count, report])[finite].mean()), b.loss(upper, level, report), b.loss(upper, level, b.study.choice), risen,
                    shares(held, b.groups), shares(infinite, b.groups), costs, interval)


def program(*words: object) -> str:
    return subprocess.run([PROGRAM, *map(str, words)], check=True, stdout=subprocess.PIPE, text=True, timeout=60 * MINUTES).stdout


def seconds_of(lines: str) -> list[tuple[str, float]]:
    return [(name, float(seconds)) for name, seconds in (line.split("\t") for line in lines.splitlines())]


def family(name: str) -> str:
    return name.split(",")[0]


def bounds(b: Bench, names: list[str], level: float, families: list[str]) -> dict[str, Measures]:
    """Replay the entries of `families` at a level, and measure them."""
    out = {}
    for part, kept in (([f for f in families if f != SLOW], False), ([f for f in families if f == SLOW], True)):
        if not part:
            continue
        folder = b.study.folder / f"{b.model}-{level:.3f}{'-slow' if kept else ''}"
        done = folder / "names"
        if not done.exists():
            folder.mkdir(exist_ok=True)
            lines = program("bounds", b.study.folder, b.model, repr(level), folder, *part)
            done.write_text(lines)
        for name in done.read_text().splitlines():
            path = folder / str(names.index(name))
            upper, lower = (np.fromfile(file, "<f4").reshape(b.point.shape) if file.exists() else None for file in (path.with_suffix(end) for end in (".upper", ".lower")))
            cells = np.fromfile(path.with_suffix(".cost"), "<f4").astype(float)
            costs = np.split(cells, np.cumsum([len(t.series) for t in b.study.trades])[:-1])
            out[name] = measure(b, level, upper, lower, costs)
        if not kept:
            shutil.rmtree(folder)
    return {name: out[name] for name in names if name in out}


@dataclass
class Result:
    """The measures of a study and a model, by level and entry."""

    bench: Bench
    levels: dict[float, dict[str, Measures]]
    lower: dict[float, Measures]    # REFERENCE at LOWER
    picks: dict[str, tuple[str, str]]   # the settings of each method that the early period chose: by loss, and by coverage after a rise

    def at(self, name: str, level: float = CRITICAL) -> Measures:
        return self.levels[level][name]

    @property
    def shown(self) -> list[str]:
        """The default of each method, and the settings that the early period chose."""
        names = list(self.levels[CRITICAL])
        return [name for name in names if family(name) in self.picks and (name == family(name) or name in self.picks[family(name)])]


def study_model(study: Study, model: str, names: list[str]) -> Result:
    b, families = Bench(study, model), list(dict.fromkeys(map(family, names)))
    levels = {level: bounds(b, names, level, families) for level in LEVELS}
    lower = {level: bounds(b, names, level, [REFERENCE])[REFERENCE] for level in LOWER}
    picks = {}
    for one in families:
        if one != TWIN:
            settings = {name: m for name, m in levels[CRITICAL].items() if family(name) == one}
            picks[one] = (min(settings, key=lambda name: settings[name].early), min(settings, key=lambda name: abs(settings[name].early_rise - CRITICAL)))
    return Result(b, levels, lower, picks)


def table(title: str, head: list[str], body: list[list[str]]) -> None:
    print(f"\n### {title}\n\n| {' | '.join(head)} |\n|---|{'---:|' * (len(head) - 1)}")
    for row in body:
        print(f"| {' | '.join(row)} |")


def percent(x: float) -> str:
    return "" if np.isnan(x) else f"{100 * x:.1f}"


def by_chance(level: float) -> float:
    """Share of series off the level when each week is a draw of its own, and the bound is right."""
    held = np.arange(YEAR + 1)
    chance = np.array([math.comb(YEAR, k) * level**k * (1 - level) ** (YEAR - k) for k in held])
    return float(chance[np.abs(held / YEAR - level) > OFF].sum())


def early_table(results: list[Result]) -> None:
    """The two numbers that chose the settings. The chosen ones are bold."""
    head, names = ["Method"], list(results[0].levels[CRITICAL])
    for r in results:
        where = f"{r.bench.study.name.upper()}, {MODELS[r.bench.model]}"
        head += [f"{where}, loss", f"held {RISE}"]
    body = []
    for name in names:
        if family(name) == TWIN or sum(family(other) == family(name) for other in names) == 1:
            continue
        row = [name]
        for r in results:
            for text, pick in zip((f"{r.at(name).early:.3f}", percent(r.at(name).early_rise)), r.picks[family(name)], strict=True):
                row.append(f"**{text}**" if name == pick else text)
        body.append(row)
    table("The earlier weeks, which chose the settings", head, body)


def coverage_table(r: Result) -> None:
    body = []
    for name in r.shown:
        m = r.at(name)
        body.append([name, *(percent(r.at(name, level).coverage) for level in LEVELS), *(percent(r.at(name, level).off) for level in LEVELS),
                     percent(m.open["series"]), f"{m.height:.2f}", f"{m.loss:.3f}"])
    body.append(["*right by chance*", *map(percent, LEVELS), *(percent(by_chance(level)) for level in LEVELS), "", "", ""])
    asked = [f"{100 * level:.0f}%" for level in LEVELS]
    table(f"Bounds on {r.bench.study.name.upper()}, {MODELS[r.bench.model]}",
          ["Method", *(f"held at {a}" for a in asked), *(f"off at {a}" for a in asked), "no bound", "height", "loss"], body)


def group_table(r: Result) -> None:
    groups = list(r.at(REFERENCE).groups)
    table(f"Coverage at {percent(CRITICAL)}% on {r.bench.study.name.upper()} by group, {MODELS[r.bench.model]}", ["Method", *groups, f"no bound {RISE}"],
          [[name, *(percent(r.at(name).groups[g]) for g in groups), percent(r.at(name).open[RISE])] for name in r.shown])


def draws(count: int) -> np.ndarray:
    """How often each draw takes each series `[DRAWS, B]`. Every method gets the same draws."""
    return np.random.default_rng(0).multinomial(count, np.full(count, 1 / count), DRAWS).astype(np.float32)


def cost_cells(cost: np.ndarray, reference: np.ndarray, taken: np.ndarray, digits: int = 1) -> tuple[str, str, tuple[float, float]]:
    """A cost in thousands, the difference from the reference, and the range of the cost."""
    drawn, base = taken @ cost, taken @ reference
    low, high = np.percentile(drawn, SPREAD) / 1000
    less, more = np.percentile(100 * (drawn - base) / base, SPREAD)
    change = 100 * (cost.sum() / reference.sum() - 1)
    beside = "" if cost is reference else f"{change:+.1f}% ({less:+.1f} to {more:+.1f})"
    return f"{cost.sum() / 1000:,.{digits}f} ({low:,.{digits}f} to {high:,.{digits}f})", beside, (low, high)


def cost_table(results: list[Result], trade: int, what: str, digits: int) -> None:
    study = results[0].bench.study
    taken = draws(len(study.trades[trade].series))
    shown = [name for name in results[0].levels[CRITICAL] if any(name in r.shown for r in results)]
    cells: dict[str, list[str]] = {name: [name] for name in shown}
    head, notes = ["Method"], []
    for r in results:
        cost = {name: r.at(name).costs[trade] for name in shown}
        ranges = {}
        for name in shown:
            text, beside, ranges[name] = cost_cells(cost[name], cost[REFERENCE], taken, digits)
            cells[name] += [text, beside]
        head += [f"{MODELS[r.bench.model]}, cost", f"against {REFERENCE}"]
        best = min(shown, key=lambda name: cost[name].sum())
        above = [name for name in shown if ranges[name][0] > ranges[best][1]]
        notes.append(f"{MODELS[r.bench.model]}: the lowest cost is that of {best}. The ranges that do not overlap with its range: {'; '.join(above) or 'none'}.")
    table(f"Cost of {what} on {study.name.upper()}, in thousands", head, list(cells.values()))
    print("\n" + "\n".join(notes))


def sweep_table(results: list[Result]) -> None:
    body = []
    for r in results:
        taken, reference = draws(len(r.bench.study.kept)), r.at(REFERENCE).costs[0]
        for level, m in sorted({**r.lower, **{level: r.at(REFERENCE, level) for level in LEVELS}}.items()):
            text, beside, _ = cost_cells(m.costs[0], reference, taken)
            body.append([f"{r.bench.study.name.upper()}, {MODELS[r.bench.model]}", f"{100 * level:.0f}%", text, beside])
    table(f"Cost of a year with {REFERENCE} at other levels, in thousands", ["Sales and forecast", "Level", "Cost", f"against {100 * CRITICAL:.0f}%"], body)


def interval_table(results: list[Result]) -> None:
    body = []
    for r in results:
        for name in [TWIN, *(name for name in r.shown if r.at(name).interval)]:
            body.append([f"{r.bench.study.name.upper()}, {MODELS[r.bench.model]}", name,
                         *(cell for level in LEVELS for cell in (percent(r.at(name, level).interval[0]), f"{r.at(name, level).interval[1]:.2f}"))])
    table("Intervals of the methods with two ends", ["Sales and forecast", "Method", *(
        cell for level in LEVELS for cell in (f"held at {100 * (2 * level - 1):.0f}%", "width"))], body)


def time_rounds(b: Bench, families: list[str]) -> list[dict[str, float]]:
    """The seconds of the default settings of each method, by round. A round runs every method once, and stays in `build/` as a whole."""
    out = []
    for i in range(ROUNDS):
        path = b.study.folder / f"round-{i}"
        if not path.exists():
            lines = program("time", b.study.folder, b.model, repr(CRITICAL), *families)
            _, _, seconds = calibre_bounds(b, METHODS[CHECKED[b.study.name]], CRITICAL)
            path.write_text(f"{lines}{PYTHON}\t{seconds:.6f}\n{LOAD}\t{os.getloadavg()[0]:.1f}\n")
        out.append(dict(seconds_of(path.read_text())))
    return out


def time_table(results: list[Result], names: list[str]) -> dict[str, dict[str, float]]:
    """The median of each line of the rounds, by study."""
    families = [f for f in dict.fromkeys(map(family, names)) if f not in (TWIN, ALONE)]
    rounds = {r.bench.study.name: time_rounds(r.bench, families) for r in results if r.bench.model == "average"}
    found = {study: {name: statistics.median(one[name] for one in every) for name in every[0]} for study, every in rounds.items()}
    table(f"Milliseconds of `replay`, median of {ROUNDS} rounds in turns", ["Method", *(study.upper() for study in found)],
          [[name, *(f"{1000 * taken[name]:,.1f}" for taken in found.values())] for name in families])
    loads = [one[LOAD] for every in rounds.values() for one in every]
    print(f"\n{os.cpu_count()} cores, load average {min(loads):.0f} to {max(loads):.0f} during the rounds.")
    return found


def calibre_bounds(b: Bench, method: calibre.conformal.Calibrator, level: float) -> tuple[np.ndarray, np.ndarray, float]:
    """The bounds `[N, O]` of the Python calibre on the same forecasts, and the seconds of its `replay`."""
    study, inside = b.study, np.isfinite(b.sales)
    names = np.array([f"n{100000 + i}" for i in range(len(b.sales))])
    days = pd.DatetimeIndex(study.days.astype("datetime64[D]").astype("datetime64[ns]"), freq="7D")
    panel = calibre.Panel(names, days, "7D", b.sales[inside], np.append(0, np.cumsum(inside.sum(axis=1))), inside.argmax(axis=1))
    forecasts = calibre.PointForecasts(b.points, names, days[study.origins])
    start = time.perf_counter()
    r = calibre.replay(forecasts, panel, level=level, calibrator=method, target=POLICY.target)
    return r.upper[:, 0], r.lower[:, 0], time.perf_counter() - start


def calibre_costs(b: Bench, upper: np.ndarray) -> list[np.ndarray]:
    """The costs `[B]` of each trade, with the policy and the settlement of the Python calibre."""
    out = []
    for t in b.study.trades:
        at, first = slice(t.first, t.first + t.orders), b.study.origins[t.first] + 1
        stepper = calibre.PolicyStepper(POLICY, b.point[t.series, None, at], upper[t.series, None, at], b.points[t.series, :LEAD_TIME, at])
        state = calibre.InventoryState(t.on_hand.astype(np.float32), t.in_transit.reshape(-1, LEAD_TIME).astype(np.float32))
        demand = b.sales[t.series, first : first + t.orders + LEAD_TIME]
        settled = calibre.rollout(state, demand, stepper, holding=HOLDING, shortage=SHORTAGE, order_steps=t.orders).settlements[LEAD_TIME:]
        out.append(np.sum([cost for week in settled for cost in (week.holding_cost, week.shortage_cost)], axis=0, dtype=float))
    return out


def numbers(m: Measures) -> np.ndarray:
    """Every number that a table reads."""
    return np.array([m.coverage, m.off, m.height, m.loss, m.early, m.early_rise, *m.groups.values(), *m.open.values(), *(m.interval or ()), *(cost.sum() for cost in m.costs)])


def again(r: Result, name: str, method: calibre.conformal.Calibrator, level: float = CRITICAL) -> tuple[Measures, Measures]:
    """The measures of an entry, and those of the Python calibre. It stops when a number differs."""
    mine = r.lower[level] if level in r.lower else r.at(name, level)
    upper, lower, _ = calibre_bounds(r.bench, method, 2 * level - 1 if mine.interval else level)
    other = measure(r.bench, level, upper, lower if mine.interval else None, calibre_costs(r.bench, upper))
    if not np.allclose(numbers(mine), numbers(other), rtol=1e-5, atol=1e-9, equal_nan=True):
        sys.exit(f"{r.bench.study.name}, {r.bench.model}, {name} at {level}: calibre has {numbers(other)}, not {numbers(mine)}")
    return mine, other


def check_table(results: list[Result], times: dict[str, dict[str, float]]) -> None:
    """Compute a row of each table again with the Python calibre, and show one number of it."""
    body = []
    for r in results:
        study, name = r.bench.study, CHECKED[r.bench.study.name]
        where = f"{study.name.upper()}, {MODELS[r.bench.model]}"
        for level in LEVELS:
            mine, other = again(r, name, METHODS[name], level)
        body.append([f"Bounds on {where}", f"{name}, held at 90%", percent(mine.coverage), percent(other.coverage)])
        mine, other = again(r, name, METHODS[name])
        body.append([f"Groups of {where}", f"{name}, {RISE}", *(percent(m.groups[RISE]) for m in (mine, other))])
        body.append([f"Cost on {where}", name, *(f"{m.costs[0].sum() / 1000:,.1f}" for m in (mine, other))])
        if len(study.trades) > 1:
            body.append([f"Competition on {where}", name, *(f"{m.costs[1].sum() / 1000:,.3f}" for m in (mine, other))])
        if r.bench.model == "average":
            body.append([f"Earlier weeks of {where}", f"{name}, held {RISE}", *(percent(m.early_rise) for m in (mine, other))])
            body.append([f"Milliseconds on {study.name.upper()}", name, *(f"{1000 * times[study.name][key]:,.1f}" for key in (name, PYTHON))])
    first = results[0]
    where = f"{first.bench.study.name.upper()}, {MODELS[first.bench.model]}"
    mine, other = again(first, REFERENCE, calibre.RollingSplit(), LOWER[-1])
    body.append([f"Other levels on {where}", f"{REFERENCE} at {100 * LOWER[-1]:.0f}%", *(f"{m.costs[0].sum() / 1000:,.1f}" for m in (mine, other))])
    mine, other = again(first, "EnbPI", calibre.EnbPI(YEAR))
    body.append([f"Intervals on {where}", "EnbPI, width at 67%", f"{mine.interval[1]:.2f}", f"{other.interval[1]:.2f}"])
    table("The same numbers from the Python calibre", ["Table", "Number", "Blood", "Python"], body)


def check_origins(study: Study, names: list[str]) -> None:
    """Change the sales after an origin of the report. No bound may move up to that origin, and every method must move later."""
    last = study.report.start + YEAR // 2
    after = study.origins[last] + 1
    sales = study.sales.copy()
    sales[:, after:] = 5 * sales[:, after:] + 400
    other = replace(study, name=f"{study.name}-changed", sales=sales, trades=[])
    prepare(other)
    families = list(dict.fromkeys(map(family, names)))
    for model in MODELS:
        found = []
        for one in (study, other):
            folder = one.folder / "moved"
            folder.mkdir(exist_ok=True)
            program("bounds", one.folder, model, repr(CRITICAL), folder, *families)
            found.append([np.fromfile(folder / f"{i}.upper", "<f4").reshape(-1, len(study.origins)) for i in range(len(names))])
            shutil.rmtree(folder)
        for name, mine, moved in zip(names, *found, strict=True):
            if not np.array_equal(mine[:, : last + 1], moved[:, : last + 1], equal_nan=True):
                sys.exit(f"{study.name}, {model}, {name}: a bound reads a sale from after its origin")
            if np.array_equal(mine[:, last + 1 :], moved[:, last + 1 :], equal_nan=True):
                sys.exit(f"{study.name}, {model}, {name}: the changed sales move no bound, so the check says nothing")
    print(f"{study.name}: no bound reads a sale from after its origin", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vn2", type=Path, default=Path("~/data/vn2"), help="folder with the VN2 files, as week_8_sales.csv")
    parser.add_argument("--m5", type=Path, default=Path("~/data/m5"), help="folder with sales_train_evaluation.csv")
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    path = f"{Path.home()}/.blood/bin:{os.environ['PATH']}"
    subprocess.run(["blood", "build", "conformal.main", "-o", PROGRAM], cwd=ROOT, env=os.environ | {"PATH": path}, check=True, stdout=sys.stderr)
    names = program("list").splitlines()
    results = []
    for study in (vn2(args.vn2.expanduser()), m5(args.m5.expanduser())):
        prepare(study)
        if study.name == "vn2":
            check_origins(study, names)
        found = [study_model(study, model, names) for model in MODELS]
        for r in found:
            coverage_table(r)
        for r in found:
            group_table(r)
        cost_table(found, 0, "a year of orders", 1)
        if len(study.trades) > 1:
            cost_table(found, 1, "the six orders of the competition", 3)
        results += found
    early_table(results)
    sweep_table(results)
    interval_table(results)
    times = time_table(results, names)
    check_table(results, times)


if __name__ == "__main__":
    main()
