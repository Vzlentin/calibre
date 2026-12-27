#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.4"]
# ///
"""Which past errors should `MinTShrink` learn its weights from? This makes the tables of the README.

    ./run.py             build, forecast every node, measure the six early blocks, print their tables
    ./run.py check       the proofs of the README, on the forecasts of the first step
    ./run.py final       read the last 8 order weeks. It measures them once, and then prints what it found
    ./run.py tables      print the tables again
    ./run.py details     every version and comparison, all of "Why", the survivors, and the RMSE and the MAE at each level

VN2 is in `--vn2` and M5 in `--m5`. Everything it writes goes to `dist/`, about 3 GB. A step whose code did not change keeps
its files. The program runs on `THREADS` threads, and a run above `MOST_GB` is refused.
"""

import argparse
import csv
import datetime
import hashlib
import math
import os
import re
import resource
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

THREADS, MOST_GB = 8, 12
os.environ |= {name: str(THREADS) for name in ("BLOOD_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")}

import numpy as np  # noqa: E402, it reads the number of threads when it loads

HERE = Path(__file__).resolve().parent
CORE = HERE.parent.parent / "core"
DIST = HERE / "dist"
PROGRAM = DIST / "mint"
DATASETS = ("vn2", "m5")
LEVELS = {
    "vn2": ["series", "store", "product group", "division", "department", "department group", "total"],
    "m5": ["series", "state", "store", "category", "department", "state x category", "state x department", "store x category", "store x department",
           "item", "item x state", "total"],
}
FORECASTERS = {"averages": "averages", "seasonal": "seasonal naive", "ar1": "AR(1)", "trees": "trees"}

VERSIONS = {
    "none": "none",
    "ols": "`Ols`",
    "wls_struct": "`WlsStruct`",
    "wls_var": "`WlsVar`",
    "today": "`MinTShrink` of today",
    "today_mean": "the same, around the mean",
    "step_zero": "one step, around 0",
    "step_mean": "one step, around the mean",
    "covered_zero": "covered week, around 0",
    "covered_mean": "covered week, around the mean",
}
"""The two of today learn from 52 origins. The last four learn from the same 50, those whose covered week is over. Only the tables by level
and `check` read `today_mean`."""
README_VERSIONS = ("none", "wls_var", "today", "step_zero", "covered_zero")
QUESTIONS = {
    "a": ("Around the mean, against around 0", [("step_mean", "step_zero"), ("covered_mean", "covered_zero")]),
    "b": ("Covered week, against one step", [("covered_zero", "step_zero"), ("covered_mean", "step_mean")]),
}
"""Each pair is a change and what it changes."""
SHORT = {
    ("step_mean", "step_zero"): "one step",
    ("covered_mean", "covered_zero"): "covered week",
    ("covered_zero", "step_zero"): "around 0",
    ("covered_mean", "step_mean"): "around the mean",
}
"""What the two sides of a pair share."""
AGAINST_TODAY = (("step_mean", "step_zero"), ("covered_zero", "step_zero"))
"""The pairs of the README: the errors of today, with one thing changed."""
MEASURES = ("RMSE, series", "RMSE, groups", "MAE, series", "MAE, groups", "cost")
ORDERS, YEAR = 8, 52
FACTS = 7
"""Numbers of a series in a block of orders. The names are those of `study.blood` and `orders.blood`."""
DRAWS, SPREAD = 2000, (2.5, 97.5)
SURE = 0.05
"""The largest p of a gain, corrected with Holm for all the comparisons of the tables."""
MOST_AGAINST = 1
"""Early blocks that can go against a gain."""


def run(*words: object) -> str:
    """What the program prints. It stops this script when it fails, or when it takes more memory than `MOST_GB`."""
    timer = ["/usr/bin/time", "-l"] if sys.platform == "darwin" else []
    done = subprocess.run([*timer, PROGRAM, *map(str, words)], capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stdout + done.stderr)
    if found := re.search(r"(\d+)\s+peak memory footprint", done.stderr):
        peak = int(found[1]) / 1e9
        print(f"{' '.join(map(str, words[:2]))} {words[-1] if len(words) == 4 else ''}: {peak:.1f} GB", file=sys.stderr)
        if peak > MOST_GB:
            sys.exit(f"the program took {peak:.1f} GB, above {MOST_GB}")
    return done.stdout


def digest(*files: Path) -> str:
    """Of the core and of some files of the program."""
    found = hashlib.sha256()
    for path in [*sorted(CORE.rglob("?*.blood")), *files]:
        found.update(path.read_bytes())
    return found.hexdigest()


def once(stamp: Path, key: str, work: Callable[..., object], *args: object) -> None:
    """Do some work, unless it is there for this key."""
    if not stamp.exists() or stamp.read_text() != key:
        stamp.unlink(missing_ok=True)
        work(*args)
        stamp.write_text(key)


def rows(path: Path) -> list[list[str]]:
    with path.open(newline="") as lines:
        return list(csv.reader(lines))


def write(folder: Path, name: str, values: Iterable, form: str) -> None:
    np.asarray(values).astype(form).tofile(folder / name)


def codes(columns: Iterable[list[str]]) -> np.ndarray:
    """The place of each value among the sorted ones of its column."""
    return np.concatenate([np.unique(column, return_inverse=True)[1] for column in columns])


def prepare_vn2(data: Path, folder: Path) -> None:
    head, *body = rows(data / "week_8_sales.csv")
    names, *master = rows(data / "week_0_master.csv")
    by_series = {tuple(row[:2]): row for row in master}
    master = [by_series[tuple(row[:2])] for row in body]
    write(folder, "units", [list(map(float, row[2:])) for row in body], "<f4")
    write(folder, "codes", codes([row[names.index(name)] for row in master] for name in ("Store", "ProductGroup", "Division", "Department", "DepartmentGroup")), "<u4")
    write(folder, "products", codes([[row[1] for row in body]]), "<u4")
    write(folder, "days", [(datetime.date.fromisoformat(day) - datetime.date(1970, 1, 1)).days for day in head[2:]], "<u4")


def prepare_m5(data: Path, folder: Path) -> None:
    head, *body = rows(data / "sales_train_evaluation.csv")
    start = head.index("d_1")
    days = len(head) - start
    write(folder, "units", [list(map(float, row[start:])) for row in body], "<f4")
    columns = [[row[head.index(name)] for row in body] for name in ("item_id", "dept_id", "cat_id", "store_id", "state_id")]
    write(folder, "codes", codes(columns), "<u4")
    write(folder, "products", codes(columns[:1]), "<u4")
    names, *calendar = rows(data / "calendar.csv")
    # The trees also read the prices and the events of the days that they forecast. All of them are inside the sales.
    column = {name: [row[names.index(name)] for row in calendar[:days]] for name in ("date", "wm_yr_wk", "event_type_1", "snap_CA", "snap_TX", "snap_WI")}
    write(folder, "days", [(datetime.date.fromisoformat(day) - datetime.date(1970, 1, 1)).days for day in column["date"]], "<u4")
    kinds = ["NA", "Cultural", "National", "Religious", "Sporting"]
    write(folder, "events", [kinds.index(kind or "NA") for kind in column["event_type_1"]], "<f4")
    write(folder, "snap", [[float(cell) for cell in column[f"snap_{state}"]] for state in ("CA", "TX", "WI")], "<f4")
    weeks = {week: w for w, week in enumerate(dict.fromkeys(column["wm_yr_wk"]))}
    write(folder, "price_week", [weeks[week] for week in column["wm_yr_wk"]], "<u4")
    places = {(store, item): s for s, (item, store) in enumerate(zip(columns[0], columns[3], strict=True))}
    prices = np.zeros((len(body), len(weeks)), "<f4")
    with (data / "sell_prices.csv").open(newline="") as lines:
        reader = csv.reader(lines)
        if next(reader) != ["store_id", "item_id", "wm_yr_wk", "sell_price"]:
            sys.exit("sell_prices.csv has other columns")
        for store, item, week, price in reader:
            if week in weeks:
                prices[places[store, item], weeks[week]] = float(price)
    prices.tofile(folder / "prices")


def build() -> None:
    DIST.mkdir(exist_ok=True)
    subprocess.run(["blood", "build", "mint.main", "-o", PROGRAM], cwd=HERE, check=True, stdout=sys.stderr)


def forecast(data: dict[str, Path]) -> None:
    """Read the sales and forecast every node, once for each forecaster."""
    key = digest(HERE / "study.blood", HERE / "forecasts.blood")
    for name in DATASETS:
        folder = DIST / name
        folder.mkdir(exist_ok=True)
        prepare = {"vn2": prepare_vn2, "m5": prepare_m5}[name]
        once(folder / "sales.done", str(data[name]), prepare, data[name], folder)
        for forecaster in FORECASTERS:
            once(folder / f"{forecaster}.done", key, run, "forecast", name, folder, forecaster)


@dataclass
class Change:
    """The change of a measure in percent, below 0 for a gain."""

    percent: float
    range: tuple[float, float]
    p: float
    blocks: float   # share of the blocks with this sign
    origins: float  # share of the origins with this sign, NaN for a cost


def share_of_sign(new: np.ndarray, old: np.ndarray, size: int, root: float, percent: float) -> float:
    """Share of the runs of `size` columns of two losses `[L, O]` whose change has the sign of `percent`."""
    parts = [x.reshape(len(x), -1, size).sum(axis=2) ** root for x in (new, old)]
    return float((np.sign((parts[0] / parts[1] - 1).mean(axis=0)) == np.sign(percent)).mean())


class Case:
    """What the program found with the forecasts of one forecaster, for the early blocks or the final one."""

    def __init__(self, dataset: str, forecaster: str, period: str) -> None:
        self.dataset, self.forecaster = dataset, forecaster
        home = DIST / dataset
        self.folder = home / f"{forecaster}-{period}"
        self.level = np.fromfile(home / "level", "<f4").astype(int)
        products = np.fromfile(home / "products", "<u4").astype(int)
        self.count, nodes = len(products), len(self.level)
        self.items = products.max() + 1
        self.errors = {v: self.read(f"{v}.errors").reshape(nodes, -1) for v in VERSIONS}
        self.width = self.errors["none"].shape[1]
        self.costs = {v: self.read(f"{v}.costs").reshape(-1, self.count, FACTS) for v in VERSIONS}
        self.products = products
        above, below = np.fromfile(home / "members", "<f4").astype(int).reshape(-1, 2).T
        self.members = above, below
        # A group of a single product is drawn with it. The others are summed again from the products of a draw.
        first = np.full(nodes, self.items)
        last = np.full(nodes, -1)
        np.minimum.at(first, above, products[below])
        np.maximum.at(last, above, products[below])
        self.owner = np.where(first == last, first, -1)
        self.owner[: self.count] = products
        self.mixed = [bool((self.owner[self.level == k] < 0).any()) for k in range(self.level.max() + 1)]
        self.taken = np.random.default_rng(0).multinomial(self.items, np.full(self.items, 1 / self.items), DRAWS).astype("<f4")

    def read(self, name: str) -> np.ndarray:
        return np.fromfile(self.folder / name, "<f4")

    def past(self, name: str) -> np.ndarray:
        """The past errors `[B, N, T]` of a `step` or of the `covered` week, at the first order of each block."""
        return self.read(f"{name}.past").reshape(-1, len(self.level), YEAR if name == "step" else YEAR - 2).astype(float)

    @cache
    def losses(self, version: str, power: int) -> np.ndarray:
        """The sum of the errors at this power `[L, O]`."""
        size = np.abs(self.errors[version].astype(float)) ** power
        return np.stack([size[self.level == k].sum(axis=0) for k in range(len(self.mixed))])

    @cache
    def drawn(self, version: str, power: int) -> np.ndarray:
        """The mean of the errors at this power, for each level and each draw of the products `[L, DRAWS]`.

        The groups are the sums of their series, so this is only for a version that adds up. For `none`, only the row of the
        series counts.
        """
        errors = self.errors[version]
        out = []
        for k, mixed in enumerate(self.mixed):
            nodes = np.flatnonzero(self.level == k)
            if not mixed:
                size = np.zeros(self.items)
                np.add.at(size, self.owner[nodes], (np.abs(errors[nodes].astype(float)) ** power).sum(axis=1))
                known = np.bincount(self.owner[nodes], minlength=self.items) * self.width
                out.append((self.taken @ size) / (self.taken @ known))
                continue
            above, below = self.members
            inside = self.level[above] == k
            place = np.searchsorted(nodes, above[inside])
            parts = np.zeros((self.items, len(nodes), self.width), "<f4")
            np.add.at(parts, (self.products[below[inside]], place), errors[below[inside]])
            sums = self.taken @ parts.reshape(self.items, -1)
            out.append((np.abs(sums) ** power).mean(axis=1))
        return np.stack(out)

    def measured(self, version: str, measure: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The value of a measure `[L]`, its draws `[L, DRAWS]` and the losses `[L, O]` that make it. A cost has one row, and a column per block."""
        if measure == "cost":
            cost = self.costs[version][:, :, :2].astype(float).sum(axis=2)
            own = np.zeros(self.items)
            np.add.at(own, self.products, cost.sum(axis=0))
            return cost.sum(keepdims=True)[0], (self.taken @ own)[None], cost.sum(axis=1)[None]
        kind, where = measure.split(", ")
        power = 2 if kind == "RMSE" else 1
        rows = slice(0, 1) if where == "series" else slice(1, None)
        count = np.bincount(self.level)[rows, None] * self.width
        losses = self.losses(version, power)[rows]
        root = 1 / power
        return (losses.sum(axis=1) / count[:, 0]) ** root, self.drawn(version, power)[rows] ** root, losses

    def percent(self, version: str, base: str, measure: str) -> float:
        """The change from `base` to `version`. For the groups, the mean of the changes of their levels."""
        return 100 * float((self.measured(version, measure)[0] / self.measured(base, measure)[0] - 1).mean())

    def change(self, version: str, base: str, measure: str) -> Change:
        """`percent`, and how sure it is."""
        percent = self.percent(version, base, measure)
        (_, new_drawn, new), (_, old_drawn, old) = (self.measured(v, measure) for v in (version, base))
        drawn = 100 * (new_drawn / old_drawn - 1).mean(axis=0)
        error = drawn.std()
        p = math.erfc(abs(percent) / error / math.sqrt(2)) if error else 1.0
        root = 0.5 if measure.startswith("RMSE") else 1.0
        low, high = np.percentile(drawn, SPREAD)
        if measure == "cost":
            return Change(percent, (float(low), float(high)), p, share_of_sign(new, old, 1, root, percent), math.nan)
        return Change(percent, (float(low), float(high)), p, *(share_of_sign(new, old, size, root, percent) for size in (ORDERS, 1)))

    def held(self, version: str) -> float:
        """Share of the bounds that hold."""
        return float(self.costs[version][:, :, 2].mean() / ORDERS)

    def flattery(self, version: str) -> float:
        """The RMSE of the year that sets the weights and the bounds, over that of the orders after it."""
        year, known, orders, all_known = self.costs[version][:, :, 3:].astype(float).sum(axis=(0, 1))
        return math.sqrt(year / known / (orders / all_known))

    def gaps(self, values: np.ndarray) -> np.ndarray:
        """Each group less the sum of its series, from the values `[N, ...]` of the nodes."""
        above, below = self.members
        out = values[self.count :].copy()
        np.add.at(out, above - self.count, -values[below])
        return out

    def incoherence(self) -> float:
        """How far the groups of the forecasts are from the sums of their series, over their own errors. The sales add up."""
        errors = self.errors["none"].astype(float)
        return float(np.sqrt((self.gaps(errors) ** 2).sum() / (errors[self.count :] ** 2).sum()))


def shrinkage(errors: np.ndarray) -> tuple[float, float]:
    """The shrinkage of `shrinkage_of` in `core/reconcile/solve/project.blood` for errors `[N, T]`, and the condition of the shrunk correlations.

    With more nodes than periods, their least eigenvalue is the shrinkage, and the largest comes from the products of the periods.
    """
    t = errors.shape[1]
    z = errors / np.sqrt(np.maximum((errors**2).mean(axis=1, keepdims=True), 1e-12))
    products = z.T @ z
    own = (z**2).sum(axis=1)
    pairs = (products**2).sum() - (own**2).sum()
    fourths = ((z**2).sum(axis=0) ** 2).sum() - (z**4).sum()
    kept = float(np.clip(t / (t - 1) ** 3 * (fourths - pairs / t) / (pairs / t**2), 0, 1))
    return kept, (kept + (1 - kept) * np.linalg.eigvalsh(products / t)[-1]) / kept


@dataclass
class Reason:
    """What the past errors of a case look like, as a mean over the first orders of the blocks."""

    periods: int
    left: float             # periods that are left after the correlation between them
    bias: tuple[float, float]  # share of the squared mean in the mean square, for the series and the groups
    luck: float             # the share that errors without a bias would show
    kept: tuple[float, float]  # shrinkage around 0 and around the mean
    condition: tuple[float, float]


def reason(case: Case, name: str) -> Reason:
    blocks = case.past(name)
    found = []
    for past in blocks:
        t = past.shape[1]
        square = (past**2).mean(axis=1)
        known = square > 0
        mean = past.mean(axis=1, keepdims=True)
        share = mean[:, 0][known] ** 2 / square[known]
        series = np.flatnonzero(known) < case.count
        centred = past - mean
        moving = (centred**2).sum(axis=1) > 0
        z = centred[moving]
        # The correlation at each lag up to a quarter, as a mean over the nodes.
        # A sum of products around the mean of `t` periods is too low by this much when they are independent.
        lags = [float(((z[:, k:] * z[:, :-k]).sum(axis=1) / (z**2).sum(axis=1)).mean()) + (1 - k / t) / (t - 1) for k in range(1, 14)]
        left = t / max(1 + 2 * sum((1 - k / t) * r for k, r in enumerate(lags, 1)), 1 / t)
        zero, around = shrinkage(past), shrinkage(centred)
        found.append((min(left, t), share[series].mean(), share[~series].mean(), zero[0], around[0], zero[1], around[1]))
    left, bias, groups, zero, around, wide, narrow = np.mean(found, axis=0)
    return Reason(blocks.shape[2], left, (bias, groups), 1 / left, (zero, around), (wide, narrow))


def holm(values: list[float]) -> list[float]:
    """The p of each comparison, corrected for all of them."""
    out, worst = [0.0] * len(values), 0.0
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        worst = max(worst, min(1.0, (len(values) - rank) * values[i]))
        out[i] = worst
    return out


def table(title: str, head: list[str], body: list[list[str]]) -> None:
    print(f"\n### {title}\n\n| {' | '.join(head)} |\n|---|{'---:|' * (len(head) - 1)}")
    for row in body:
        print(f"| {' | '.join(row)} |")


def measure(period: str) -> list[Case]:
    """Measure every case, unless it is there for this code. The final orders are read once: delete their files to read them again."""
    key = "read" if period == "final" else digest(*(path for path in sorted(HERE.glob("?*.blood")) if not path.stem.endswith("_tests")))
    for dataset in DATASETS:
        for forecaster in FORECASTERS:
            once(DIST / dataset / f"{forecaster}-{period}.done", key, run, period, dataset, DIST / dataset, forecaster)
    return [Case(dataset, forecaster, period) for dataset in DATASETS for forecaster in FORECASTERS]


def pairs() -> list[tuple[str, str, str]]:
    """The four comparisons: the question, the change, and what it changes."""
    return [(question, *pair) for question, (_, found) in QUESTIONS.items() for pair in found]


@dataclass
class Verdict:
    case: Case
    question: str
    version: str
    base: str
    measure: str
    change: Change
    p: float    # corrected with Holm for all the verdicts

    @property
    def sure(self) -> bool:
        """It survives the luck of the products and of the comparisons, and nearly all the blocks agree."""
        return self.p < SURE and round((1 - self.change.blocks) * len(self.case.costs["none"])) <= MOST_AGAINST


def judge(cases: list[Case]) -> list[Verdict]:
    keys = [(case, *pair, measure) for case in cases for pair in pairs() for measure in MEASURES]
    changes = [case.change(version, base, measure) for case, _, version, base, measure in keys]
    return [Verdict(*key, change, p) for key, change, p in zip(keys, changes, holm([c.p for c in changes]), strict=True)]


def reconcile_again(case: Case, past: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Plain MinT with shrinkage on errors `[N]`, with the matrix of the groups in full. The sales add up, so the errors move as
    the forecasts do."""
    kept, _ = shrinkage(past)
    square = (past**2).mean(axis=1)
    own = np.maximum(square, max(float(np.median(square[square > 0])) * 1e-8, 1e-12)) - (1 - kept) * square
    common = math.sqrt((1 - kept) / past.shape[1]) * past
    above, below = case.members
    group = above - case.count
    size = len(case.level) - case.count
    matrix = np.zeros((size, size))
    order = np.argsort(below, kind="stable")
    for groups, own_part in zip(np.split(group[order], np.searchsorted(below[order], np.arange(1, case.count))), own[: case.count], strict=True):
        matrix[np.ix_(groups, groups)] += own_part
    matrix[np.diag_indices(size)] += own[case.count :]
    shared = case.gaps(common)
    matrix += shared @ shared.T
    moves = np.linalg.solve(matrix, case.gaps(errors))
    out = errors - common @ (shared.T @ moves)
    out[case.count :] -= own[case.count :] * moves
    np.add.at(out, below, own[below] * moves[group])
    return out


def compare_again(case: Case) -> float:
    """The largest gap to `reconcile_again` at the first order of the last block, over the largest move of the forecasts.

    It checks the shrinkage of the README, and the mean, against the program.
    """
    worst = 0.0
    at = -ORDERS
    for name, versions in (("step", ("today", "today_mean")), ("covered", ("covered_zero", "covered_mean"))):
        past = case.past(name)[-1]
        errors = case.errors["none"][:, at].astype(float)
        for version, e in zip(versions, (past, past - past.mean(axis=1, keepdims=True)), strict=True):
            want = reconcile_again(case, e, errors)
            worst = max(worst, float(np.abs(want - case.errors[version][:, at]).max() / np.abs(want - errors).max()))
    return worst


def named(case: Case) -> str:
    return f"{case.dataset.upper()}, {FORECASTERS[case.forecaster]}"


def signed(change: Change) -> str:
    return f"{change.percent:+.1f}% ({change.range[0]:+.1f} to {change.range[1]:+.1f})"


def version_table(cases: list[Case], period: str) -> None:
    """The versions of the README against no reconciliation."""
    body = []
    for case in cases:
        first = f"{case.measured('none', 'RMSE, series')[0][0]:.2f} / {case.measured('none', 'cost')[0][0]:,.0f} / {100 * case.held('none'):.0f}"
        body.append([named(case), first, *(
            f"{case.percent(v, 'none', 'RMSE, series'):+.1f} / {case.percent(v, 'none', 'cost'):+.1f} / {100 * case.held(v):.0f}"
            for v in README_VERSIONS[1:])])
    table(f"RMSE of the series / cost / bounds that hold, in %, {period}", ["Forecasts", *(VERSIONS[v] for v in README_VERSIONS)], body)


def all_version_tables(cases: list[Case], period: str) -> None:
    """Every version against no reconciliation, with the change at the median order and the groups."""
    shown = [v for v in VERSIONS if v != "today_mean"]
    body, groups = [], []
    for case in cases:
        each = {v: np.sqrt(case.losses(v, 2)[0]) for v in shown}
        first = f"{case.measured('none', 'RMSE, series')[0][0]:.2f} / {case.measured('none', 'cost')[0][0]:,.0f} / {100 * case.held('none'):.0f}"
        body.append([named(case), first, *(
            f"{case.percent(v, 'none', 'RMSE, series'):+.1f} ({100 * (float(np.median(each[v] / each['none'])) - 1):+.1f})"
            f" / {case.percent(v, 'none', 'cost'):+.1f} / {100 * case.held(v):.0f}"
            for v in shown[1:])])
        groups.append([named(case), *(f"{case.percent(v, 'none', 'RMSE, groups'):+.1f}" for v in shown[1:])])
    heads = [VERSIONS[v] for v in shown]
    table(f"RMSE of the series (at the median order) / cost / bounds that hold, in %, {period}", ["Forecasts", *heads], body)
    table(f"RMSE of the groups, mean of the levels, in %, {period}", ["Forecasts", *heads[1:]], groups)


def with_blocks(v: Verdict) -> str:
    """A change on the early blocks, and how many have its sign. Bold when it survives the rule of the README."""
    total = len(v.case.costs["none"])
    text = f"{signed(v.change)}, {round(v.change.blocks * total)}/{total}"
    return f"**{text}**" if v.sure else text


def today_table(period: str, verdicts: list[Verdict], cell: Callable[[Verdict], str]) -> None:
    """The comparisons with one step around 0, as today, on the RMSE of the series and the cost."""
    cells: dict[str, list[str]] = {}
    for v in verdicts:
        if v.measure in ("RMSE, series", "cost") and (v.version, v.base) in AGAINST_TODAY:
            cells.setdefault(named(v.case), []).append(cell(v))
    heads = [f"({q}) {SHORT[version, base]}, {m}" for q, version, base in pairs() if (version, base) in AGAINST_TODAY for m in ("RMSE, series", "cost")]
    table(f"Against one step around 0, {period}", ["Forecasts", *heads], [[name, *row] for name, row in cells.items()])


def question_tables(verdicts: list[Verdict]) -> None:
    """The four comparisons on the early blocks."""
    found = {(id(v.case), v.version, v.base, v.measure): v for v in verdicts}
    cases = list({id(v.case): v.case for v in verdicts}.values())
    shown = ("RMSE, series", "RMSE, groups", "cost")
    for question, (what, both) in QUESTIONS.items():
        body = []
        for case in cases:
            body.append([named(case), *(with_blocks(found[id(case), version, base, measure]) for version, base in both for measure in shown)])
        table(f"({question}) {what}, early blocks", ["Forecasts", *(f"{SHORT[pair]}, {m}" for pair in both for m in shown)], body)


def summary(verdicts: list[Verdict]) -> None:
    lucky, sure = sum(v.p < SURE for v in verdicts), sum(v.sure for v in verdicts)
    print(f"\n{len(verdicts)} comparisons. {lucky} survive the luck of the products and of the comparisons. "
          f"{sure} of these also hold in at least 5 of the 6 blocks:")
    for question, _ in QUESTIONS.items():
        for gain, word in ((True, "gains"), (False, "losses")):
            kept = [v for v in verdicts if v.sure and v.question == question and (v.change.percent < 0) == gain]
            where = ", ".join(f"{named(case)} {n}" for case in dict.fromkeys(v.case for v in kept) if (n := sum(v.case is case for v in kept)))
            print(f"- ({question}) {len(kept)} {word}: {where or 'none'}")


def final_table(verdicts: list[Verdict], final: list[Case]) -> None:
    """The last 8 orders. A bold change survived the early blocks, and has the same sign with a range that leaves out 0.

    The table has the comparisons with one step around 0. The list below it has all four.
    """
    late = {(c.dataset, c.forecaster): c for c in final}
    confirmed: dict[tuple[str, str, str], list[str]] = {pair: [] for pair in pairs()}
    cells: dict[int, str] = {}
    for v in verdicts:
        change = late[v.case.dataset, v.case.forecaster].change(v.version, v.base, v.measure)
        same = change.percent * v.change.percent > 0 and change.range[0] * change.range[1] > 0
        if v.sure and same:
            confirmed[v.question, v.version, v.base].append(f"{named(v.case)}, {v.measure} {v.change.percent:+.1f}% then {change.percent:+.1f}%")
        cells[id(v)] = f"**{signed(change)}**" if v.sure and same else signed(change)
    today_table("last 8 orders", verdicts, lambda v: cells[id(v)])
    print(f"\n{sum(map(len, confirmed.values()))} of the {sum(v.sure for v in verdicts)} survivors are confirmed, early then last 8 orders:")
    for (question, version, base), found in confirmed.items():
        print(f"- ({question}) {SHORT[version, base]}: {'; '.join(found) or 'none'}")


def survivor_table(verdicts: list[Verdict]) -> None:
    body = []
    for v in sorted((v for v in verdicts if v.sure), key=lambda v: (v.question, v.version, v.measure)):
        origins = "" if math.isnan(v.change.origins) else f"{v.change.origins:.0%}"
        body.append([f"({v.question}) {SHORT[v.version, v.base]}", named(v.case), v.measure, signed(v.change), f"{v.change.blocks:.0%}", origins,
                     "under 1e-15" if v.p < 1e-15 else f"{v.p:.0e}"])
    table("The comparisons that survive the early blocks", ["Change", "Forecasts", "Measure", "Change of the measure", "Blocks", "Orders", "p, corrected"], body)


def reason_table(cases: list[Case], left_out: tuple[str, ...] = ()) -> None:
    """What the past errors look like, without the columns `left_out`."""
    body = []
    for case in cases:
        both = [reason(case, name) for name in ("step", "covered")]
        found = [
            [str(r.periods), f"{r.left:.0f}", f"{100 * r.bias[0]:.1f}", f"{100 * r.bias[1]:.1f}", f"{100 * r.luck:.1f}",
             f"{r.kept[0]:.2f}", f"{r.kept[1]:.2f}", f"{r.condition[0]:,.0f}", f"{r.condition[1]:,.0f}"]
            for r in both
        ]
        year = " / ".join(f"{case.flattery(v):.2f}" for v in ("none", "step_zero", "covered_zero"))
        body.append([named(case), f"{case.incoherence():.2f}", *map(" / ".join, zip(*found, strict=True)), year])
    head = ["Forecasts", "gap", "periods", "left", "mean, series", "mean, groups", "by luck", "shrinkage, 0", "shrinkage, mean",
            "condition, 0", "condition, mean", "year / orders"]
    kept = [i for i, name in enumerate(head) if name not in left_out]
    table("Why, one step / covered week", [head[i] for i in kept], [[row[i] for i in kept] for row in body])


def level_tables(cases: list[Case]) -> None:
    for case in cases:
        for power, measure in ((2, "RMSE"), (1, "MAE")):
            count = np.bincount(case.level) * case.width
            body = []
            for k, name in enumerate(LEVELS[case.dataset]):
                base = (case.losses("none", power)[k].sum() / count[k]) ** (1 / power)
                row = [name, f"{base:.2f}"]
                row += [f"{100 * ((case.losses(v, power)[k].sum() / count[k]) ** (1 / power) / base - 1):+.1f}%" for v in list(VERSIONS)[1:]]
                for _, version, old in pairs():
                    drawn = 100 * ((case.drawn(version, power)[k] / case.drawn(old, power)[k]) ** (1 / power) - 1)
                    low, high = np.percentile(drawn, SPREAD)
                    row.append(f"{low:+.1f} to {high:+.1f}")
                body.append(row)
            table(f"{measure} by level, {named(case)}", ["Level", *VERSIONS.values(), *(f"range, {v} against {b}" for _, v, b in pairs())], body)


def check(cases: list[Case]) -> bool:
    """The two proofs of the program, and MinT written again in this script."""
    for dataset in DATASETS:
        print(run("check", dataset, DIST / dataset), end="")
    gaps = [compare_again(case) for case in cases]
    for case, gap in zip(cases, gaps, strict=True):
        print(f"{named(case)}: MinT written again in numpy is {gap:.0e} of the largest move away")
    return max(gaps) < 1e-4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", default="early", choices=("early", "check", "final", "tables", "details"))
    parser.add_argument("--vn2", type=Path, default=Path("~/data/vn2"), help="folder with the VN2 files")
    parser.add_argument("--m5", type=Path, default=Path("~/data/m5"), help="folder with the M5 files")
    args = parser.parse_args()
    build()
    forecast({"vn2": args.vn2.expanduser().resolve(), "m5": args.m5.expanduser().resolve()})
    cases = measure("early")
    if args.step == "check":
        return 0 if check(cases) else 1
    # The final orders are only measured on demand. After that, the tables show them too.
    ran = all((DIST / d / f"{f}-final.done").exists() for d in DATASETS for f in FORECASTERS)
    final = measure("final") if args.step == "final" or ran else None
    verdicts = judge(cases)
    if args.step == "details":
        all_version_tables(cases, "early blocks")
        if final:
            all_version_tables(final, "last 8 orders")
        question_tables(verdicts)
        reason_table(cases)
        survivor_table(verdicts)
        level_tables(cases)
    else:
        version_table(cases, "early blocks")
        today_table("early blocks", verdicts, with_blocks)
        summary(verdicts)
        if final:
            final_table(verdicts, final)
        reason_table(cases, left_out=("gap", "periods", "shrinkage, mean", "condition, mean"))
    if (peak := resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)) > MOST_GB:
        sys.exit(f"this script took {peak:.1f} GB, above {MOST_GB}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
