#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.13.*"
# # Tasks 1 and 3 do not use mlforecast and lightgbm. The four are pinned together, because they must resolve together.
# dependencies = [
#     "statsforecast==2.1.1",
#     "mlforecast==1.1.0",
#     "hierarchicalforecast[polars]==1.5.3",
#     "lightgbm==4.7.0",
# ]
# [tool.uv]
# exclude-newer = "2026-12-27T00:00:00Z"
# ///
"""Time calibre against the Nixtla stack, on the same data and the same question.

    ./run.py main                     the main table: every task on all threads, in less than 20 minutes
    ./run.py                          every case of every task, a few hours, then the tables
    ./run.py --tasks trees plan       some tasks
    ./run.py --data vn2               one data set
    ./run.py --table                  the tables of the runs that are already there, also after `main`

It needs macOS, `blood` 0.0.22, `uv`, and the files of M5 and VN2. The data, the answers and the runs, one JSON line for each,
go to `--work`. The tables take the last launch of each case.

Each case first runs every stack once and compares the answers. The script stops when they are not the same question. Then the
stacks run in turns, each run in a process of its own.

macOS moves background work to its slow cores, up to 10 times slower, and a tool that saves the battery can do that to any process.
The script waits while it is background work itself, and does a run again that became so.
"""

import argparse
import contextlib
import ctypes
import functools
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.append(str(ROOT / "python"))
from m5_accuracy import CUTOFFS, DAYS, HORIZON, KEYS, M5

PROGRAM = HERE / "dist/versus"
PLANNER = HERE / "dist/plan"
BLOOD = Path.home() / ".blood/bin/blood"
OURS = "calibre"

LIMIT_GB = 20.0
"""A run that takes more memory is stopped."""
SLOW = 20.0
"""A call above that many seconds runs once or twice, and not `RUNS` times."""
RUNS = 5
SLOW_SHARE = 0.02
"""A run that spends more of its time as background work of macOS is done again, at most `TRIES` times in all."""
TRIES = 4
ONE_THREAD = dict.fromkeys(
    ("BLOOD_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"), "1")


@dataclass(frozen=True)
class Source:
    """A data set: its labels from the widest to the series, the levels of its tree by position, and the days between two errors."""

    title: str
    labels: tuple[str, ...]
    levels: tuple[tuple[int, ...], ...]
    season: int
    window: int
    horizon: int
    stride: int


SOURCES = {
    # Some items sell nothing for years. With an error every 5 days over the whole history, each node has some variance.
    "m5": Source("M5", ("total", "state_id", "store_id", "cat_id", "dept_id", "item_id"),
                 ((0,), (1,), (2,), (3,), (4,), (1, 3), (1, 4), (2, 3), (2, 4), (5,), (1, 5)), 7, 28, 28, 5),
    "vn2": Source("VN2", ("total", "DepartmentGroup", "Department", "Division", "ProductGroup", "Store", "Product"),
                  ((0,), (1,), (2,), (3,), (4,), (5,)), 52, 13, 3, 1),
}


@dataclass(frozen=True)
class Case:
    """One question, and the stacks that answer it."""

    task: str
    data: str
    title: str
    stacks: tuple[str, ...]
    settings: dict
    origins: int
    calls: int
    items: int = 0
    """Items of M5 to take, with all their stores. 0 is all of them."""
    timed: bool = True
    """False for a case that only compares the answers."""
    program: str = ""
    """What runs it, when that is not named after the task."""
    threads: tuple[int, ...] = (1, 0)
    """0 is all of them."""
    runs: int = 0
    """Runs on all threads. With 0, the time of a call decides."""

    @property
    def part(self) -> str:
        return f"{self.data}-{self.items or 'all'}"

    @property
    def name(self) -> str:
        return f"{self.task} {self.part} {self.title} {self.origins}"


@dataclass(frozen=True)
class Task:
    """What the runner needs to know of a task. `versus` and a Python file, both named after it, run it."""

    cases: tuple[Case, ...]
    prepare: Callable[[Case, Path, dict[str, Path]], dict]
    """Make the files of a case in the folder of its sales, and give the settings that name them. It also gets the folders of the data."""
    compare: Callable[[Case, dict, dict[str, Path]], dict]
    """What the answers of the stacks say. It stops the script when they are wrong."""
    tell: Callable[[dict, list[dict]], str]
    """The accuracy of a stack in words, from what `compare` found and from its runs on all threads."""
    score: Callable[[Case, dict, dict[str, Path]], dict] | None = None
    """The error of the answer of one timed run, where a seed changes it."""
    checked: dict = field(default_factory=dict)
    """Settings of the runs that `compare` reads, where they are not those of the timed ones."""


# The data


def pick_items(names: list[str], count: int) -> list[str]:
    """Items at even places in the file."""
    return [names[i] for i in np.linspace(0, len(names) - 1, count).astype(int)]


def write_sales(data: str, items: int, sources: dict[str, Path], folder: Path) -> None:
    """The sales in one layout for both stacks: the labels of each series, then its units in each period."""
    if data == "m5":
        table = pl.read_csv(sources["m5"] / "sales_train_evaluation.csv").drop("id", strict=False)
        if items:
            table = table.filter(pl.col("item_id").is_in(pick_items(table["item_id"].unique(maintain_order=True).to_list(), items)))
    else:
        keys = ["Store", "Product"]
        table = pl.read_csv(sources["vn2"] / "week_8_sales.csv").join(pl.read_csv(sources["vn2"] / "week_0_master.csv"), on=keys, maintain_order="left")
        # A store and a department can have the same number, and hierarchicalforecast names a node by its values alone.
        table = table.with_columns(pl.format("{} {}", pl.lit(c), pl.col(c)).alias(c) for c in SOURCES["vn2"].labels[1:])
    labels = SOURCES[data].labels
    table = table.with_columns(total=pl.lit("total"))
    periods = [c for c in table.columns if c.startswith(("d_", "20"))]
    counts = table.select(pl.col(periods).cast(pl.Int64))
    if not counts.cast(pl.Float64).equals(table.select(pl.col(periods).cast(pl.Float64)), null_equal=False):
        sys.exit(f"{data} has sales that are not counts")
    folder.mkdir(parents=True, exist_ok=True)
    counts.columns = [str(t) for t in range(len(periods))]
    pl.concat([table.select(labels), counts], how="horizontal").write_csv(folder / "sales.csv")


def read_units(path: Path, labels: tuple[str, ...]) -> np.ndarray:
    return pl.read_csv(path).drop(labels).to_numpy().astype(float)


# The runs


class Footprint:
    """Memory of a process and of its children, in GB, as macOS counts it for its own limits."""

    def __init__(self) -> None:
        self.library = ctypes.CDLL("/usr/lib/libproc.dylib")

    def tree(self, pid: int) -> list[int]:
        found = (ctypes.c_int * 512)()
        count = self.library.proc_listchildpids(pid, found, ctypes.sizeof(found))
        return [pid, *(p for child in found[: max(count, 0)] for p in self.tree(child))]

    def of(self, pid: int) -> tuple[float, float]:
        """What a process takes now, and the most that it took."""
        usage = (ctypes.c_uint64 * 64)()
        if self.library.proc_pid_rusage(pid, 4, usage):
            return 0.0, 0.0
        # ri_phys_footprint and ri_lifetime_max_phys_footprint of rusage_info_v4
        return usage[9] / 1e9, usage[30] / 1e9

    def is_background(self, pid: int) -> bool:
        """True when macOS took it for background work: it then gets the slow cores, and runs up to 10 times slower."""
        task = (ctypes.c_int32 * 24)()
        # The priority is the last field of proc_taskinfo.
        return self.library.proc_pidinfo(pid, 4, ctypes.c_uint64(0), task, ctypes.sizeof(task)) > 0 and task[23] <= 4


class Meter(threading.Thread):
    """Peak memory of a process and its children together. It stops them when they pass the limit. It also counts the looks where the
    process was background work for macOS."""

    def __init__(self, pid: int, limit: float = LIMIT_GB) -> None:
        super().__init__(daemon=True)
        self.pid, self.limit, self.peak = pid, limit, 0.0
        self.footprint, self.over = Footprint(), threading.Event()
        self.looks, self.slow = 0, 0

    def run(self) -> None:
        while not self.over.wait(0.05):
            self.look()

    def look(self) -> None:
        pids = self.footprint.tree(self.pid)
        self.looks += 1
        self.slow += self.footprint.is_background(self.pid)
        sizes = [self.footprint.of(pid) for pid in pids]
        # The sum of a moment misses what comes and goes between two looks. The most of one process does not.
        self.peak = max(self.peak, sum(now for now, _ in sizes), max(most for _, most in sizes))
        if self.peak > self.limit:
            self.over.set()
            for pid in reversed(pids):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)

    def finish(self) -> float:
        """The peak so far, at the end of the timed part."""
        if not self.over.is_set():
            self.over.set()
            self.join()
            self.look()
        return self.peak


HOLDER = """
import subprocess, sys
code, size, *others = sys.argv[1:]
held = b"x" * int(size)
if others:
    subprocess.Popen([sys.executable, "-c", code, code, *others])
print("ready", flush=True)
sys.stdin.read()
"""
"""A process that holds some bytes, and starts a child that holds the next ones."""


def prove_meter() -> None:
    """Measure a process with 300 MB and its child with 500 MB. Both also hold a Python, about 10 MB each."""
    command = [sys.executable, "-c", HOLDER, HOLDER, str(300 * 10**6), str(500 * 10**6)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as holder:
        meter = Meter(holder.pid)
        meter.start()
        for _ in range(2):
            holder.stdout.readline()
        peak = meter.finish()
        holder.stdin.close()
    print(f"the meter sees {peak:.2f} GB for two processes that hold 0.80 GB")
    if not 0.80 <= peak <= 0.88:
        sys.exit("the meter is wrong")


def wait_for_fast_cores() -> None:
    """A background process of macOS gets the slow cores, for example when something saves the battery. Wait until this one is none."""
    footprint, told = Footprint(), False
    while footprint.is_background(os.getpid()):
        if not told:
            print("this is background work for macOS now, on the slow cores: waiting for the fast ones", flush=True)
            told = True
        time.sleep(10)


def run(case: Case, stack: str, threads: int, settings: dict, work: Path) -> dict:
    """`run_once` on the fast cores, and again when it lost them."""
    for _ in range(TRIES):
        wait_for_fast_cores()
        line = run_once(case, stack, threads, settings, work)
        if line["background"] <= SLOW_SHARE:
            break
        print(f"on the slow cores for {line['background']:.0%} of the time: {json.dumps(line)}", flush=True)
    return line


def run_once(case: Case, stack: str, threads: int, settings: dict, work: Path) -> dict:
    """One process, from its start to its last timed step. It writes its answers after the clock and the meter have stopped."""
    if settings["out"]:
        Path(settings["out"]).mkdir(parents=True, exist_ok=True)
    settings = settings | dict(stack=stack, jobs=threads or os.cpu_count())
    name = case.program or case.task
    whole = name == "plan"
    program = [PROGRAM, name] if stack == OURS else [sys.executable, HERE / f"{name}.py"]
    # The planners are programs of a user, and not of this benchmark: they take plain arguments, and the whole process counts.
    command = [PLANNER if stack == OURS else sys.executable, *program[1 + (stack == OURS):], *plan_arguments(settings)] if whole else [*program, json.dumps(settings)]
    env = os.environ | {"PYTHONWARNINGS": "ignore"} | (ONE_THREAD if threads == 1 else {})
    line = dict(task=case.task, data=case.data, part=case.part, case=case.name, stack=stack, threads=threads, fits=True, load_average=round(os.getloadavg()[0], 1))
    steps: dict[str, list[float]] = {}
    errors = work / "stderr.txt"
    began = time.perf_counter()
    with errors.open("w") as log, subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as child:
        meter = Meter(child.pid)
        meter.start()
        for text in child.stdout:
            step, *seconds = text.split()
            if step == "ready":
                line["start_s"] = round(time.perf_counter() - began, 3)
            elif step == "done":
                line["peak_gb"] = round(meter.finish(), 3)
                # The last look can stop a process that is above the limit.
                with contextlib.suppress(BrokenPipeError):
                    child.stdin.write("\n")
                    child.stdin.flush()
            else:
                steps.setdefault(step, []).append(float(seconds[0]))
    spent = time.perf_counter() - began
    line["background"] = round(meter.slow / max(meter.looks, 1), 3)
    if meter.finish() > LIMIT_GB:
        return line | dict(fits=False, peak_gb=round(meter.peak, 3))
    if child.returncode:
        sys.exit(f"{stack} failed on {case.name}:\n{errors.read_text()[-3000:]}")
    if whole:
        return line | dict(peak_gb=round(meter.peak, 3), first_s=spent, later_s=[], steps={})
    first, *later = steps.pop("call", [None])
    return line | dict(load_s=steps.pop("load")[0], first_s=first, later_s=later, steps=steps)


@dataclass(frozen=True)
class Log:
    path: Path
    launch: int

    def add(self, line: dict) -> None:
        with self.path.open("a") as out:
            out.write(json.dumps(line | dict(launch=self.launch)) + "\n")
        print(json.dumps(line), flush=True)


def runs_wanted(case: Case, threads: int, own: list[float], other: list[float]) -> int:
    """How many runs a stack needs, from its first calls and those of calibre."""
    if case.runs and threads == 0:
        return case.runs
    if statistics.median(own) < SLOW:
        return RUNS
    return 1 if other and statistics.median(own) >= 10 * statistics.median(other) else 2


def measure(case: Case, task: Task, work: Path, sources: dict[str, Path], log: Log) -> None:
    folder = work / case.part
    if not (folder / "sales.csv").exists():
        write_sales(case.data, case.items, sources, folder)
    source = SOURCES[case.data]
    shared = dict(sales=str(folder / "sales.csv"), labels=source.labels, season=source.season, window=source.window, horizon=source.horizon, origins=case.origins)
    settings = shared | case.settings | task.prepare(case, folder, sources)

    answers = {stack: work / "answers" / stack.replace(" ", "-") for stack in case.stacks}
    checked = {stack: run(case, stack, 0, settings | task.checked | dict(calls=1, out=str(answers[stack])), work) for stack in case.stacks}
    kept = {stack: path for stack, path in answers.items() if checked[stack]["fits"]}
    log.add(dict(kind="check", task=case.task, case=case.name, **task.compare(case, settings | task.checked, kept)))
    # The first run of a planner is like the next ones: its clock stops when it has written its answer.
    whole = case.task == "plan"
    for stack in case.stacks:
        if whole or stack not in kept:
            log.add(checked[stack] | dict(kind="run"))
    if not case.timed:
        return

    for threads in case.threads:
        stacks = [stack for stack in kept if threads == 0 or not stack.endswith(" threads")]
        calls = {stack: [checked[stack]["first_s"]] if whole else [] for stack in stacks}
        for number in range(whole, RUNS):
            for stack in stacks:
                if number and number >= runs_wanted(case, threads, calls[stack], calls[OURS]):
                    continue
                mine = settings | dict(calls=case.calls, seed=number + 1, out=str(answers[stack]) if task.score or whole else "")
                line = run(case, stack, threads, mine, work)
                if task.score and line["fits"]:
                    line |= task.score(case, mine, sources)
                log.add(line | dict(kind="run"))
                calls[stack].append(line.get("first_s", np.inf))


# Task 1, the rolling backtest


def prepare_backtest(case: Case, folder: Path, sources: dict[str, Path]) -> dict:
    return {}


def read_answer(folder: Path, model: int | str, shape: tuple[int, ...]) -> np.ndarray:
    return np.fromfile(folder / f"{model}.f32", "<f4").reshape(shape).astype(float)


def compare_backtest(case: Case, settings: dict, answers: dict[str, Path]) -> dict:
    units = read_units(Path(settings["sales"]), settings["labels"])
    horizon, origins, periods = settings["horizon"], settings["origins"], units.shape[1]
    shape = (len(units), horizon, origins)
    if settings["models"] == "simple":
        for model, name in enumerate(("seasonal naive", "window average")):
            ours, theirs = (read_answer(answers[stack], model, shape) for stack in case.stacks)
            if not np.allclose(ours, theirs, rtol=1e-6, atol=0):
                sys.exit(f"{case.name}: the two stacks have other forecasts for the {name}")
        return dict(series=len(units), same=True)

    # The target and the value one season before, `[H, O]` periods.
    target = (periods - horizon + np.arange(origins) - origins + 1) + np.arange(horizon)[:, None]
    before = target - settings["season"] * (np.arange(horizon)[:, None] // settings["season"] + 1)
    truth, naive = units[:, target], units[:, before]
    level = units.mean(axis=1)[:, None]
    ours, found = read_answer(answers[OURS], 0, shape), {}
    for stack in case.stacks:
        points = read_answer(answers[stack], 0, shape)
        gap = np.abs(points - truth)
        found[stack] = dict(mae=gap.mean(), rmse=float(np.sqrt((gap**2).mean())))
        if stack != OURS:
            near = np.abs(points - ours).max(axis=1) <= 0.02 * level
            # The fallback model is the seasonal naive, and no fit gives exactly its forecasts, unless the history has no change.
            failed = (points == naive).all(axis=1) & (ours != naive).any(axis=1)
            found[stack] |= dict(near=near.mean(), failed=int(failed.sum()), pairs=failed.size)
    return dict(series=len(units), answers=found)


ARIMA = ("calibre", "statsforecast", "statsforecast CSS")
BACKTEST = (
    Case("backtest", "m5", "simple", ("calibre", "statsforecast"), dict(models="simple"), origins=28, calls=2),
    Case("backtest", "vn2", "simple", ("calibre", "statsforecast"), dict(models="simple"), origins=52, calls=5),
    # A fit of statsforecast takes 0.1 s on M5 and 0.4 s on VN2. All of M5 would take an hour on one thread, for each origin.
    Case("backtest", "m5", "ARIMA", ARIMA, dict(models="arima"), origins=2, calls=2, items=102),
    Case("backtest", "vn2", "ARIMA", ARIMA, dict(models="arima"), origins=2, calls=2),
)


# Task 2, the global trees


STATIC = tuple(KEYS)
COVARIATES = ("price", "event", "snap", *STATIC)
"""In the order of `M5.covariates`."""
DATE_FEATURES = ("dayofweek", "month", "day")


@functools.cache
def read_m5(folder: Path, items: int) -> M5:
    """The M5 of `python/m5_accuracy.py`, with some of its items."""
    m5 = M5(folder)
    if items:
        rows = m5.keys.item_id.isin(pick_items(list(m5.keys.item_id.unique()), items)).to_numpy()
        m5.keys, m5.sales, m5.price = m5.keys[rows].reset_index(drop=True), m5.sales[rows], m5.price[rows]
    return m5


def prepare_trees(case: Case, folder: Path, sources: dict[str, Path]) -> dict:
    """The case of `python/m5_accuracy.py` at its last cutoff."""
    base = folder / "trees"
    base.mkdir(exist_ok=True)
    found = read_m5(sources["m5"], case.items).case(CUTOFFS[-1], 1, ahead=False)
    for name, values in dict(values=found["data"], starts=found["starts"], covariates=found["covariates"]).items():
        values.astype("<f4").tofile(base / f"{name}.f32")
    means = [[int(lag), int(window)] for lag, window in zip(found["transform_lags"], found["transform_windows"], strict=True)]
    columns = [*COVARIATES, *(f"lag{k}" for k in found["lags"]), *(f"rolling_mean_lag{k}_window_size{w}" for k, w in means), *DATE_FEATURES]
    one = {ours: found[theirs][0] for ours, theirs in dict(
        trees="trees", rate="rate", leaves="leaves", min_leaf="min_leaf", row_share="rows", column_share="columns", l2="l2", power="power").items()}
    return one | dict(base=str(base), periods=DAYS, horizon=HORIZON, days=[int(day) for day in found["days"]], lags=found["lags"], means=means,
                      covariates=COVARIATES, static=STATIC, dates=DATE_FEATURES, columns=columns, seed=1, table=False)


def compare_trees(case: Case, settings: dict, answers: dict[str, Path]) -> dict:
    """Both stacks train on the same table, up to the last digits of float32."""
    columns = settings["columns"]
    ours, target = (np.memmap(answers[OURS] / f"{name}.f32", "<f4", "r") for name in ("table", "targets"))
    for stack, folder in answers.items():
        table, y = (np.memmap(folder / f"{name}.f32", "<f4", "r") for name in ("table", "targets"))
        if table.shape != ours.shape or not np.array_equal(y, target):
            sys.exit(f"{case.name}: {stack} trains on other rows")
        for name, a, b in zip(columns, table.reshape(len(columns), -1), ours.reshape(len(columns), -1), strict=True):
            if not np.allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True):
                sys.exit(f"{case.name}: the feature {name} of {stack} is another one")
    starts = Path(settings["base"]) / "starts.f32"
    return dict(series=starts.stat().st_size // 4, rows=len(target), columns=len(columns), same=True)


def score_trees(case: Case, settings: dict, sources: dict[str, Path]) -> dict:
    points = np.fromfile(Path(settings["out"]) / "0.f32", "<f4").reshape(-1, HORIZON)
    return dict(seed=settings["seed"], wrmsse=read_m5(sources["m5"], case.items).wrmsse(CUTOFFS[-1], points))


BOOSTERS = ("calibre", "mlforecast", "mlforecast, 6 threads")
TREES = (
    # Each run has its own seed, so every stack gets as many.
    Case("trees", "m5", "600 trees", BOOSTERS, {}, origins=1, calls=1, items=305, runs=RUNS),
    Case("trees", "m5", "600 trees", BOOSTERS, {}, origins=1, calls=1, threads=(0,), runs=3),
)


# Task 3, the reconcilers


def prepare_reconcile(case: Case, folder: Path, sources: dict[str, Path]) -> dict:
    """Forecast every node with calibre, and keep the sales of the dates whose errors the reconcilers read."""
    source, base = SOURCES[case.data], folder / f"base-{case.origins}"
    history = "centred.f32" if case.settings.get("centred") else "errors.f32"
    settings = dict(levels=source.levels, base=str(base), sales=str(base / "sales.csv"), errors=str(base / history))
    if (base / "sales.csv").exists():
        return settings
    base.mkdir(exist_ok=True)
    table = pl.read_csv(folder / "sales.csv")
    last = len(table.columns) - len(source.labels) - source.horizon - case.origins
    # The model of the forecasts needs 3 values.
    dates = list(range(last % source.stride + 3, last + 1, source.stride))
    forecast_nodes(folder, base, source, source.horizon, case.origins, dates)
    errors = np.fromfile(base / "errors.f32", "<f4").reshape(-1, len(dates)).astype(float)
    if not (errors.var(axis=1, ddof=1) > 1e-8).all():
        sys.exit(f"{case.name}: a node has no error variance")
    # MinTrace refuses errors that sum to 0, as a sign of an overfitted model. A mean of 1% of the deviation passes.
    (errors - errors.mean(axis=1, keepdims=True) + 0.01 * errors.std(axis=1, keepdims=True)).astype("<f4").tofile(base / "centred.f32")
    table.select([*source.labels, *map(str, dates)]).write_csv(base / "sales.csv")
    return settings


def forecast_nodes(folder: Path, base: Path, source: Source, horizon: int, origins: int, dates: list[int]) -> None:
    """Forecasts, truths and one-step errors of every node, in files."""
    request = dict(sales=str(folder / "sales.csv"), labels=source.labels, levels=source.levels, horizon=horizon, origins=origins, dates=dates, out=str(base))
    subprocess.run([PROGRAM, "base", json.dumps(request)], input="\n", stdout=subprocess.DEVNULL, text=True, check=True)


def compare_reconcile(case: Case, settings: dict, answers: dict[str, Path]) -> dict:
    source, base = SOURCES[case.data], Path(settings["base"])
    names = (base / "nodes.txt").read_text().split("\n")
    labels = pl.read_csv(settings["sales"], columns=list(source.labels), schema_overrides=dict.fromkeys(source.labels, pl.String))
    shape = (len(names), source.horizon, case.origins)
    start = read_answer(base, "base", shape)
    truth = read_answer(base, "truth", (len(names), source.horizon + case.origins - 1))[:, np.arange(source.horizon)[:, None] + np.arange(case.origins)]
    found, ours = {}, None
    for stack, folder in answers.items():
        points = read_answer(folder, 0, shape)
        worst = largest_gap(points, labels, names, source)
        if worst > 1e-6:
            sys.exit(f"{case.name}: the forecasts of {stack} do not add up, by {worst:.1e} of the sum")
        found[stack] = dict(rmse=rms(points - truth))
        if stack == OURS:
            ours = points
        else:
            found[stack] |= dict(largest=float(np.abs(points - ours).max()), moved=rms(points - ours) / rms(ours - start))
    dates = (base / "errors.f32").stat().st_size // 4 // len(names)
    return dict(series=len(labels), nodes=len(names), dates=dates, base_rmse=rms(start - truth), base_gap=largest_gap(start, labels, names, source), answers=found)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt((x**2).mean()))


def largest_gap(points: np.ndarray, labels: pl.DataFrame, names: list[str], source: Source) -> float:
    """The largest distance between a node and the sum of its series, over the sum of their sizes."""
    place, worst = {name: i for i, name in enumerate(names)}, 0.0
    bottoms = points[: len(labels)]
    for level in source.levels:
        groups = labels.select(pl.concat_str([source.labels[c] for c in level], separator="/")).to_series().to_list()
        rows = np.array([place[name] for name in groups])
        sums, sizes = np.zeros_like(points), np.zeros_like(points)
        np.add.at(sums, rows, bottoms)
        np.add.at(sizes, rows, np.abs(bottoms))
        used = np.unique(rows)
        worst = max(worst, float((np.abs(points[used] - sums[used]) / np.maximum(sizes[used], 1e-9)).max()))
    return worst


def reconcile_cases(data: str, methods: tuple[str, ...], stacks: tuple[str, ...], **more) -> tuple[Case, ...]:
    return tuple(Case("reconcile", data, method, tuple(s for s in stacks if (s, method) != ("MinTraceSparse", "mint_shrink")),
                      dict(method=method), **(dict(origins=1, calls=3) | more)) for method in methods)


RECONCILE = (
    *reconcile_cases("vn2", ("ols", "wls_struct", "wls_var", "mint_shrink"), ("calibre", "MinTraceSparse", "MinTrace")),
    # calibre takes the mean square of the errors and hierarchicalforecast their covariance. With errors of mean 0, only the share of
    # the shrinkage still differs.
    Case("reconcile", "vn2", "mint_shrink, centred errors", ("calibre", "MinTrace"), dict(method="mint_shrink", centred=True), origins=1, calls=1, timed=False),
    *reconcile_cases("m5", ("ols", "wls_struct", "wls_var"), ("calibre", "MinTraceSparse")),
    # The most items that fit in 20 GB, near enough, then half of M5, which does not.
    *reconcile_cases("m5", ("mint_shrink",), ("calibre", "MinTrace"), items=1350),
    *reconcile_cases("m5", ("mint_shrink",), ("calibre", "MinTrace"), items=1525),
    *reconcile_cases("m5", ("mint_shrink",), ("calibre",)),
    *reconcile_cases("m5", ("mint_shrink",), ("calibre",), origins=28),
)


# Task 4, the conformal bounds


LEVEL = 0.9


def prepare_bounds(case: Case, folder: Path, sources: dict[str, Path]) -> dict:
    """The last origins and as many before them as a bound reads. For the nodes, forecast them one step ahead with calibre."""
    source, windows = SOURCES[case.data], case.settings["windows"]
    settings = dict(levels=[], base="", step=source.horizon, level=LEVEL, percent=round(100 * LEVEL))
    if case.program != "node_bounds":
        return settings
    base = folder / f"steps-{windows + case.origins}"
    settings |= dict(levels=source.levels, base=str(base), sales=str(base / "sales.csv"), horizon=1, step=1)
    if not (base / "sales.csv").exists():
        base.mkdir(exist_ok=True)
        # `base` also writes errors, and one date is the fewest that it takes.
        forecast_nodes(folder, base, source, 1, windows + case.origins, [10])
        table = pl.read_csv(folder / "sales.csv")
        last = table.columns[-(windows + case.origins + 1):]
        table.select(*source.labels, *(pl.col(day).alias(str(t)) for t, day in enumerate(last))).write_csv(base / "sales.csv")
    return settings


def compare_bounds(case: Case, settings: dict, answers: dict[str, Path]) -> dict:
    """Their bounds come from the errors that calibre has, with the quantile of NumPy. Then the share of the truths that each stack holds."""
    windows, origins, horizon = settings["windows"], settings["origins"], settings["horizon"]
    point, truth, lower, upper = (read_answer(answers[OURS], name, (-1, horizon, windows + origins)) for name in ("point", "truth", "lower", "upper"))
    errors, last, found = truth - point, slice(windows, None), {}
    for stack, folder in answers.items():
        if stack == OURS:
            low, high = lower[..., last], upper[..., last]
        else:
            middle, low, high = (read_answer(folder, name, (len(point), horizon, origins)) for name in ("point", "lower", "upper"))
            known = np.lib.stride_tricks.sliding_window_view(errors[..., :-1], windows, axis=-1)
            if case.program == "node_bounds":
                below, above = np.quantile(known, [(1 - LEVEL) / 2, (1 + LEVEL) / 2], axis=-1)
            else:
                above = np.quantile(np.abs(known), LEVEL, axis=-1)
                below = -above
            size = rms(high - low)
            gaps = dict(point=rms(middle - point[..., last]), lower=rms(low - middle - below), upper=rms(high - middle - above))
            if max(gaps.values()) > 1e-3 * size:
                sys.exit(f"{case.name}: {stack} has other forecasts or other errors than calibre, by {gaps} for a width of {size:.3g}")
        real = truth[..., last]
        found[stack] = dict(held=float(((low <= real) & (real <= high)).mean()), pinball=float(pinball(real, low, high).mean()), width=float((high - low).mean()))
    return dict({"nodes" if case.program else "series": len(point)}, targets=truth[..., last].size, answers=found)


def pinball(truth: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The mean loss of the two bounds of each target, as quantiles at both ends of the level."""
    tails = (((1 - LEVEL) / 2, truth - low), ((1 + LEVEL) / 2, truth - high))
    return sum(np.maximum(q * gap, (q - 1) * gap) for q, gap in tails) / 2


def bounds_cases(data: str, windows: int, checked: int) -> tuple[Case, ...]:
    """The time of the bounds from the last origin, then what they hold over more origins. The bounds of mlforecast are those of
    statsforecast, as the first case checks, and more origins of M5 bring it close to 20 GB."""
    settings = dict(windows=windows)
    return (Case("bounds", data, "symmetric bounds", ("calibre", "statsforecast", "mlforecast"), settings, origins=1, calls=2),
            Case("bounds", data, "symmetric bounds", ("calibre", "statsforecast"), settings, origins=checked, calls=1, timed=False))


def node_bounds_cases(data: str, windows: int, checked: int) -> tuple[Case, ...]:
    return tuple(Case("bounds", data, "bounds with two tails", ("calibre", "hierarchicalforecast"), dict(windows=windows), origins=origins, calls=2, timed=origins == 1, program="node_bounds")
                 for origins in (1, checked))


BOUNDS = (*bounds_cases("m5", 20, 4), *bounds_cases("vn2", 20, 4), *node_bounds_cases("m5", 100, 28), *node_bounds_cases("vn2", 52, 26))


# Task 5, the whole path


def plan_arguments(settings: dict) -> list[str]:
    return [settings["plan"], str(Path(settings["out"]) / "plan.csv"), str(settings["horizon"]), settings["method"]]


def prepare_plan(case: Case, folder: Path, sources: dict[str, Path]) -> dict:
    """The file of a planner: the labels and the dates, without the last horizon."""
    source, path = SOURCES[case.data], folder / "plan.csv"
    if case.data == "m5":
        dates = pl.read_csv(sources["m5"] / "calendar.csv")["date"].to_list()
    else:
        dates = pl.read_csv(sources["vn2"] / "week_8_sales.csv", n_rows=0).columns[2:]
    table = pl.read_csv(folder / "sales.csv")
    kept = table.columns[len(source.labels):-source.horizon]
    table.select(*source.labels[1:], *(pl.col(t).alias(dates[int(t)]) for t in kept)).write_csv(path)
    return dict(plan=str(path))


def read_plan(path: Path, names: dict[str, int], horizon: int) -> np.ndarray:
    """Lower bound, forecast and upper bound `[3, N, H]` of the nodes of `names`."""
    table = pl.read_csv(path, schema_overrides={"node": pl.String})
    # calibre names a group `label=value`, and hierarchicalforecast `value`.
    table = table.with_columns(place=pl.col("node").str.replace("^[A-Za-z_]+=", "").str.replace("^total/", "").replace_strict(names, default=None, return_dtype=pl.Int64))
    table = table.drop_nulls("place").sort("place", "date")
    if table["place"].to_list() != [n for n in range(len(names)) for _ in range(horizon)]:
        sys.exit(f"{path} does not have every node")
    return table.select("lower", "forecast", "upper").to_numpy().T.reshape(3, len(names), horizon)


def compare_plan(case: Case, settings: dict, answers: dict[str, Path]) -> dict:
    """The forecasts add up, and what the bounds hold. Each level counts the same, and its errors are a share of its sales."""
    source, horizon = SOURCES[case.data], settings["horizon"]
    table = pl.read_csv(settings["sales"], schema_overrides=dict.fromkeys(source.labels, pl.String))
    labels, truth = table.select(source.labels), table.select(table.columns[-horizon:]).to_numpy().astype(float)
    names = {name: s for s, name in enumerate(labels.select(pl.concat_str(source.labels[1:], separator="/")).to_series())}
    sums, level, seen = [[s] for s in names.values()], [0] * len(names), set()
    for number, label in enumerate(source.labels, 1):
        for (name,), group in labels.with_row_index().group_by(label, maintain_order=True):
            rows = tuple(group["index"])
            # calibre leaves out a group of one series, and a group that comes twice.
            if len(rows) > 1 and rows not in seen:
                seen.add(rows)
                names[name] = len(names)
                sums.append(list(rows))
                level.append(number)
    truth, level = np.array([truth[rows].sum(axis=0) for rows in sums]), np.array(level)
    found = {}
    for stack, folder in answers.items():
        low, points, high = read_plan(folder / "plan.csv", names, horizon)
        gap = max(float(np.abs(points[rows].sum(axis=0) - points[n]).max() / np.abs(points[rows]).sum(axis=0).max()) for n, rows in enumerate(sums))
        if gap > 1e-5:
            sys.exit(f"{case.name}: the forecasts of {stack} do not add up, by {gap:.1e} of the sum")
        costs = dict(error=np.abs(points - truth), pinball=pinball(truth, low, high))
        found[stack] = {name: float(np.mean([cost[level == k].sum() / truth[level == k].sum() for k in np.unique(level)])) for name, cost in costs.items()}
        found[stack] |= dict(held=float(((low <= truth) & (truth <= high)).mean()), lines=count_lines(HERE / ("plan.blood" if stack == OURS else "plan.py")))
    return dict(nodes=len(names), answers=found)


def count_lines(path: Path) -> int:
    """Lines of code: neither blank, nor only a comment or a docstring."""
    text = re.sub(r'""".*?"""', "", path.read_text(), flags=re.DOTALL)
    return sum(not line.strip().startswith(("#", "//")) for line in text.splitlines() if line.strip())


PLANNERS = ("calibre", "Nixtla")
PLANS = (
    Case("plan", "vn2", "MinT with shrinkage", PLANNERS, dict(method="mint"), origins=1, calls=1, threads=(0,)),
    Case("plan", "m5", "WLS by structure", PLANNERS, dict(method="wls"), origins=1, calls=1, items=305, threads=(0,)),
    Case("plan", "m5", "WLS by structure", PLANNERS, dict(method="wls"), origins=1, calls=1, threads=(0,)),
)


# The tables


class Runs:
    """The runs and the checks of the last launch of each case."""

    def __init__(self, path: Path) -> None:
        lines = [json.loads(text) for text in path.read_text().splitlines()]
        last = {line["case"]: line["launch"] for line in lines}
        kept = [line for line in lines if line["launch"] == last[line["case"]]]
        self.checks = {line["case"]: line for line in kept if line["kind"] == "check"}
        self.runs = [line for line in kept if line["kind"] == "run"]

    def of(self, case: Case, stack: str, threads: int | None = None) -> list[dict]:
        return [r for r in self.runs if r["case"] == case.name and r["stack"] == stack and threads in (None, r["threads"])]


def short(value: float) -> str:
    """Three digits, without an exponent."""
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}" if value >= 0.01 else f"{value:.1g}" if value < 0.0001 else f"{value:.4f}"


def middle(values: list[float]) -> str:
    return short(statistics.median(values)) if values else "-"


def print_table(titles: list[str], rows: list[list[str]], words: int) -> None:
    """A Markdown table whose first `words` columns hold text."""
    if rows:
        print(f"\n| {' | '.join(titles)} |\n|" + "---|" * words + "---:|" * (len(titles) - words))
        print("\n".join(f"| {' | '.join(row)} |" for row in rows))


def tell_backtest(found: dict, lines: list[dict]) -> str:
    if "mae" not in found:
        return "same forecasts"
    return f"MAE {found['mae']:.3f}" + (f", {found['near']:.0%} near calibre" if "near" in found else "")


def tell_trees(found: dict, lines: list[dict]) -> str:
    errors = [r["wrmsse"] for r in lines]
    return f"WRMSSE {statistics.mean(errors):.3f}, {min(errors):.3f} to {max(errors):.3f}"


def tell_reconcile(found: dict, lines: list[dict]) -> str:
    return f"RMSE {found['rmse']:.3f}" + (f", at most {short(found['largest'])} from calibre" if "largest" in found else "")


def tell_bounds(found: dict, lines: list[dict]) -> str:
    return f"{found['held']:.1%} hold, pinball {found['pinball']:.3f}"


def tell_plan(found: dict, lines: list[dict]) -> str:
    return f"error {found['error']:.1%}, {found['held']:.1%} hold, pinball {found['pinball']:.2%}, {found['lines']} lines"


def size_of(runs: Runs, case: Case) -> str:
    check = runs.checks[case.name]
    many = f"{check['nodes']:,} nodes" if "nodes" in check else f"{check['series']:,} series"
    return f"{SOURCES[case.data].title}, {many}" + (f", {case.origins} origins" if case.origins > 1 else "")


def accuracy_of(runs: Runs, case: Case, stack: str) -> str:
    lines = [r for r in runs.of(case, stack, 0) if r["fits"]]
    if any(not r["fits"] for r in runs.of(case, stack)):
        return "over 20 GB"
    return TASKS[case.task].tell(runs.checks[case.name].get("answers", {}).get(stack, {}), lines)


def show_slow(runs: Runs, cases: list[Case]) -> None:
    names = {case.name for case in cases}
    slow = [r for r in runs.runs if r["case"] in names and r.get("background", 0) > SLOW_SHARE]
    if slow:
        print(f"\n{len(slow)} runs were on the slow cores of the Mac, also when they were done again. Their times are too long.")


def load_of(lines: list[dict]) -> str:
    loads = [r["load_average"] for r in lines]
    return f"{min(loads):.0f} to {max(loads):.0f}" if loads else "-"


def show_task(runs: Runs, cases: list[Case]) -> None:
    """Median seconds of the first call and of the later ones, and what the answers are worth."""
    rows = []
    for case in cases:
        for stack in case.stacks if case.name in runs.checks else ():
            fit = {threads: [r for r in runs.of(case, stack, threads) if r["fits"]] for threads in (1, 0)}
            later = [t for r in fit[0] for t in r["later_s"]]
            rows.append([size_of(runs, case), case.title, stack, middle([r["first_s"] for r in fit[1]]), middle([r["first_s"] for r in fit[0]]), middle(later),
                         middle([r["peak_gb"] for r in fit[0]]), accuracy_of(runs, case, stack), load_of(fit[1] + fit[0]), f"{len(fit[1])} + {len(fit[0])}"])
    print_table(["data", "method", "stack", "1 thread, s", "all threads, s", "later calls, s", "peak GB", "accuracy", "load", "runs"], rows, 3)


def show_steps(runs: Runs, cases: list[Case]) -> None:
    """What the seconds of a call leave out, and what they are made of, on all threads."""
    rows = []
    for case in cases:
        for stack in case.stacks if case.name in runs.checks else ():
            lines = [r for r in runs.of(case, stack, 0) if r["fits"] and "load_s" in r]
            if lines:
                parts = {step: [t for r in lines for t in r["steps"][step]] for step in lines[0]["steps"]}
                rows.append([size_of(runs, case), case.title, stack, *(middle([r[step] for r in lines]) for step in ("start_s", "load_s")), ", ".join(f"{step} {middle(times)}" for step, times in parts.items())])
    print_table(["data", "method", "stack", "start of the process, s", "load of the data, s", "steps, s"], rows, 3)


def show_main(runs: Runs, cases: list[Case]) -> None:
    """A row for each case, with the fastest version of Nixtla."""
    rows = []
    for case in cases:
        times = {stack: statistics.median(r["first_s"] for r in runs.of(case, stack)) for stack in case.stacks}
        best = min((stack for stack in case.stacks if stack != OURS), key=times.get)
        pair, lines = (OURS, best), [r for stack in case.stacks for r in runs.of(case, stack)]
        seconds = [f"**{short(times[stack])}**" if times[stack] == min(times.values()) else short(times[stack]) for stack in pair]
        rows.append([case.task, f"{case.title}, {size_of(runs, case)}", best, *seconds, *(middle([r["peak_gb"] for r in runs.of(case, stack)]) for stack in pair),
                     *(accuracy_of(runs, case, stack) for stack in pair), load_of(lines), str(len(runs.of(case, OURS)))])
    print_table(["task", "question", "their stack", "calibre, s", "Nixtla, s", "calibre, GB", "Nixtla, GB", "calibre", "Nixtla", "load", "runs"], rows, 3)


TASKS = {
    "backtest": Task(BACKTEST, prepare_backtest, compare_backtest, tell_backtest),
    "trees": Task(TREES, prepare_trees, compare_trees, tell_trees, score_trees, dict(table=True)),
    "reconcile": Task(RECONCILE, prepare_reconcile, compare_reconcile, tell_reconcile),
    "bounds": Task(BOUNDS, prepare_bounds, compare_bounds, tell_bounds),
    "plan": Task(PLANS, prepare_plan, compare_plan, tell_plan),
}


def on_all_threads(case: Case, runs: int, **more) -> Case:
    return replace(case, threads=(0,), runs=runs, calls=1, **more)


MAIN = (
    on_all_threads(BACKTEST[0], 3),
    on_all_threads(BACKTEST[2], 2, stacks=("calibre", "statsforecast")),
    on_all_threads(TREES[0], 3),
    on_all_threads(reconcile_cases("m5", ("wls_struct",), ("calibre", "MinTraceSparse"))[0], 3),
    on_all_threads(reconcile_cases("m5", ("mint_shrink",), ("calibre", "MinTrace"), items=600)[0], 3),
    on_all_threads(BOUNDS[0], 3, stacks=("calibre", "statsforecast")),
    on_all_threads(node_bounds_cases("m5", 100, 1)[0], 3),
    on_all_threads(PLANS[0], 3),
    on_all_threads(PLANS[2], 1),
)
"""The main table. The sizes keep it under 20 minutes."""


def seconds_so_far() -> float:
    """Since `uv` started, with the setup of the environment, or since this script did."""
    pid = os.getppid()
    parent = subprocess.run(["ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout.strip()
    if Path(parent).name != "uv":
        pid = os.getpid()
    elapsed = subprocess.run(["ps", "-o", "etime=", "-p", str(pid)], capture_output=True, text=True, check=True).stdout.strip()
    parts = [int(part) for part in elapsed.replace("-", ":").split(":")]
    return sum(part * size for part, size in zip(reversed(parts), (1, 60, 3600, 86400)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=("all", "main"), default="all")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--data", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--table", action="store_true", help="run nothing, and print the tables")
    parser.add_argument("--work", type=Path, default=Path("/tmp/calibre-nixtla"))
    parser.add_argument("--m5", type=Path, default=Path("~/data/m5"))
    parser.add_argument("--vn2", type=Path, default=Path("~/data/vn2"))
    args = parser.parse_args()
    if sys.platform != "darwin":
        sys.exit("the memory meter reads the footprint of macOS")
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.work / ("main.jsonl" if args.what == "main" else "runs.jsonl")
    every = MAIN if args.what == "main" else [case for task in TASKS.values() for case in task.cases]
    cases = [case for case in every if case.task in args.tasks and case.data in args.data]

    if not args.table:
        PROGRAM.parent.mkdir(exist_ok=True)
        for name, program in {"versus.main": PROGRAM, "versus.plan.main": PLANNER}.items():
            subprocess.run([BLOOD, "build", name, "-o", program], cwd=ROOT, check=True)
        prove_meter()
        log = Log(path, time.time_ns())
        for case in cases:
            measure(case, TASKS[case.task], args.work, {"m5": args.m5.expanduser(), "vn2": args.vn2.expanduser()}, log)
    if not path.exists():
        sys.exit(f"{path} has no runs")
    runs = Runs(path)
    show_slow(runs, cases)
    if args.what == "main":
        show_main(runs, cases)
        if not args.table:
            print(f"\n{seconds_so_far() / 60:.1f} minutes in all, with the environment and the build. The load is now {os.getloadavg()[0]:.0f}.")
        return
    for number, (name, task) in enumerate(TASKS.items(), 1):
        if name in args.tasks:
            print(f"\n## Task {number}, {name}")
            show_task(runs, [case for case in task.cases if case in cases])
            show_steps(runs, [case for case in task.cases if case in cases])


if __name__ == "__main__":
    main()
