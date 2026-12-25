"""Compare the Blood core with calibre on random small cases: `python fuzz.py PROGRAM [CASES] [SEED]`.

PROGRAM writes the number of words of each case, 1 when it refuses the case, then the array of each stage before that.
"""

import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from calibre import (ACI, Absolute, BottomUp, ExpWeights, Hierarchy, Panel, RollingSplit, SeasonalNaive, Signed, Span,
                     Step, WindowAverage, replay, rolling_forecasts)

warnings.filterwarnings("ignore")

CROSSINGS = ([[0], [1], [0, 1]], [[1, 0], [0]], [[0, 1]], [])
"""Levels of a hierarchy, as positions of the attributes `a` and `b`."""
MOST_AGGREGATES = 16
"""Aggregates of two attributes with 3 values: 3 + 3 + 9, and the total."""


def draw(rng: np.random.Generator) -> dict:
    n, periods = int(rng.integers(1, 9)), int(rng.integers(12, 50))
    starts = rng.integers(0, periods - 3, n) * (rng.random(n) < 0.5)
    lengths = np.where(rng.random(n) < 0.6, periods - starts, rng.integers(1, periods - starts + 1))
    whole = rng.random() < 0.5
    data = rng.poisson(3, lengths.sum()) if whole else rng.gamma(0.5, 10.0, lengths.sum())
    free = np.arange(periods)
    gaps = rng.random() < 0.5
    origins = np.sort(rng.choice(free, int(rng.integers(1, periods)), replace=False)) if gaps else free[int(rng.integers(0, periods)):]
    horizon = int(rng.integers(1, 7))
    first = int(rng.integers(1, horizon + 1))
    seasons = rng.choice(np.arange(1, 9), int(rng.integers(1, 3)), replace=False)
    cells = (1 + len(seasons)) * n * horizon * len(origins)
    case = dict(
        periods=periods, starts=starts, lengths=lengths, data=data.astype(np.float32), a=rng.integers(0, 3, n), b=rng.integers(0, 3, n),
        origins=origins, horizon=horizon, seasons=seasons, window=int(rng.integers(1, 9)),
        memory=int(rng.integers(1, 20)), first=first, last=int(rng.integers(first, horizon + 1)),
        level=rng.choice([500, 600, 750, 800, 900, 950, 990], n + MOST_AGGREGATES), gamma=int(rng.choice([10, 50, 300])),
        eta=np.float32(rng.choice([0.0, 1.0, 20.0, 1000.0])), max_weight=int(rng.choice([300, 400, 500, 600, 800, 1000])),
        strata=rng.integers(0, 2, n),
        crossings=CROSSINGS[int(rng.choice(4, p=[0.7, 0.1, 0.1, 0.1]))], total=int(rng.random() < 0.8), clash=0,
        holes=rng.integers(0, cells, cells // 20) if rng.random() < 0.3 else np.zeros(0, int))
    return spoil(rng, case) if rng.random() < 0.08 else case


def spoil(rng: np.random.Generator, c: dict) -> dict:
    """Break one rule of the inputs. Both programs must refuse the case, at the same stage."""
    origins, lengths, data = c["origins"], c["lengths"], c["data"]
    pair = np.zeros(2, int)
    # Each value is finite, and the total of the two series is not.
    overflow = dict(starts=pair, lengths=pair + c["periods"], data=np.full(2 * c["periods"], 3e38, np.float32), a=pair, b=pair,
                    strata=pair, total=1, holes=pair[:0])
    broken = (
        dict(origins=np.r_[origins, origins[-1]]), dict(origins=np.r_[origins[:-1], c["periods"]]),
        dict(lengths=np.r_[0, lengths[1:]], data=data[lengths[0]:]), dict(data=np.r_[data[:-1], np.float32(np.inf)]),
        dict(crossings=[*c["crossings"], []]), dict(clash=1, total=1), dict(horizon=0), dict(seasons=[0]),
        dict(window=0), dict(memory=0), dict(eta=np.float32(-1.0)), dict(max_weight=0), dict(max_weight=1001),
        dict(gamma=0), dict(crossings=[*c["crossings"], [2]]), overflow)
    return c | broken[int(rng.integers(len(broken)))]


def words(case: dict) -> bytes:
    count = lambda v: np.array([v], dtype="<u4").tobytes()
    counts = lambda v: count(len(v)) + np.asarray(v, dtype="<u4").tobytes()
    real = lambda v: np.array([v], dtype="<f4").tobytes()
    c = case
    return b"".join([count(c["periods"]), counts(c["starts"]), counts(c["lengths"]), c["data"].astype("<f4").tobytes(), counts(c["a"]),
                     counts(c["b"]), counts(c["origins"]), count(c["horizon"]), counts(c["seasons"]),
                     *(count(c[k]) for k in ("window", "memory", "first", "last")),
                     counts(c["level"]), count(c["gamma"]), real(c["eta"]), count(c["max_weight"]), counts(c["strata"]),
                     count(len(c["crossings"])), *map(counts, c["crossings"]), count(c["total"]), count(c["clash"]), counts(c["holes"])])


def reference(c: dict) -> Iterator[tuple[str, np.ndarray]]:
    """The array of each stage. A stage that refuses the case raises `ValueError`."""
    n = len(c["starts"])
    dates = pd.date_range("2024-01-01", periods=c["periods"] + 1, freq="D")
    names = np.array(["total" if c["clash"] and i == 0 else f"s{1000 + i}" for i in range(n)])
    panel = Panel(names, dates[:-1], "D", c["data"], np.r_[0, np.cumsum(c["lengths"])], c["starts"])
    table = pd.DataFrame({k: [f"v{v}" for v in c[k]] for k in ("a", "b")}, index=names)
    levels = [["abc"[k] for k in columns] for columns in c["crossings"]]
    hierarchy = Hierarchy.from_attributes(table, levels, series=names, include_total=c["total"] > 0)
    truth = hierarchy.aggregate(panel)
    yield "aggregate", truth.data
    yield "starts", truth.starts
    yield "levels", hierarchy.level
    yield "names", np.frombuffer("\n".join(hierarchy.nodes).encode(), np.uint8)
    average = rolling_forecasts(panel, WindowAverage(c["window"]), dates[c["origins"]], c["horizon"])
    yield "average", average.points
    models = [WindowAverage(c["window"]), *(SeasonalNaive(int(season)) for season in c["seasons"])]
    raw = rolling_forecasts(panel, models, dates[c["origins"]], c["horizon"])
    yield "seasonal", raw.points[1:]
    points = raw.points.copy()
    points.flat[c["holes"]] = np.nan
    raw = replace(raw, points=points)
    mixed = ExpWeights(float(c["eta"]), c["memory"], c["max_weight"] / 1000).combine(raw, panel, strata=c["strata"])
    yield "combine", mixed.points
    nodes = BottomUp().reconcile(mixed, hierarchy)
    yield "bottom_up", nodes.points
    for score in (Signed(), Absolute()):
        for target in (Step(), Span(c["first"], c["last"])):
            for name in ("split", "aci"):
                method = RollingSplit(c["memory"], score) if name == "split" else ACI(c["gamma"] / 1000, c["memory"], score)
                r = replay(nodes, truth, target=target, level=c["level"][: len(truth.series)] / 1000, calibrator=method)
                yield f"{name} point", np.empty(0) if isinstance(target, Step) else r.point
                yield name, np.stack([r.truth, r.score, r.threshold, r.lower, r.upper], axis=1)


def answer(reference: Iterator[tuple[str, np.ndarray]]) -> tuple[bool, list[tuple[str, np.ndarray]]]:
    """True when calibre refuses the case, and the array of each stage before that."""
    stages = []
    try:
        for stage in reference:
            stages.append(stage)
    except ValueError:
        return True, stages
    return False, stages


def arrays(block: np.ndarray) -> list[np.ndarray]:
    out, at = [], 0
    while at < len(block):
        size = int(block[at])
        out.append(block[at + 1 : at + 1 + size].view("<f4"))
        at += 1 + size
    return out


def main(program: str, cases: str = "500", seed: str = "0") -> int:
    rng = np.random.default_rng(int(seed))
    drawn = [draw(rng) for _ in range(int(cases))]
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in", Path(folder) / "out"
        source.write_bytes(np.array([len(drawn)], dtype="<u4").tobytes() + b"".join(map(words, drawn)))
        subprocess.run([program, source, target], check=True)
        got = np.frombuffer(target.read_bytes(), dtype="<u4")
    at, values, rounded, wrong = 0, Counter(), Counter(), Counter()
    for number, case in enumerate(drawn):
        size, refuses = int(got[at]), bool(got[at + 1])
        blood, at = arrays(got[at + 2 : at + 1 + size]), at + 1 + size
        refused, stages = answer(reference(case))
        values["refused"] += refused
        if (refuses, len(blood)) != (refused, len(stages)):
            wrong["refused"] += 1
            print(f"case {number}: Blood {'refuses' if refuses else 'ends'} after {len(blood)} stages, "
                  f"calibre {'refuses' if refused else 'ends'} after {len(stages)}")
        for (name, want), have in zip(stages, blood):
            want = np.ravel(want).astype(np.float32)
            values[name] += want.size
            if have.shape != want.shape:
                wrong[name] += 1
                print(f"case {number}: {name} has {have.size} values, expected {want.size}")
                continue
            same = (have == want) | (np.isnan(have) & np.isnan(want))
            close = same | np.isclose(have, want, rtol=1e-5, atol=1e-5, equal_nan=True)
            rounded[name] += int((close & ~same).sum())
            if not close.all():
                if not wrong[name]:
                    i = int(np.argmin(close))
                    print(f"case {number}: {name}[{i}] is {have[i]}, expected {want[i]}")
                wrong[name] += int((~close).sum())
    for name in values:
        print(f"{name:12s} {values[name]:>10,} values  {rounded[name]:>7,} rounded differently  {wrong[name]:>7,} wrong")
    return int(sum(wrong.values()) > 0)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
