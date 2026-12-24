"""Compare the Blood core with calibre on random small cases: `python fuzz.py PROGRAM [CASES] [SEED]`."""

import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from calibre import (ACI, Absolute, BottomUp, ExpWeights, Hierarchy, Panel, RollingSplit, SeasonalNaive, Signed, Span,
                     Step, WindowAverage, replay, rolling_forecasts)

warnings.filterwarnings("ignore")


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
    return dict(
        periods=periods, starts=starts, lengths=lengths, data=data.astype(np.float32), a=rng.integers(0, 3, n), b=rng.integers(0, 3, n),
        origins=origins, horizon=horizon, season=int(rng.integers(1, 8)), window=int(rng.integers(1, 9)),
        memory=int(rng.integers(1, 20)), first=first, last=int(rng.integers(first, horizon + 1)),
        level=int(rng.choice([500, 600, 750, 800, 900, 950, 990])), gamma=int(rng.choice([10, 50, 300])),
        eta=np.float32(rng.choice([0.0, 1.0, 20.0])), max_weight=int(rng.choice([300, 600, 800, 1000])), strata=rng.integers(0, 2, n))


def words(case: dict) -> bytes:
    count = lambda v: np.array([v], dtype="<u4").tobytes()
    counts = lambda v: count(len(v)) + np.asarray(v, dtype="<u4").tobytes()
    real = lambda v: np.array([v], dtype="<f4").tobytes()
    c = case
    return b"".join([count(c["periods"]), counts(c["starts"]), counts(c["lengths"]), c["data"].astype("<f4").tobytes(), counts(c["a"]),
                     counts(c["b"]), counts(c["origins"]), *(count(c[k]) for k in ("horizon", "season", "window", "memory", "first", "last", "level")),
                     count(c["gamma"]), real(c["eta"]), count(c["max_weight"]), counts(c["strata"])])


def reference(c: dict) -> list[tuple[str, np.ndarray]]:
    n = len(c["starts"])
    dates = pd.date_range("2024-01-01", periods=c["periods"], freq="D")
    names = np.array([f"s{1000 + i}" for i in range(n)])
    panel = Panel(names, dates, "D", c["data"], np.r_[0, np.cumsum(c["lengths"])], c["starts"])
    table = pd.DataFrame({k: [f"v{v}" for v in c[k]] for k in ("a", "b")}, index=names)
    hierarchy = Hierarchy.from_attributes(table, ["a", "b", ("a", "b")], series=names)
    truth = hierarchy.aggregate(panel)
    raw = rolling_forecasts(panel, [WindowAverage(c["window"]), SeasonalNaive(c["season"])], dates[c["origins"]], c["horizon"])
    mixed = ExpWeights(float(c["eta"]), c["memory"], c["max_weight"] / 1000).combine(raw, panel, strata=c["strata"])
    nodes = BottomUp().reconcile(mixed, hierarchy)
    out = [("aggregate", truth.data), ("starts", truth.starts), ("levels", hierarchy.level), ("average", raw.points[0]),
           ("seasonal", raw.points[1]), ("combine", mixed.points), ("bottom_up", nodes.points)]
    for score in (Signed(), Absolute()):
        for target in (Step(), Span(c["first"], c["last"])):
            for name, method in (("split", RollingSplit(c["memory"], score)), ("aci", ACI(c["gamma"] / 1000, c["memory"], score))):
                r = replay(nodes, truth, target=target, level=c["level"] / 1000, calibrator=method)
                out.append((f"{name} point", np.empty(0) if isinstance(target, Step) else r.point))
                out.append((name, np.stack([r.truth, r.score, r.threshold, r.lower, r.upper], axis=1)))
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
        for name, want in reference(case):
            size = int(got[at])
            have = got[at + 1 : at + 1 + size].view("<f4")
            at += 1 + size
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
