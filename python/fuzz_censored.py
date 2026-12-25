"""Compare the censored-sales calibrators of the Blood core with calibre on random cases.

    python fuzz_censored.py PROGRAM [CASES] [SEED]

PROGRAM reads INPUT and writes OUTPUT: `PROGRAM INPUT OUTPUT`. Both files hold little-endian 32-bit words.
INPUT is the number of cases, then the fields of each case in the order of `FIELDS`:

- `count`: one u32
- `milli`: one u32, a thousandth of the value
- `counts`, `millis`: the length, then the items as above
- `reals`: the length, then float32 bits

OUTPUT holds for each case its number of words, 1 when PROGRAM refuses it, then seven arrays, or those before the
refusal. Each one is its length and float32 bits: the sales of the `N` series and of their total, their censoring
flags as 0 or 1, then the truths, scores, thresholds, lower and upper bounds `[N, C, O]`. The first two hold only the
observations of each node, end to end. One series has no total, and a case without flags gives no flags. The bounds
are those of the `N` series alone.

The last cases break one rule of the inputs, and both programs must refuse them at the same stage.
"""

import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from calibre import (BCI, KMACI, Absolute, ExponentialShortfall, ForecastScale, Hierarchy, KMSplit, LinearShortfall, Miss,
                     OnlineRiskControl, Panel, PointForecasts, Pool, ResidualScale, Signed, Span, Step, UnitScale, replay)
from fuzz import answer, arrays

warnings.filterwarnings("ignore")

FIELDS = {
    "periods": "count",
    "starts": "counts",       # [N], first period of each series
    "lengths": "counts",      # [N]
    "sales": "reals",         # the series end to end
    "censored": "counts",     # as the sales, 1 where they are a lower limit of the demand, empty without flags
    "origins": "counts",      # [O]
    "horizon": "count",
    "points": "reals",        # [N, H, O], NaN where there is no forecast
    "first": "count",         # Span(first, last, steps=columns)
    "last": "count",
    "columns": "count",       # 0 is Step()
    "levels": "millis",       # [N]
    "method": "count",        # 0 KMSplit, 1 KMACI, 2 OnlineRiskControl, 3 BCI
    "window": "count",        # 0 keeps every known origin
    "score": "count",         # 0 Signed, 1 Absolute (BCI only)
    "scale": "count",         # 0 UnitScale, 1 ForecastScale, 2 ResidualScale
    "power": "milli",         # ForecastScale
    "floor": "milli",         # ForecastScale and ResidualScale
    "scale_window": "count",  # ResidualScale, 0 is all
    "groups": "counts",       # [N], empty without a Pool
    "weights": "millis",      # [N], empty without a Pool
    "node_state": "count",    # 1 keeps the state per node, 0 per pool
    "as_observed": "count",   # 1 counts censored scores as observed (not for KMSplit)
    "cap": "count",           # 1 is cap="max_score" (KMSplit and KMACI)
    "gamma": "milli",
    "loss": "count",          # OnlineRiskControl: 0 Miss, 1 ExponentialShortfall, 2 LinearShortfall
    "loss_size": "milli",     # its rate or its scale
    "target_risk": "milli",   # OnlineRiskControl, 0 takes the risk from the level
    "grid_size": "count",     # BCI
    "lookahead": "count",     # BCI horizon
    "lambda_init": "milli",   # BCI
    "lambda_max": "milli",    # BCI
    "cost_weight": "millis",  # BCI [N]
}
METHODS = ("KMSplit", "KMACI", "OnlineRiskControl", "BCI")
BOUNDS = ("threshold", "lower", "upper")


def draw(rng: np.random.Generator) -> dict:
    n, periods, horizon = int(rng.integers(1, 7)), int(rng.integers(12, 55)), int(rng.integers(1, 7))
    if rng.random() < 0.01:
        # The core splits the nodes into tasks from 32 nodes on.
        n, periods = int(rng.integers(33, 70)), int(rng.integers(12, 20))
    starts = rng.integers(0, periods - 3, n) * (rng.random(n) < 0.3)
    lengths = np.where(rng.random(n) < 0.7, periods - starts, rng.integers(1, periods - starts + 1))
    whole = rng.random() < 0.6
    sales = rng.poisson(3, lengths.sum()) if whole else rng.gamma(0.7, 6.0, lengths.sum())
    censored = rng.random(len(sales)) < rng.choice([0.0, 0.1, 0.4, 1.0], p=[0.2, 0.4, 0.35, 0.05])
    free = np.arange(periods)
    origins = free[int(rng.integers(0, periods // 2)):]
    if rng.random() < 0.3:
        origins = np.sort(rng.choice(free, int(rng.integers(1, periods)), replace=False))
    points = rng.poisson(3, (n, horizon, len(origins))) if whole else rng.gamma(2.0, 2.0, (n, horizon, len(origins)))
    points = points - rng.choice([0, 3], p=[0.7, 0.3])
    points = np.where(rng.random(points.shape) < rng.choice([0.0, 0.05]), np.nan, points)
    columns = int(rng.integers(1, min(horizon, 4) + 1))
    first = int(rng.integers(1, horizon - columns + 2))
    method = int(rng.integers(4))
    pooled = rng.random() < 0.5
    observed = int(method != 0 and rng.random() < 0.4)
    lambda_max = int(rng.choice([2000, 20000]))
    return dict(
        periods=periods, starts=starts, lengths=lengths, sales=sales.astype(np.float32),
        censored=censored.astype(int) if rng.random() < 0.95 else np.zeros(0, int), origins=origins, horizon=horizon,
        points=points.astype(np.float32), first=first, last=int(rng.integers(first, horizon - columns + 2)),
        columns=columns if rng.random() < 0.85 else 0,
        levels=rng.choice([500, 600, 750, 800, 900, 950, 990], n), method=method, window=int(rng.choice([0, 1, 5, 12, 52])),
        score=int(method == 3 and observed and rng.random() < 0.5), scale=int(rng.integers(3)), power=int(rng.choice([0, 500, 650, 1000])),
        floor=int(rng.choice([100, 1000])), scale_window=int(rng.choice([0, 3, 10])),
        groups=rng.integers(0, 3, n) if pooled else np.zeros(0, int), weights=rng.choice([500, 1000, 3000], n) if pooled else np.zeros(0, int),
        node_state=int(rng.random() < 0.5), as_observed=observed, cap=int(rng.random() < 0.4), gamma=int(rng.choice([10, 50, 300])),
        loss=int(rng.integers(3)), loss_size=int(rng.choice([200, 1000, 4000])), target_risk=int(rng.choice([0, 50, 300])),
        grid_size=int(rng.integers(5, 42)), lookahead=int(rng.integers(1, 5)),
        lambda_init=int(rng.choice([0, lambda_max, rng.integers(lambda_max)], p=[0.2, 0.1, 0.7])), lambda_max=lambda_max, cost_weight=rng.choice([500, 1000, 2000], n))


def spoil(rng: np.random.Generator, c: dict) -> dict:
    """Break one rule of the inputs."""
    n, points = len(c["starts"]), c["points"]
    pool = dict(groups=np.zeros(n, int), weights=np.full(n, 1000))
    broken = (
        dict(censored=np.zeros(len(c["sales"]) + 1, int)), dict(horizon=0, points=points[:, :0], columns=0),
        dict(points=np.concatenate([points, points[:, :, -1:]], axis=2)), dict(levels=np.r_[c["levels"], 500]),
        dict(levels=np.r_[0, c["levels"][1:]]), dict(levels=np.r_[1000, c["levels"][1:]]),
        dict(first=0, columns=1), dict(first=2, last=1, columns=1), dict(last=c["horizon"], columns=2),
        *(dict(method=method, gamma=0) for method in (1, 2, 3)), dict(scale=1, floor=0), dict(scale=2, floor=0),
        pool | dict(weights=np.r_[0, pool["weights"][1:]]), pool | dict(weights=np.full(n + 1, 1000)),
        dict(method=2, loss=1, loss_size=0), dict(method=2, loss=2, loss_size=0), dict(method=2, target_risk=1000),
        dict(method=3, score=1, as_observed=0), dict(method=3, lookahead=0), dict(method=3, grid_size=4),
        dict(method=3, lambda_init=0, lambda_max=0), dict(method=3, lambda_init=c["lambda_max"] + 1),
        dict(method=3, cost_weight=np.r_[0, c["cost_weight"][1:]]), dict(method=3, cost_weight=np.full(n + 1, 1000)))
    return c | broken[int(rng.integers(len(broken)))]


def words(case: dict) -> bytes:
    parts = []
    for name, kind in FIELDS.items():
        value = np.ravel(case[name])
        if kind in ("counts", "millis", "reals"):
            parts.append(np.array([value.size], dtype="<u4").tobytes())
        parts.append(value.astype("<f4" if kind == "reals" else "<u4").tobytes())
    return b"".join(parts)


def calibrator(c: dict):
    window = c["window"] or None
    scale = (UnitScale(), ForecastScale(c["power"] / 1000, c["floor"] / 1000),
             ResidualScale(c["scale_window"] or None, c["floor"] / 1000))[c["scale"]]
    pool = Pool(c["groups"], c["weights"] / 1000, "node" if c["node_state"] else "pool") if len(c["groups"]) else None
    mode, cap = ("km", "as_observed")[c["as_observed"]], ("infinite", "max_score")[c["cap"]]
    gamma = c["gamma"] / 1000
    if c["method"] == 0:
        return KMSplit(window, scale=scale, pool=pool, cap=cap)
    if c["method"] == 1:
        return KMACI(gamma, window, scale=scale, pool=pool, censoring=mode, cap=cap)
    if c["method"] == 2:
        size = c["loss_size"] / 1000
        loss = (Miss(), ExponentialShortfall(size), LinearShortfall(size))[c["loss"]]
        return OnlineRiskControl(loss, gamma, window, target_risk=c["target_risk"] / 1000 or None, scale=scale, pool=pool, censoring=mode)
    return BCI(gamma, horizon=c["lookahead"], grid_size=c["grid_size"], lambda_init=c["lambda_init"] / 1000,
               lambda_max=c["lambda_max"] / 1000, window=window, score=(Signed(), Absolute())[c["score"]], scale=scale, pool=pool,
               censoring=mode, cost_weight=c["cost_weight"] / 1000)


def reference(c: dict) -> Iterator[tuple[str, np.ndarray]]:
    """The array of each stage. A stage that refuses the case raises `ValueError`."""
    n = len(c["starts"])
    dates = pd.date_range("2024-01-01", periods=c["periods"], freq="D")
    names = np.array([f"s{1000 + i}" for i in range(n)])
    flags = c["censored"] > 0 if len(c["censored"]) else None
    panel = Panel(names, dates, "D", c["sales"], np.r_[0, np.cumsum(c["lengths"])], c["starts"], flags)
    nodes = Hierarchy.from_attributes(pd.DataFrame(index=names), [], series=names).aggregate(panel)
    yield "sums", nodes.data
    yield "flags", np.zeros(0) if flags is None else nodes.censored
    target = Span(c["first"], c["last"], c["columns"]) if c["columns"] else Step()
    r = replay(PointForecasts(c["points"], names, dates[c["origins"]]), panel, target=target,
               level=c["levels"] / 1000, calibrator=calibrator(c))
    for name in ("truth", "score", *BOUNDS):
        yield name, getattr(r, name)


def close(have: np.ndarray, want: np.ndarray) -> np.ndarray:
    return np.isclose(have, np.ravel(want).astype(np.float32), rtol=1e-5, atol=1e-5, equal_nan=True)


def main(program: str, cases: str = "1000", seed: str = "0") -> int:
    rng = np.random.default_rng(int(seed))
    drawn = [draw(rng) for _ in range(int(cases))]
    # At the end, so that the valid cases of a seed stay the same.
    drawn += [spoil(rng, draw(rng)) for _ in range(int(cases) // 12)]
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in", Path(folder) / "out"
        source.write_bytes(np.array([len(drawn)], dtype="<u4").tobytes() + b"".join(map(words, drawn)))
        subprocess.run([program, source, target], check=True)
        got = np.frombuffer(target.read_bytes(), dtype="<u4")
    at, values, wrong, first_wrong = 0, Counter(), Counter(), {}
    for number, case in enumerate(drawn):
        kind = METHODS[case["method"]] + (" pooled" if len(case["groups"]) else "")
        size, refuses = int(got[at]), bool(got[at + 1])
        blood, at = arrays(got[at + 2 : at + 1 + size]), at + 1 + size
        refused, stages = answer(reference(case))
        values["refused"] += refused
        if (refuses, len(blood)) != (refused, len(stages)):
            wrong["refused"] += 1
            first_wrong.setdefault("refused", f"case {number} ({kind}): Blood {'refuses' if refuses else 'ends'} after {len(blood)} "
                                              f"stages, calibre {'refuses' if refused else 'ends'} after {len(stages)}")
            continue
        have, want = {name: block for (name, _), block in zip(stages, blood)}, dict(stages)
        for name in want:
            if have[name].size != want[name].size:
                sys.exit(f"case {number} ({kind}): {name} has {have[name].size} values, expected {want[name].size}")
        for name in want:
            key = name if name in ("sums", "flags", "truth", "score") else kind
            values[key] += want[name].size
            bad = ~close(have[name], want[name])
            wrong[key] += int(bad.sum())
            if bad.any() and key not in first_wrong:
                i = int(np.argmax(bad))
                first_wrong[key] = f"case {number}: {name}[{i}] is {have[name][i]}, expected {np.ravel(want[name])[i]}"
    if at != len(got):
        sys.exit(f"the output has {len(got) - at} words too many")
    for key in sorted(values):
        print(f"{key:26s} {values[key]:>10,} values  {wrong[key]:>7,} wrong  {first_wrong.get(key, '')}")
    return int(sum(wrong.values()) > 0)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
