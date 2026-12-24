"""Compare the censored-sales calibrators of the Blood core with calibre on random cases.

    python fuzz_censored.py PROGRAM [CASES] [SEED]

PROGRAM reads INPUT and writes OUTPUT: `PROGRAM INPUT OUTPUT`. Both files hold little-endian 32-bit words.
INPUT is the number of cases, then the fields of each case in the order of `FIELDS`:

- `count`: one u32
- `milli`: one u32, a thousandth of the value
- `counts`, `millis`: the length, then the items as above
- `reals`: the length, then float32 bits

OUTPUT holds five arrays per case, each as its length and float32 bits: the node sums `[N + 1, T]` of the
sales, their censoring flags as 0 or 1 `[N + 1, T]`, then the thresholds, lower and upper bounds `[N, C, O]`.
Row `N` of the first two is the total node. The bounds are those of the `N` nodes alone.
"""

import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from calibre import (BCI, KMACI, Absolute, ExponentialShortfall, ForecastScale, Hierarchy, KMSplit, LinearShortfall, Miss,
                     OnlineRiskControl, Panel, PointForecasts, Pool, ResidualScale, Signed, Span, UnitScale, replay)

warnings.filterwarnings("ignore")

FIELDS = {
    "periods": "count",
    "sales": "reals",         # [N, T], every series spans the calendar
    "censored": "counts",     # [N, T], 1 where the sales are a lower limit of the demand
    "origins": "counts",      # [O]
    "horizon": "count",
    "points": "reals",        # [N, H, O], NaN where there is no forecast
    "first": "count",         # Span(first, last, steps=columns)
    "last": "count",
    "columns": "count",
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


def draw(rng: np.random.Generator) -> dict:
    n, periods, horizon = int(rng.integers(1, 7)), int(rng.integers(12, 55)), int(rng.integers(1, 7))
    whole = rng.random() < 0.6
    sales = rng.poisson(3, (n, periods)) if whole else rng.gamma(0.7, 6.0, (n, periods))
    censored = rng.random((n, periods)) < rng.choice([0.0, 0.1, 0.4, 1.0], p=[0.2, 0.4, 0.35, 0.05])
    free = np.arange(periods)
    origins = free[int(rng.integers(0, periods // 2)):]
    if rng.random() < 0.3:
        origins = np.sort(rng.choice(free, int(rng.integers(1, periods)), replace=False))
    points = rng.poisson(3, (n, horizon, len(origins))) if whole else rng.gamma(2.0, 2.0, (n, horizon, len(origins)))
    points = np.where(rng.random(points.shape) < rng.choice([0.0, 0.05]), np.nan, points)
    columns = int(rng.integers(1, min(horizon, 4) + 1))
    first = int(rng.integers(1, horizon - columns + 2))
    method = int(rng.integers(4))
    pooled = rng.random() < 0.5
    observed = int(method != 0 and rng.random() < 0.4)
    lambda_max = int(rng.choice([2000, 20000]))
    return dict(
        periods=periods, sales=sales.astype(np.float32), censored=censored.astype(int), origins=origins, horizon=horizon,
        points=points.astype(np.float32), first=first, last=int(rng.integers(first, horizon - columns + 2)), columns=columns,
        levels=rng.choice([500, 600, 750, 800, 900, 950, 990], n), method=method, window=int(rng.choice([0, 1, 5, 12, 52])),
        score=int(method == 3 and observed and rng.random() < 0.5), scale=int(rng.integers(3)), power=int(rng.choice([0, 500, 650, 1000])),
        floor=int(rng.choice([100, 1000])), scale_window=int(rng.choice([0, 3, 10])),
        groups=rng.integers(0, 3, n) if pooled else np.zeros(0, int), weights=rng.choice([500, 1000, 3000], n) if pooled else np.zeros(0, int),
        node_state=int(rng.random() < 0.5), as_observed=observed, cap=int(rng.random() < 0.4), gamma=int(rng.choice([10, 50, 300])),
        loss=int(rng.integers(3)), loss_size=int(rng.choice([200, 1000, 4000])), target_risk=int(rng.choice([0, 50, 300])),
        grid_size=int(rng.integers(5, 42)), lookahead=int(rng.integers(1, 5)), lambda_init=int(rng.integers(0, lambda_max + 1)),
        lambda_max=lambda_max, cost_weight=rng.choice([500, 1000, 2000], n))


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


def reference(c: dict) -> dict[str, np.ndarray]:
    n, periods = c["sales"].shape
    dates = pd.date_range("2024-01-01", periods=periods, freq="D")
    names = np.array([f"s{1000 + i}" for i in range(n)])
    panel = Panel(names, dates, "D", c["sales"].ravel(), np.arange(n + 1) * periods, np.zeros(n, int), c["censored"].ravel() > 0)
    bottoms = np.vstack([np.eye(n), np.ones(n)])
    total = Panel(np.append(names, "total"), dates, "D", (bottoms @ c["sales"].astype(float)).ravel(), np.arange(n + 2) * periods,
                  np.zeros(n + 1, int), ((bottoms @ c["censored"]) > 0).ravel())
    if n > 1:
        total = Hierarchy.from_attributes(pd.DataFrame(index=names), [], series=names).aggregate(panel)
    r = replay(PointForecasts(c["points"], names, dates[c["origins"]]), panel, target=Span(c["first"], c["last"], c["columns"]),
               level=c["levels"] / 1000, calibrator=calibrator(c))
    return {"sums": total.data, "flags": total.censored, "threshold": r.threshold, "lower": r.lower, "upper": r.upper}


def main(program: str, cases: str = "1000", seed: str = "0") -> int:
    rng = np.random.default_rng(int(seed))
    drawn = [draw(rng) for _ in range(int(cases))]
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in", Path(folder) / "out"
        source.write_bytes(np.array([len(drawn)], dtype="<u4").tobytes() + b"".join(map(words, drawn)))
        subprocess.run([program, source, target], check=True)
        got = np.frombuffer(target.read_bytes(), dtype="<u4")
    at, values, wrong, first_wrong = 0, Counter(), Counter(), {}
    for number, case in enumerate(drawn):
        kind = METHODS[case["method"]] + (" pooled" if len(case["groups"]) else "")
        for name, want in reference(case).items():
            size = int(got[at]) if at < len(got) else 0
            have, at = got[at + 1 : at + 1 + size].view("<f4"), at + 1 + size
            want = np.ravel(want).astype(np.float32)
            key = name if name in ("sums", "flags") else kind
            values[key] += want.size
            if have.shape != want.shape:
                sys.exit(f"case {number} ({kind}): {name} has {have.size} values, expected {want.size}")
            bad = ~np.isclose(have, want, rtol=1e-5, atol=1e-5, equal_nan=True)
            wrong[key] += int(bad.sum())
            if bad.any() and key not in first_wrong:
                i = int(np.argmax(bad))
                first_wrong[key] = f"case {number}: {name}[{i}] is {have[i]}, expected {want[i]}"
    if at != len(got):
        sys.exit(f"the output has {len(got) - at} words too many")
    for key in sorted(values):
        print(f"{key:26s} {values[key]:>10,} values  {wrong[key]:>7,} wrong  {first_wrong.get(key, '')}")
    # A pooled law adds weights in float64, where another order of the sum can move a tie.
    allowed = {key: (values[key] // 100_000 if key.endswith("pooled") else 0) for key in values}
    return int(any(wrong[key] > allowed[key] for key in values))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
