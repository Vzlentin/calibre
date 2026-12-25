"""Accuracy of boosted trees on all of M5, against LightGBM on the same features.

    python m5_accuracy.py PROGRAM DATA            compare with results/models.json
    python m5_accuracy.py PROGRAM DATA --write    store the numbers of PROGRAM there

Three cutoffs of 28 days, a Tweedie model on 800 days. `wrmsse` is the M5 score of a 28-day forecast, the mean
over the 12 levels. It moves by 3% with the seed alone, so it is a mean over five seeds. The one-day-ahead
forecasts of the same 28 days, from one fit, move much less: they judge the trees.
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model_cases import DATES, LOSSES, read_answers, write

STORE = Path(__file__).resolve().parent.parent / "results" / "models.json"
CUTOFFS, SEEDS, HORIZON, DAYS, POWER = (1885, 1913, 1941), (1, 2, 3, 4, 5), 28, 800, 1.1
KEYS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
LEVELS = [[], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"], ["state_id", "cat_id"], ["state_id", "dept_id"], ["store_id", "cat_id"],
          ["store_id", "dept_id"], ["item_id"], ["item_id", "state_id"], ["item_id", "store_id"]]
MARGIN = 1.01


class M5:
    def __init__(self, folder: Path) -> None:
        train, test = (pd.read_csv(folder / f"sales_{part}_evaluation.csv") for part in ("train", "test"))
        if not train[KEYS].equals(test[KEYS]):
            sys.exit("the series of the two M5 sales files differ")
        self.keys = train[KEYS]
        self.sales = np.hstack([f.filter(regex="^d_").to_numpy(np.float32) for f in (train, test)])
        self.calendar = pd.read_csv(folder / "calendar.csv", parse_dates=["date"])
        prices = pd.read_csv(folder / "sell_prices.csv").pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")
        week = prices.columns.get_indexer(self.calendar.wm_yr_wk)
        self.price = np.nan_to_num(prices.reindex(pd.MultiIndex.from_frame(train[["store_id", "item_id"]])).to_numpy(np.float32)[:, week])

    def covariates(self, first: int, last: int) -> np.ndarray:
        """`[K, S, T]`: price, event, SNAP day of the state, then the five attributes as codes."""
        shape, days = (len(self.keys), last - first), self.calendar.iloc[first:last]
        event = days.event_type_1.fillna("none").map({"none": 0, "Cultural": 1, "National": 2, "Religious": 3, "Sporting": 4})
        snap = days[["snap_CA", "snap_TX", "snap_WI"]].to_numpy(np.float32).T[self.keys.state_id.map({"CA": 0, "TX": 1, "WI": 2})]
        codes = [np.broadcast_to(self.keys[key].astype("category").cat.codes.to_numpy(np.float32)[:, None], shape) for key in KEYS]
        return np.stack([self.price[:, first:last], np.broadcast_to(event.to_numpy(np.float32), shape), snap, *codes])

    def case(self, cutoff: int, seed: int, ahead: bool) -> dict:
        """A 28-day forecast at `cutoff`, or with `ahead` one-day forecasts of the same days from one fit."""
        periods, horizon = (DAYS + HORIZON - 1, 1) if ahead else (DAYS, HORIZON)
        first = cutoff - DAYS
        # A series starts at its first sale. One that starts at the cutoff or later keeps its last day, so it gets no NaN.
        starts = np.clip((self.sales > 0).argmax(axis=1) - first, 0, DAYS - 1)
        window = self.sales[:, first : first + periods]
        return dict(
            freq=0, days=self.calendar.date.to_numpy()[first : first + periods + horizon].astype("datetime64[D]").astype(int), horizon=horizon,
            starts=starts, lengths=periods - starts, data=np.concatenate([row[s:] for row, s in zip(window, starts)]), history=[],
            origins=np.arange(DAYS - 1, periods), frozen=1, refit_every=1, fit_periods=0, lookback=0, max_history=0, lags=[1, 7, 14, 28],
            transform_lags=[1, 1, 7, 7, 28], transform_windows=[7, 28, 7, 28, 28], dates=[DATES.index(d) for d in ("dayofweek", "month", "day")],
            covariates=self.covariates(first, first + periods + horizon), scaled=0, dropna=0, count_targets=1, pools=[],
            loss=[LOSSES.index("tweedie")], power=[POWER], trees=[600], rate=[0.075], leaves=[128], depth=[0], min_leaf=[100], rows=[0.7],
            columns=[0.7], l2=[0.1], seed=seed)

    def wrmsse(self, cutoff: int, forecast: np.ndarray) -> float:
        past, truth = self.sales[:, :cutoff], self.sales[:, cutoff : cutoff + HORIZON]
        dollars = (self.price[:, cutoff - 28 : cutoff] * past[:, -28:]).sum(axis=1)
        scores = []
        for level in LEVELS:
            group = self.keys.groupby(level).ngroup().to_numpy() if level else np.zeros(len(past), int)
            total = lambda x: np.stack([np.bincount(group, column) for column in x.T], axis=1)  # noqa: E731
            history, weight = total(past), np.bincount(group, dollars)
            started = np.arange(1, cutoff) > (history > 0).argmax(axis=1)[:, None]
            scale = (np.diff(history, axis=1) ** 2 * started).sum(axis=1) / np.maximum(started.sum(axis=1), 1)
            sold = weight > 0
            error = ((total(truth) - total(forecast)) ** 2).mean(axis=1)[sold]
            scores.append(float((weight[sold] / weight.sum() * np.sqrt(error / scale[sold])).sum()))
        return float(np.mean(scores))

    def ahead(self, cutoff: int, forecast: np.ndarray) -> tuple[float, float]:
        """RMSE and Tweedie deviance of one-day forecasts."""
        y, p = self.sales[:, cutoff : cutoff + HORIZON].astype(float), np.maximum(forecast, 1e-9).astype(float)
        parts = y ** (2 - POWER) / ((1 - POWER) * (2 - POWER)) - y * p ** (1 - POWER) / (1 - POWER) + p ** (2 - POWER) / (2 - POWER)
        return float(np.sqrt(np.mean((y - p) ** 2))), float(2 * parts.mean())


def run(program: str, case: dict) -> tuple[np.ndarray, float]:
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in", Path(folder) / "out"
        write(source, [("panel", case)])
        start = time.perf_counter()
        subprocess.run([*program.split(), source, target], check=True)
        seconds = time.perf_counter() - start
        points = read_answers(target, 1)[0].reshape(len(case["starts"]), case["horizon"], -1)
    if not np.isfinite(points).all():
        sys.exit("the forecasts of M5 hold values that are not finite")
    return points, seconds


def main(program: str, folder: str, *options: str) -> int:
    m5, found = M5(Path(folder).expanduser()), {"wrmsse": [], "ahead_rmse": [], "ahead_deviance": [], "seconds": []}
    for cutoff in CUTOFFS:
        for seed in SEEDS:
            points, seconds = run(program, m5.case(cutoff, seed, ahead=False))
            found["wrmsse"].append(m5.wrmsse(cutoff, points[:, :, 0]))
            found["seconds"].append(round(seconds, 1))
            print(f"cutoff {cutoff}  seed {seed}  wrmsse {found['wrmsse'][-1]:.4f}  {seconds:.0f} s", flush=True)
        rmse, deviance = m5.ahead(cutoff, run(program, m5.case(cutoff, SEEDS[0], ahead=True))[0][:, 0, :])
        found["ahead_rmse"].append(rmse), found["ahead_deviance"].append(deviance)
        print(f"cutoff {cutoff}  one day ahead: rmse {rmse:.4f}, deviance {deviance:.5f}", flush=True)
    store = json.loads(STORE.read_text()) if STORE.exists() else {}
    if "--write" in options:
        STORE.write_text(json.dumps(store | {"m5": found}, indent=2) + "\n")
        return 0
    failed = False
    for name in ("wrmsse", "ahead_rmse", "ahead_deviance"):
        ratio = np.mean(found[name]) / np.mean(store["m5"][name])
        failed |= not ratio <= MARGIN
        print(f"{name:15s} {np.mean(found[name]):.4f}  LightGBM {np.mean(store['m5'][name]):.4f}  {ratio - 1:+.2%}  {'' if ratio <= MARGIN else 'FAILED'}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
