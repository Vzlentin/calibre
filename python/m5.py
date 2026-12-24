"""The M5 benchmark on the Python calibre, on every KEEP-th series, with the same stages and the
same raw float32 outputs as the Blood program.

    python m5.py SOURCE [KEEP] [DUMP]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from calibre import (ACI, Absolute, BottomUp, ExpWeights, Hierarchy, Panel, PassThrough, RollingSplit, SeasonalNaive,
                     Signed, Span, Step, WindowAverage, replay, rolling_forecasts)

ATTRIBUTES = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
LEVELS = ["state_id", "store_id", "cat_id", "dept_id", ("state_id", "cat_id"), ("state_id", "dept_id"),
          ("store_id", "cat_id"), ("store_id", "dept_id"), "item_id", ("item_id", "state_id")]
FIRST_ORIGIN, ORIGINS, HORIZON = 1849, 64, 28
SEASON, WINDOW, LEVEL, SPAN = 7, 28, 0.9, Span(1, 7)
THREADS = 8


def read(source: Path, keep: int):
    sales = pd.read_csv(source / "sales_train_evaluation.csv").iloc[::keep]
    days = [c for c in sales.columns if c.startswith("d_")]
    calendar = pd.read_csv(source / "calendar.csv", parse_dates=["date"])
    ids = sales["item_id"] + "_" + sales["store_id"]
    return sales[days].to_numpy(np.float32), pd.DatetimeIndex(calendar["date"][: len(days)]), sales[ATTRIBUTES].set_index(ids)


class Clock:
    def __init__(self) -> None:
        self.times, self.last = {}, time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.times[name] = now - self.last
        self.last = time.perf_counter()

    def report(self) -> dict[str, float]:
        return {k: round(v, 3) for k, v in self.times.items()} | {"total_s": round(sum(self.times.values()), 3)}


def main(source: str, keep: str = "1", dump: str = "") -> None:
    values, dates, attributes = read(Path(source), int(keep))
    n, days = values.shape
    origins = dates[FIRST_ORIGIN : FIRST_ORIGIN + ORIGINS]

    def write(name: str, array: np.ndarray) -> None:
        if dump:
            np.asarray(array, dtype="<f4").tofile(Path(dump) / f"{name}.f32")

    def write_bounds(name: str, r) -> None:
        for field in ("truth", "score", "threshold", "lower", "upper"):
            write(f"{name}_{field}", getattr(r, field))

    gate = Clock()
    panel = Panel(series=attributes.index.to_numpy(dtype=str), periods=dates, freq="D", data=values.ravel(),
                  indptr=np.arange(0, n * days + 1, days, dtype=np.int64), starts=np.zeros(n, dtype=np.int64))
    gate.lap("panel_s")
    hierarchy = Hierarchy.from_attributes(attributes, LEVELS, series=panel.series)
    gate.lap("hierarchy_s")
    truth = hierarchy.aggregate(panel)
    gate.lap("aggregate_s")
    forecasts = rolling_forecasts(panel, SeasonalNaive(SEASON), origins, HORIZON)
    gate.lap("forecast_s")
    coherent = BottomUp().reconcile(PassThrough().combine(forecasts, panel), hierarchy)
    gate.lap("reconcile_s")
    steps = replay(coherent, truth, target=Step(), level=LEVEL, calibrator=RollingSplit(WINDOW, Absolute()))
    gate.lap("split_steps_s")
    span = replay(coherent, truth, target=SPAN, level=LEVEL, calibrator=RollingSplit(WINDOW, Signed()))
    gate.lap("split_span_s")
    write("truth", truth.data)
    write("coherent", coherent.points)
    write_bounds("steps", steps)
    write_bounds("span", span)

    ensemble = Clock()
    forecasts = rolling_forecasts(panel, [WindowAverage(WINDOW, num_threads=THREADS), SeasonalNaive(SEASON)],
                                  origins, HORIZON)
    ensemble.lap("forecast_s")
    mixed = ExpWeights(eta=1.0, window=WINDOW, max_weight=0.8).combine(forecasts, panel, num_threads=THREADS)
    ensemble.lap("combine_s")
    whole = BottomUp().reconcile(mixed, hierarchy)
    ensemble.lap("reconcile_s")
    aci = replay(whole, truth, target=SPAN, level=LEVEL, calibrator=ACI(gamma=0.05, window=WINDOW, score=Signed()))
    ensemble.lap("aci_span_s")
    write("mixed", whole.points)
    write_bounds("aci", aci)
    print(json.dumps({"nodes": hierarchy.n_nodes, "gate": gate.report(), "ensemble": ensemble.report()}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
