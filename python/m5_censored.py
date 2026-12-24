"""The censored-sales calibrators of calibre on every KEEP-th series of M5, a day without sales as a stockout.

    python m5_censored.py SOURCE [KEEP] [DUMP]

It prints the seconds of each calibrator as JSON, and writes its thresholds `[N, C, O]` to DUMP/NAME.f32.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from calibre import BCI, KMACI, Hierarchy, KMSplit, Panel, Pool, Span, WindowAverage, replay, rolling_forecasts
from m5 import FIRST_ORIGIN, LEVEL, LEVELS, ORIGINS, WINDOW, read


def main(source: str, keep: str = "32", dump: str = "") -> None:
    values, dates, attributes = read(Path(source), int(keep))
    n, days = values.shape
    panel = Panel(attributes.index.to_numpy(dtype=str), dates, "D", values.ravel(), np.arange(n + 1) * days,
                  np.zeros(n, dtype=np.int64), values.ravel() == 0)
    hierarchy = Hierarchy.from_attributes(attributes, LEVELS, series=panel.series)
    truth = hierarchy.aggregate(panel)
    forecasts = rolling_forecasts(truth, WindowAverage(WINDOW), dates[FIRST_ORIGIN : FIRST_ORIGIN + ORIGINS], 9).select(0)
    week, seconds = Span(1, 7), {}
    for name, target, method in (
        ("km_split", week, KMSplit(52)),
        ("km_aci", week, KMACI(0.05, 52)),
        ("km_split_pooled", week, KMSplit(52, pool=Pool(hierarchy.level))),
        ("bci", Span(1, 7, steps=3), BCI(0.5, horizon=3, grid_size=41, window=52, censoring="km")),
    ):
        start = time.perf_counter()
        result = replay(forecasts, truth, target=target, level=LEVEL, calibrator=method)
        seconds[name] = round(time.perf_counter() - start, 3)
        if dump:
            result.threshold.astype("<f4").tofile(Path(dump) / f"{name}.f32")
    print(json.dumps({"nodes": hierarchy.n_nodes, "seconds": seconds}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
