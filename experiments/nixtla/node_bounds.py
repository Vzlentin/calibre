"""Task 4 with the conformal intervals of hierarchicalforecast. `run.py` starts it with its settings, and `run_node_bounds` in
`bounds.blood` does the same with calibre."""

import time
from pathlib import Path

import numpy as np
import polars as pl
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import MinTraceSparse
from hierarchicalforecast.utils import aggregate

from theirs import SLOW, finish, lap, read_settings


def main() -> None:
    settings = read_settings()
    start = time.perf_counter()
    labels, windows, origins = settings["labels"], settings["windows"], settings["origins"]
    base = Path(settings["base"])
    names = (base / "nodes.txt").read_text().split("\n")
    points = np.fromfile(base / "base.f32", "<f4").reshape(len(names), windows + origins).astype(np.float64)
    df = pl.read_csv(settings["sales"]).unpivot(index=labels, variable_name="ds", value_name="y").with_columns(pl.col("ds").cast(pl.Int64), pl.col("y").cast(pl.Float64))
    # The last level must name all the columns.
    spec = [[labels[c] for c in level] for level in settings["levels"]] + [labels]
    # The first period has no forecast.
    nodes, summing, tags = aggregate(df.filter(pl.col("ds") > 0), spec, sparse_s=True)
    ids = nodes["unique_id"].gather_every(windows + origins).to_list()
    place = {name: i for i, name in enumerate(names)}
    order = np.array([place[name] for name in ids])
    nodes = nodes.with_columns(model=points[order].ravel())
    lap("load", start)

    level = settings["percent"]
    found = []
    for _ in range(settings["calls"]):
        found = []
        start = time.perf_counter()
        # An origin is one period before its target. Its intervals come from the errors of the last `windows` periods.
        for target in range(windows + 1, windows + origins + 1):
            past = nodes.filter(pl.col("ds").is_between(target - windows, target - 1))
            now = nodes.filter(pl.col("ds") == target).drop("y")
            found.append(HierarchicalReconciliation(reconcilers=[MinTraceSparse("wls_struct")]).reconcile(
                Y_hat_df=now, Y_df=past, S_df=summing, tags=tags, level=[level], intervals_method="conformal", is_balanced=True))
        if lap("call", start) > SLOW:
            break
    finish()
    if settings["out"]:
        mean = found[0].columns[3]
        for name, column in dict(point=mean, lower=f"{mean}-lo-{level}", upper=f"{mean}-hi-{level}").items():
            result = np.empty((len(ids), origins), "<f4")
            result[order] = np.stack([one[column].to_numpy() for one in found], axis=1)
            result.tofile(Path(settings["out"]) / f"{name}.f32")


if __name__ == "__main__":
    main()
