"""Task 3 with hierarchicalforecast. `run.py` starts it with its settings, and `reconcile.blood` does the same with calibre.

It does not import LightGBM: each of the two loads its own `libomp`, and Python only survives both when LightGBM comes first.
"""

import time
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import MinTrace, MinTraceSparse
from hierarchicalforecast.utils import SMatrix, aggregate

from theirs import SLOW, finish, lap, read_settings, timed


def main() -> None:
    settings = read_settings()
    start = time.perf_counter()
    labels, horizon, steps = settings["labels"], settings["horizon"], settings["horizon"] * settings["origins"]
    # polars makes `aggregate` about 5 times faster than pandas.
    df = pl.read_csv(settings["sales"]).unpivot(index=labels, variable_name="ds", value_name="y")
    df = df.with_columns(pl.col("ds").cast(pl.Int64), pl.col("y").cast(pl.Float32))
    base = Path(settings["base"])
    names = (base / "nodes.txt").read_text().split("\n")
    points = np.fromfile(base / "base.f32", "<f4").reshape(len(names), horizon, settings["origins"])
    errors = np.fromfile(settings["errors"], "<f4").reshape(len(names), -1)
    lap("load", start)

    # The last level must name all the columns.
    spec = [[labels[c] for c in level] for level in settings["levels"]] + [labels]
    start = time.perf_counter()
    nodes, summing, tags = aggregate(df, spec, sparse_s=True)
    lap("aggregate", start)
    del df

    ids = nodes["unique_id"].gather_every(errors.shape[1]).to_list()
    place = {name: i for i, name in enumerate(names)}
    order = np.array([place[name] for name in ids])
    # With several origins, the horizons follow each other, as one long horizon.
    ahead = points[order].transpose(0, 2, 1).reshape(len(ids), steps)
    first = int(nodes["ds"].max()) + 1
    base_df = pl.DataFrame({"unique_id": pl.Series(ids).gather(np.repeat(np.arange(len(ids)), steps)),
                            "ds": np.tile(np.arange(first, first + steps), len(ids)), "model": ahead.ravel()})
    fitted_df = nodes.with_columns(model=pl.col("y").cast(pl.Float64) - pl.Series(errors[order].ravel().astype(np.float64)))
    del nodes

    dense = settings["stack"] == "MinTrace"
    for _ in range(settings["calls"]):
        reconciler = (MinTrace if dense else MinTraceSparse)(settings["method"], num_threads=settings["jobs"])
        reconciler.fit = partial(timed, "fit", reconciler.fit)
        start = time.perf_counter()
        found = HierarchicalReconciliation(reconcilers=[reconciler]).reconcile(
            Y_hat_df=base_df, S_df=summing, tags=tags, Y_df=fitted_df if reconciler.insample else None, is_balanced=True)
        slow = lap("call", start) > SLOW
        # What a fitted reconciler takes for the next origin.
        matrix = as_matrix(summing, dense)
        start = time.perf_counter()
        reconciler.predict(S=matrix, y_hat=ahead)
        lap("reconcile", start)
        del reconciler, matrix
        if slow:
            break
    finish()
    if settings["out"]:
        result = np.empty((len(ids), steps), "<f4")
        result[order] = found[found.columns[-1]].to_numpy().reshape(len(ids), steps)
        result.reshape(len(ids), settings["origins"], horizon).transpose(0, 2, 1).tofile(Path(settings["out"]) / "0.f32")


def as_matrix(summing: SMatrix, dense: bool):
    return summing.to_dense() if dense else summing.to_csr()


if __name__ == "__main__":
    main()
