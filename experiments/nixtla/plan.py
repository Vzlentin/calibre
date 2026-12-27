"""`plan.py SALES OUT HORIZON wls|mint`: forecast every product and every group, make them add up, and bound each one.

SALES has a line per series: its labels, then its units on each date. OUT gets a line per node and date.
"""

import sys

# On macOS, Python crashes when LightGBM comes after hierarchicalforecast: each brings its own OpenMP.
from lightgbm import LGBMRegressor  # isort: skip
import polars as pl
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import MinTrace, MinTraceSparse
from hierarchicalforecast.utils import aggregate
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import LocalStandardScaler

LEVEL = 90
DAILY = {
    "freq": "1d", "lags": [1, 7, 14, 28], "date_features": ["weekday", "month"],
    "lag_transforms": {1: [RollingMean(7), RollingMean(28)], 7: [RollingMean(7), RollingMean(28)]},
}
WEEKLY = {
    "freq": "1w", "lags": [1, 2, 3, 4, 8, 13, 52], "date_features": ["week", "month"],
    "lag_transforms": {1: [RollingMean(4), RollingMean(13)]},
}


def main(source: str, target: str, horizon: int, method: str) -> None:
    wide = pl.read_csv(source)
    labels = [name for name in wide.columns if not name.startswith("20")]
    dates = wide.columns[len(labels):]
    daily = pl.Series(dates[:2]).str.to_date().diff()[1].days == 1
    history, calibration = (400, 56) if daily else (len(dates), 51)
    sales = (wide.select(labels + dates[-history:]).unpivot(index=labels, variable_name="ds", value_name="y")
             .with_columns(pl.col("ds").str.to_date(), pl.col("y").cast(pl.Float32), total=pl.lit("total")))
    spec = [["total"], *([label] for label in labels), ["total", *labels]]
    nodes, summing, tags = aggregate(sales, spec, sparse_s=True)

    # One model for all the nodes. It is trained before the calibration, then again on everything.
    # LightGBM is faster without the slow cores.
    trees = LGBMRegressor(
        n_estimators=200, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=6, verbosity=-1)
    model = MLForecast({"forecast": trees}, target_transforms=[LocalStandardScaler()], num_threads=-1, **(DAILY if daily else WEEKLY))
    options = {"static_features": [], "dropna": False, "as_numpy": True}
    past = model.cross_validation(nodes, n_windows=calibration // horizon, h=horizon, refit=False, **options)
    ahead = model.fit(nodes, **options).predict(horizon)

    # The groups become the sums of their series, and the past errors of each node give its bounds.
    reconciler = MinTrace("mint_shrink") if method == "mint" else MinTraceSparse("wls_struct")
    found = HierarchicalReconciliation([reconciler]).reconcile(
        Y_hat_df=ahead, Y_df=past.drop("cutoff"), S_df=summing, tags=tags,
        level=[LEVEL], intervals_method="conformal", is_balanced=True)
    mean = found.columns[3]
    plan = found.select(node="unique_id", date="ds", lower=f"{mean}-lo-{LEVEL}", forecast=mean, upper=f"{mean}-hi-{LEVEL}")
    plan.write_csv(target)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
