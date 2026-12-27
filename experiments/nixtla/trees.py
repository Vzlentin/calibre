"""Task 2 with mlforecast and LightGBM. `run.py` starts it with its settings, and `trees.blood` does the same with calibre."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean

from theirs import SLOW, finish, lap, read_settings

FAST_CORES = 6
"""LightGBM waits for its slowest thread, and this Mac also has 12 slower cores."""


def long_table(rows: np.ndarray, dates: pd.DatetimeIndex, covariates: dict[str, np.ndarray]) -> pd.DataFrame:
    """The table of the cells `[S, T]` that `rows` keeps."""
    series, times = np.nonzero(rows)
    ids = pd.Categorical.from_codes(series, categories=[f"{i:05d}" for i in range(len(rows))])
    return pd.DataFrame({"unique_id": ids, "ds": dates[times]} | {name: values[rows] for name, values in covariates.items()})


def read_tables(settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The history of each series from its first sale, and the covariates of the horizon."""
    base, periods, names = Path(settings["base"]), settings["periods"], settings["covariates"]
    starts = np.fromfile(base / "starts.f32", "<f4").astype(int)
    when = np.arange(periods + settings["horizon"])
    values = np.fromfile(base / "covariates.f32", "<f4").reshape(len(names), len(starts), len(when))
    covariates = dict(zip(names, values, strict=True))
    dates = pd.DatetimeIndex(np.asarray(settings["days"], "datetime64[D]").astype("datetime64[ns]"))
    past = long_table((when >= starts[:, None]) & (when < periods), dates, covariates)
    past["y"] = np.fromfile(base / "values.f32", "<f4")
    known = {name: x for name, x in covariates.items() if name not in settings["static"]}
    return past, long_table(np.tile(when >= periods, (len(starts), 1)), dates, known)


def main() -> None:
    settings = read_settings()
    start = time.perf_counter()
    past, ahead = read_tables(settings)
    lap("load", start)

    means = {}
    for lag, window in settings["means"]:
        means.setdefault(lag, []).append(RollingMean(window))
    threads = FAST_CORES if settings["stack"].endswith("6 threads") else settings["jobs"]
    model = LGBMRegressor(
        objective="tweedie", tweedie_variance_power=settings["power"], n_estimators=settings["trees"], learning_rate=settings["rate"],
        num_leaves=settings["leaves"], min_child_samples=settings["min_leaf"], subsample=settings["row_share"], subsample_freq=1,
        colsample_bytree=settings["column_share"], reg_lambda=settings["l2"], random_state=settings["seed"], n_jobs=threads, verbosity=-1)
    out = Path(settings["out"])
    if settings["table"]:
        forecaster = MLForecast(models=[], freq="D", lags=settings["lags"], lag_transforms=means, date_features=settings["dates"], num_threads=settings["jobs"])
        x, y = forecaster.preprocess(past, static_features=settings["static"], dropna=False, return_X_y=True, as_numpy=True)
        order = [forecaster.ts.features_order_.index(name) for name in settings["columns"]]
        finish()
        x[:, order].T.astype("<f4").tofile(out / "table.f32")
        np.asarray(y).astype("<f4").tofile(out / "targets.f32")
        return

    for _ in range(settings["calls"]):
        start = time.perf_counter()
        forecaster = MLForecast(models={"trees": model}, freq="D", lags=settings["lags"], lag_transforms=means, date_features=settings["dates"], num_threads=settings["jobs"])
        # An array saves LightGBM a copy, as their guide to NumPy says.
        forecaster.fit(past, static_features=settings["static"], dropna=False, as_numpy=True)
        lap("fit", start)
        middle = time.perf_counter()
        found = forecaster.predict(settings["horizon"], X_df=ahead)
        lap("predict", middle)
        if lap("call", start) > SLOW:
            break
    finish()
    found["trees"].to_numpy().astype("<f4").tofile(out / "0.f32")


if __name__ == "__main__":
    main()
