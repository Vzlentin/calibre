"""Task 1 with statsforecast. `run.py` starts it with its settings, and `backtest.blood` does the same with calibre."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from statsforecast import StatsForecast
from statsforecast.models import ARIMA, SeasonalNaive, WindowAverage

from theirs import SLOW, finish, lap, read_settings


def read_sales(path: str, labels: list[str], real: type) -> pd.DataFrame:
    """The long table of statsforecast. Ids as categories are its fastest input here, before text and before polars."""
    wide = pl.read_csv(path)
    ids = wide.select(pl.concat_str(labels, separator="/")).to_series().to_numpy()
    units = wide.drop(labels).to_numpy().astype(real)
    series, periods = units.shape
    return pd.DataFrame({
        "unique_id": pd.Categorical.from_codes(np.repeat(np.arange(series), periods), categories=ids),
        "ds": np.tile(np.arange(periods), series),
        "y": units.ravel(),
    })


def models_of(settings: dict) -> list:
    season = settings["season"]
    if settings["models"] == "simple":
        return [SeasonalNaive(season_length=season), WindowAverage(window_size=settings["window"])]
    method = "CSS" if settings["stack"] == "statsforecast CSS" else "CSS-ML"
    return [ARIMA(order=(1, 0, 1), seasonal_order=(0, 1, 0), season_length=season, include_constant=True, method=method)]


def main() -> None:
    settings = read_settings()
    start = time.perf_counter()
    # The simple models give the same answer in float32, and take half the memory. A fit needs float64.
    df = read_sales(settings["sales"], settings["labels"], np.float32 if settings["models"] == "simple" else np.float64)
    lap("load", start)
    horizon, origins = settings["horizon"], settings["origins"]
    found = None
    for _ in range(settings["calls"]):
        found = None
        start = time.perf_counter()
        sf = StatsForecast(models=models_of(settings), freq=1, n_jobs=settings["jobs"], fallback_model=SeasonalNaive(season_length=settings["season"]))
        found = sf.cross_validation(df=df, h=horizon, n_windows=origins, step_size=1)
        if lap("call", start) > SLOW:
            break
    finish()
    if settings["out"]:
        for m, model in enumerate(sf.models):
            points = found[repr(model)].to_numpy().reshape(-1, origins, horizon)
            points.transpose(0, 2, 1).astype("<f4").tofile(Path(settings["out"]) / f"{m}.f32")


if __name__ == "__main__":
    main()
