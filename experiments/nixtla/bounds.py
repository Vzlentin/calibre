"""Task 4 with the symmetric intervals of statsforecast and mlforecast. `run.py` starts it with its settings, and `bounds.blood` does
the same with calibre."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.utils import PredictionIntervals
from sklearn.base import BaseEstimator
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive
from statsforecast.utils import ConformalIntervals

from backtest import read_sales
from theirs import SLOW, finish, lap, read_settings


class LastSeason(BaseEstimator):
    """The seasonal naive as a regressor: the only feature is the lag of a season."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LastSeason":
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x[:, 0]


def with_statsforecast(df: pd.DataFrame, settings: dict) -> pd.DataFrame:
    sf = StatsForecast(models=[SeasonalNaive(season_length=settings["season"], alias="model")], freq=1, n_jobs=settings["jobs"])
    intervals = ConformalIntervals(n_windows=settings["windows"], h=settings["horizon"], method="conformal_error")
    return sf.cross_validation(df=df, h=settings["horizon"], n_windows=settings["origins"], step_size=settings["step"], level=[settings["percent"]], prediction_intervals=intervals)


def with_mlforecast(df: pd.DataFrame, settings: dict) -> pd.DataFrame:
    forecaster = MLForecast(models={"model": LastSeason()}, freq=1, lags=[settings["season"]], num_threads=settings["jobs"])
    intervals = PredictionIntervals(n_windows=settings["windows"], h=settings["horizon"], method="conformal_error")
    return forecaster.cross_validation(
        df, n_windows=settings["origins"], h=settings["horizon"], step_size=settings["step"], level=[settings["percent"]], prediction_intervals=intervals, as_numpy=True)


def main() -> None:
    settings = read_settings()
    start = time.perf_counter()
    df = read_sales(settings["sales"], settings["labels"], np.float32)
    lap("load", start)
    answer = with_statsforecast if settings["stack"] == "statsforecast" else with_mlforecast
    found = None
    for _ in range(settings["calls"]):
        found = None
        start = time.perf_counter()
        found = answer(df, settings)
        if lap("call", start) > SLOW:
            break
    finish()
    if settings["out"]:
        shape = (-1, settings["origins"], settings["horizon"])
        for name, column in dict(point="model", lower=f"model-lo-{settings['percent']}", upper=f"model-hi-{settings['percent']}").items():
            ordered = found.sort_values(["unique_id", "ds"])[column].to_numpy().reshape(shape)
            ordered.transpose(0, 2, 1).astype("<f4").tofile(Path(settings["out"]) / f"{name}.f32")


if __name__ == "__main__":
    main()
