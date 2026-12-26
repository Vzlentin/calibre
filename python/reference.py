"""The answers of calibre with Nixtla, LightGBM and XGBoost to a file of cases.

    python reference.py INPUT OUTPUT [THREADS]

It takes the arguments of `cases.models`, so every check can run on it in the place of the Blood program.
"""

import sys
import warnings

import lightgbm
import numpy as np
import pandas as pd
import xgboost
from mlforecast import MLForecast
from mlforecast.lag_transforms import ExpandingMean, RollingMean
from mlforecast.target_transforms import LocalStandardScaler
from sklearn.base import BaseEstimator
from statsforecast.models import ARIMA

from calibre import Covariate, MLForecastEngine, Panel, SeriesPools, rolling_forecasts
from calibre.forecast.core import Windows
from model_cases import DATES, FREQS, LOSSES, read, write_answers

warnings.filterwarnings("ignore")


class Probe(BaseEstimator):
    """`target / 4 + level / 4 + row / 2`, a prediction that any wrong feature or fit row moves.

    `row` is the weighted mean of the features of a row that are not NaN, 0 when all are, where column `j`
    weighs `1 / (j + 1)`. `level` is the mean of `row` over the rows of the fit, `target` that of their targets.
    """

    def fit(self, x, y):
        if len(y) == 0:
            raise ValueError("Input data must be 2 dimensional and non empty.")
        self.target_, self.level_ = float(np.mean(np.asarray(y, float))), float(self.row(x).mean())
        return self

    def row(self, x):
        x = np.asarray(x, dtype=float)
        weight = np.where(np.isnan(x), 0.0, 1.0 / (np.arange(x.shape[1]) + 1.0))
        total = weight.sum(axis=1)
        return np.divide((np.nan_to_num(x) * weight).sum(axis=1), total, out=np.zeros(len(x)), where=total > 0)

    def predict(self, x):
        return self.target_ / 4 + self.level_ / 4 + self.row(x) / 2


def model(c: dict, m: int, threads: int):
    loss, power = LOSSES[c["loss"][m]], float(c["power"][m])
    if loss == "probe":
        return Probe()
    shared = dict(n_estimators=int(c["trees"][m]), learning_rate=float(c["rate"][m]), subsample=float(c["rows"][m]),
                  colsample_bytree=float(c["columns"][m]), reg_lambda=float(c["l2"][m]), random_state=int(c["seed"]), n_jobs=threads)
    if c["leaves"][m] == 0:
        return xgboost.XGBRegressor(objective="reg:squarederror", max_depth=int(c["depth"][m]), **shared)
    extra = {"tweedie": {"tweedie_variance_power": power}, "quantile": {"alpha": power}}.get(loss, {})
    return lightgbm.LGBMRegressor(
        objective={"squared": "regression"}.get(loss, loss), num_leaves=int(c["leaves"][m]), max_depth=int(c["depth"][m]) or -1,
        min_child_samples=int(c["min_leaf"][m]), subsample_freq=1, verbosity=-1, **shared, **extra)


def panel(c: dict, threads: int) -> np.ndarray:
    freq, horizon = FREQS[c["freq"]], c["horizon"]
    if c["max_history"] and c["lookback"] > c["max_history"]:
        raise ValueError("lookback is above max_history")
    dates = pd.DatetimeIndex(np.asarray(c["days"], "datetime64[D]").astype("datetime64[ns]"))
    n, periods = len(c["starts"]), len(dates) - horizon
    names = np.array([f"s{100000 + i}" for i in range(n)])
    indptr = np.append(0, np.cumsum(c["lengths"]))
    past, now = (Panel(names, dates[:periods], freq, c[key], indptr, c["starts"]) for key in ("data", "history" if len(c["history"]) else "data"))
    values = np.reshape(c["covariates"], (-1, n, len(dates)))
    transforms: dict = {}
    for lag, window in zip(c["transform_lags"], c["transform_windows"], strict=True):
        transforms.setdefault(int(lag), []).append(RollingMean(int(window)) if window else ExpandingMean())
    engine = MLForecastEngine(
        MLForecast(models={f"m{m}": model(c, m, threads) for m in range(len(c["loss"]))}, freq=freq, lags=[int(k) for k in c["lags"]],
                   lag_transforms=transforms or None, date_features=[DATES[k] for k in c["dates"]],
                   target_transforms=[LocalStandardScaler()] if c["scaled"] else None, num_threads=threads),
        refit_every=max(c["refit_every"], 1), fit_periods=c["fit_periods"] or None, lookback=c["lookback"] or None,
        covariates=[Covariate(f"x{k}", names, dates, x) for k, x in enumerate(values)], dropna=bool(c["dropna"]),
        count_targets=bool(c["count_targets"]),
        pools=SeriesPools(tuple(tuple(names[c["pools"] == k]) for k in np.unique(c["pools"]) if k)) if len(c["pools"]) else None)
    origins, memory = past.periods[c["origins"]], c["max_history"] or None
    if c["frozen"]:
        fit = engine.fit(past, Windows.from_panel(past, origins[:1], max_history=memory))
        return fit.predict(now, Windows.from_panel(now, origins, max_history=memory), horizon)
    return rolling_forecasts(past, engine, origins, horizon, max_history=memory).points


def matrix(c: dict, threads: int) -> np.ndarray:
    columns = c["shape"][1]
    return model(c, 0, threads).fit(c["x"].reshape(-1, columns), c["y"]).predict(c["test"].reshape(-1, columns))


def sarima(c: dict, _threads: int) -> np.ndarray:
    fitted = ARIMA(order=(1, 0, 1), seasonal_order=(0, 1, 0), season_length=c["season"], include_constant=True)
    return fitted.forecast(y=c["y"].astype(np.float64), h=c["horizon"])["mean"]


def answer(kind: str, case: dict, threads: int = 1) -> np.ndarray:
    return {"panel": panel, "matrix": matrix, "sarima": sarima}[kind](case, threads)


if __name__ == "__main__":
    write_answers(sys.argv[2], [answer(kind, case, int((sys.argv[3:] or ["1"])[0])) for kind, case in read(sys.argv[1])])
