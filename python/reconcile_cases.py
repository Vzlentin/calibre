"""The cases of `cases.reconcile`, and the answers of calibre to them.

    python reconcile_cases.py INPUT OUTPUT

This stand-in takes the arguments of the Blood program. The format is that of `model_cases.py`, and the fields
are those of `KINDS`, in order. S series, B bottom series, N nodes, M models, H steps, O origins, K origins of errors.

- `forecast`: `rolling_forecasts` of one model. The answer is the points `[S, H, O]`.
- `ensemble`: `BootstrapEnsemble`, fitted at the first origin. The answer is the points `[S, 1, O]`, the out-of-bag errors
  `[S, 1, R]` and their origins `[R]`, then the weight of each bag that was fitted. When no series is long enough, it
  is the points alone.
- `combine`: one combiner. The answer is the points `[S, H, O]`, the errors `[S, H, K]` of the fit and their origins
  `[K]` when the combiner keeps them, the model of each series for `FrozenBestPerStratum` (-1 without one), then the first
  position and the length of `fit_origins`.
- `residuals`: `residual_window`. The answer is `[S, T]`, a column for each position of `wanted`.
- `reconcile`: one reconciler on the hierarchy of the levels `a`, `b` and `a` crossed with `b`. The answer is the points
  `[N, H, O]`, then `reconcile_residuals` of the errors `[N, H, K]`. After `MinTShrink.fit`, both calls get `history` with its
  nodes in reverse order, so that an answer that does not keep the factors of the fit is wrong.

An empty answer means that calibre refuses the case, for one of `REFUSALS`.

Only `BootstrapEnsemble` draws random numbers, and `draws` holds them: the sorted rows of each bag, in the order in which
calibre draws them from `seed`, which only the stand-in reads. The program stops at the same bag as calibre.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from calibre import (AR1, OLS, BestPerStratum, BootstrapEnsemble, BottomUp, ExpWeights, FitResiduals, Forecasts, FrozenBestPerStratum, Hierarchy,
                     MinTShrink, PassThrough, PointForecasts, SeasonalNaive, WindowAverage, Windows, WlsStruct, WlsVar, reconcile_residuals,
                     residual_window, rolling_forecasts)
from case_check import calendar, names, panel, stand_in

warnings.filterwarnings("ignore")

MODELS = ("SeasonalNaive", "WindowAverage", "AR1")
LEARNERS = ("mean", "linear")
"""The mean of the targets, or least squares with an intercept. Its coefficients have the smallest norm when several fit."""
COMBINERS = ("PassThrough", "BestPerStratum", "FrozenBestPerStratum", "ExpWeights")
RECONCILERS = ("BottomUp", "OLS", "WlsStruct", "WlsVar", "MinTShrink")

PANEL = {
    "periods": "count",
    "starts": "counts",     # [S], first period of each series
    "lengths": "counts",    # [S]
    "data": "reals",        # the series one after another
    "origins": "counts",    # [O]
}
KINDS = {
    "forecast": {
        **PANEL,
        "horizon": "count",
        "max_history": "count",     # 0 is None
        "model": "count",           # an index of MODELS
        "size": "count",            # season_length or window_size
        "min_samples": "count",     # WindowAverage
        "slope_limit": "milli",     # AR1
    },
    "ensemble": {
        **PANEL,
        "max_history": "count",     # 0 is None
        "learner": "count",         # an index of LEARNERS
        "lags": "count",
        "estimators": "count",      # fewest bags
        "max_estimators": "count",
        "seed": "count",            # for the stand-in only
        "draws": "counts",          # [max_estimators, R]
    },
    "combine": {
        **PANEL,
        "horizon": "count",
        "points": "reals",          # [M, S, H, O]
        "method": "count",          # an index of COMBINERS
        "strata": "counts",         # [S], empty is None
        "window": "count",          # 0 is None
        "loss": "count",            # 0 mae, 1 rmse
        "eta": "real",              # ExpWeights
        "max_weight": "milli",      # ExpWeights
        "validation_end": "count",  # FrozenBestPerStratum: a period, as in the next two
        "eligible": "counts",       # [L, M], 1 where the stratum of label 0..L-1 can select the model. Empty is None
        "calibration": "counts",    # first position and end of the range that fit_origins gets
        "error_models": "counts",   # [E], the models with errors, empty without any
        "errors": "reals",          # [E, S, H, K]
        "error_origins": "counts",  # [E, K]
    },
    "residuals": {**PANEL, "horizon": "count", "points": "reals", "wanted": "counts"},  # points is [S, H, O]
    "reconcile": {
        "a": "counts",              # [B], first attribute of each bottom series
        "b": "counts",              # [B]
        "total": "count",           # 1 adds the total node
        "method": "count",          # an index of RECONCILERS
        "nodes": "count",           # 1 when points and errors hold the N nodes, 0 for the B bottom series
        "horizon": "count",
        "points": "reals",          # [B or N, H, O]
        "history": "reals",         # [N, T], the residuals that WlsVar and MinTShrink read
        "fitted": "count",          # 1 calls MinTShrink.fit on history first, and the later calls get history reversed
        "errors": "reals",          # [B or N, H, K]
    },
}
REFUSALS = ("no OOB model", "PassThrough requires M == 1", "validation_end must not follow", "increase calibration_origins",
            "the validation window starts before", "eligible_models is missing", "requires finite node forecasts", "at least 2 complete residual periods")


def forecast(c: dict) -> dict[str, np.ndarray]:
    if c["max_history"] and c["max_history"] < (c["size"], c["min_samples"], 3)[c["model"]]:
        return {}
    match MODELS[c["model"]]:
        case "SeasonalNaive":
            model = SeasonalNaive(c["size"])
        case "WindowAverage":
            model = WindowAverage(c["size"], min_samples=c["min_samples"])
        case _:
            model = AR1(c["slope_limit"])
    return {"points": rolling_forecasts(panel(c), model, calendar(c["periods"])[c["origins"]], c["horizon"], max_history=c["max_history"] or None).points}


def ensemble(c: dict) -> dict[str, np.ndarray]:
    truth = panel(c)
    windows = Windows.from_panel(truth, truth.periods[c["origins"]], max_history=c["max_history"] or None)
    learner = {"mean": DummyRegressor, "linear": LinearRegression}[LEARNERS[c["learner"]]]()
    fit = BootstrapEnsemble(learner, c["lags"], c["estimators"], c["seed"], c["max_estimators"]).fit(truth, windows)
    answer = {"points": fit.predict(truth, windows)}
    if fit.residuals is not None:
        answer |= {"errors": fit.residuals.errors, "error_origins": truth.origin_indices(fit.residuals.origins), "weights": fit.ensemble_weights}
    return answer


def combine(c: dict) -> dict[str, np.ndarray]:
    truth, series, count, horizon = panel(c), names(len(c["starts"])), len(c["starts"]), c["horizon"]
    dates, window, loss = truth.periods, c["window"] or None, ("mae", "rmse")[c["loss"]]
    points = c["points"].reshape(-1, count, horizon, len(c["origins"]))
    labels = [f"m{m}" for m in range(len(points))]
    residuals = None
    if len(c["error_models"]):
        shape = (len(c["error_models"]), count, horizon, -1)
        kept = {int(m): FitResiduals(errors, series, dates[origins]) for m, errors, origins in zip(
            c["error_models"], c["errors"].reshape(shape), c["error_origins"].reshape(shape[0], -1), strict=True)}
        residuals = tuple(kept.get(m) for m in range(len(points)))
    match COMBINERS[c["method"]]:
        case "PassThrough":
            method = PassThrough()
        case "BestPerStratum":
            method = BestPerStratum(window, loss)
        case "ExpWeights":
            method = ExpWeights(c["eta"], window, c["max_weight"], loss)
        case _:
            allowed = c["eligible"].reshape(-1, len(points))
            eligible = {label: [labels[m] for m in np.flatnonzero(row)] for label, row in enumerate(allowed)} if len(allowed) else None
            method = FrozenBestPerStratum(dates[c["validation_end"]].date(), c["window"], eligible)
    forecasts = Forecasts(points, series, dates[c["origins"]], labels, residuals)
    strata = c["strata"] if len(c["strata"]) else None
    mixed = method.combine(forecasts, truth, strata=strata)
    answer = {"points": mixed.points}
    if mixed.fit_residuals is not None:
        answer |= {"errors": mixed.fit_residuals.errors, "error_origins": truth.origin_indices(mixed.fit_residuals.origins)}
    if isinstance(method, FrozenBestPerStratum):
        answer["selected"] = method.select_models(forecasts, truth, strata)
    fit = method.fit_origins(dates, range(*c["calibration"]))
    return answer | {"fit_origins": np.array([fit.start, len(fit)])}


def residuals(c: dict) -> dict[str, np.ndarray]:
    truth = panel(c)
    points = PointForecasts(c["points"].reshape(len(c["starts"]), c["horizon"], -1), truth.series, truth.periods[c["origins"]])
    return {"residuals": residual_window(points, truth, truth.periods[c["wanted"]])}


def hierarchy(a: np.ndarray, b: np.ndarray, total: int) -> Hierarchy:
    table = pd.DataFrame({"a": [f"v{v}" for v in a], "b": [f"v{v}" for v in b]}, index=names(len(a)))
    return Hierarchy.from_attributes(table, ["a", "b", ("a", "b")], include_total=bool(total))


def reconcile(c: dict) -> dict[str, np.ndarray]:
    tree = hierarchy(c["a"], c["b"], c["total"])
    series = tree.nodes if c["nodes"] else tree.nodes[: tree.n_bottom]
    method = (BottomUp, OLS, WlsStruct, WlsVar, MinTShrink)[c["method"]]()
    history = c["history"].reshape(tree.n_nodes, -1) if len(c["history"]) else None
    if c["fitted"]:
        method, history = method.fit(tree, history), history[::-1]
    points, errors = (c[name].reshape(len(series), c["horizon"], -1) for name in ("points", "errors"))
    nodes = method.reconcile(PointForecasts(points, series, calendar(points.shape[2])), tree, residuals=history)
    projected = reconcile_residuals(FitResiduals(errors, series, calendar(errors.shape[2])), method, tree, history=history)
    return {"points": nodes.points, "errors": projected.errors}


def answer(kind: str, case: dict) -> dict[str, np.ndarray]:
    try:
        return {"forecast": forecast, "ensemble": ensemble, "combine": combine, "residuals": residuals, "reconcile": reconcile}[kind](case)
    except (ValueError, RuntimeError) as error:
        if any(reason in str(error) for reason in REFUSALS):
            return {}
        raise


if __name__ == "__main__":
    stand_in(KINDS, answer)
