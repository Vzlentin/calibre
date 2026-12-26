"""The cases of `cases.conformal`, and the answers of calibre to them.

    python conformal_cases.py INPUT OUTPUT

This stand-in takes the arguments of the Blood program. The format is that of `model_cases.py`, and the fields
are those of `KINDS`, in order. N nodes, H steps, O origins, C target columns, K seed origins, Q quantiles.

- `replay`: `calibre.replay` on a ragged panel. The answer is the point `[N, C, O]` or `[N, C, O, Q]`, the truth,
  the score, the censoring flags, the threshold `[N, C, O]` or `[N, C, O, 2]`, the lower and upper bounds, then the claim.
- `steps`: the stepper of an online calibrator. It differs from `replay` when a score comes late, comes early, changes,
  or never comes. The events of step `o` come in order just before the thresholds of origin `o`. The answer is the
  threshold, then the claim.
- `pinball`: the loss of each cell, then the mean over the cells where both values are finite.

The claim is 8 numbers of the `GuaranteeDescriptor`: is the regime a long-run average, is it delay aware, does the
guarantee hold, the capped fraction, is the target the observed series, is the metric a risk, is the scope a pool,
is it aware of censoring.

An empty answer means that calibre refuses the case: a level that `NexCP` cannot reach, or seeds for `RiskControl`.

Only `SPCI` draws random numbers, and `draws` holds them: scikit-learn picks the rows of each tree from `seed`, which
only the stand-in reads. A forest is otherwise that of scikit-learn: features in float32, targets in float64, a split half
way between two values, and the first best split wins. A row drawn twice weighs twice, and counts once for `min_leaf`.
"""

import warnings

import numpy as np

from calibre import (ACI, AR1, BCI, CQR, KMACI, SPCI, Absolute, Asymmetric, ConformalPID, DtACI, EnbPI, ExponentialShortfall,
                     FitResiduals, ForecastScale, KMSplit, LinearShortfall, Miss, NestedQuantiles, NexCP, OnlineRiskControl,
                     PointForecasts, Pool, QuantileForecasts, QuantileTracker, ResidualScale, RiskControl, RollingSplit, SeasonalNaive,
                     Signed, Span, Step, UnitScale, UpperQuantiles, WindowAverage, pinball, pinball_loss, replay)
from calibre.conformal import Calibrator, GuaranteeDescriptor, Score
from case_check import calendar, names, panel, stand_in

warnings.filterwarnings("ignore")

METHODS = ("RollingSplit", "NexCP", "EnbPI", "SPCI", "ACI", "DtACI", "ConformalPID", "QuantileTracker", "RiskControl",
           "KMSplit", "KMACI", "OnlineRiskControl", "BCI")
SCORES = ("Signed", "Absolute", "Asymmetric", "CQR", "UpperQuantiles", "NestedQuantiles")
SCORECASTERS = ("none", "SeasonalNaive", "WindowAverage", "AR1")

SETTINGS = {
    "method": "count",          # an index of METHODS. A method reads the fields that calibre gives it, the others hold 0
    "levels": "millis",         # [N]
    "score": "count",           # an index of SCORES
    "quantiles": "millis",      # [Q], levels of the quantile forecasts, empty for point forecasts
    "window": "count",          # 0 is None
    "cap": "count",             # 1 is cap="max_score"
    "gammas": "millis",         # one step size, or one per expert of DtACI
    "interval": "count",        # DtACI
    "rho": "milli",             # NexCP
    "grid_size": "count",       # EnbPI and SPCI: splits of the miss rate. BCI: candidate thresholds
    "lags": "count",            # SPCI, as in the next six
    "min_train": "count",
    "trees": "count",
    "depth": "count",           # 0 is None
    "min_leaf": "count",
    "seed": "count",            # for the stand-in only
    "draws": "counts",          # rows of each tree `[trees, P]`, for P = min_train, ..., window - lags. Empty: every row once
    "lr": "milli",              # ConformalPID and QuantileTracker
    "start": "real",            # QuantileTracker
    "ki": "milli",              # ConformalPID, as in the next nine
    "c_sat": "milli",
    "rolling_scale": "count",   # 1 is seed_scale="rolling"
    "empirical_start": "count",  # 1 is warm_start="empirical"
    "scorecaster": "count",     # an index of SCORECASTERS
    "scorecaster_size": "count",  # season_length or window_size
    "slope_limit": "milli",     # AR1
    "scorecast_window": "count",
    "scorecast_min_history": "count",
    "pending": "count",         # 1 is pending_seed=True
    "loss": "count",            # RiskControl and OnlineRiskControl: 0 Miss, 1 ExponentialShortfall, 2 LinearShortfall
    "loss_size": "milli",       # its rate or its scale
    "grid": "reals",            # RiskControl: [G] or [N, G] thresholds, pairs for Asymmetric
    "grid_rows": "count",       # 0 for [G], N for [N, G]
    "groups": "counts",         # [N], pools of RollingSplit, KMSplit, KMACI, OnlineRiskControl and BCI, empty without
    "weights": "millis",        # [N], empty is None. RollingSplit has none
    "node_state": "count",      # 1 keeps the state per node, 0 per pool
    "scale": "count",           # 0 UnitScale, 1 ForecastScale, 2 ResidualScale
    "power": "milli",           # ForecastScale
    "floor": "milli",           # ForecastScale and ResidualScale
    "scale_window": "count",    # ResidualScale, 0 is None
    "as_observed": "count",     # 1 counts censored scores as observed
    "target_risk": "milli",     # OnlineRiskControl, 0 is None
    "lookahead": "count",       # BCI horizon, as in the next three
    "lambda_init": "milli",
    "lambda_max": "milli",
    "cost_weight": "millis",    # one for all nodes, or [N]
}
KINDS = {
    "replay": {
        "periods": "count",
        "starts": "counts",         # [N], first period of each node
        "lengths": "counts",        # [N]
        "data": "reals",            # the nodes one after another
        "censored": "counts",       # as data, 1 where the value is a lower limit. Empty without flags
        "origins": "counts",        # [O]
        "horizon": "count",
        "points": "reals",          # [N, H, O] or [N, H, O, Q], NaN without a forecast. Quantiles can cross
        "columns": "count",         # C of Span, 0 is Step
        "first": "counts",          # [N], Span
        "last": "counts",           # [N], Span
        "errors": "reals",          # [N, H, K], the seed, empty without one
        "error_origins": "counts",  # [K]
        **SETTINGS,
    },
    "steps": {
        "points": "reals",          # [N, C, O] or [N, C, O, Q]
        "columns": "count",         # C
        "delays": "counts",         # [N, C], periods from an origin to the end of its target
        "origins": "counts",        # [O]
        "errors": "reals",          # [N, C, K], scores of the seed
        "error_flags": "counts",    # [N, C, K], 1 where one is censored
        "error_origins": "counts",  # [K]
        "event_steps": "counts",    # [E], never decreasing
        "event_origins": "counts",  # [E], position in origins of the target that gets its scores
        "event_columns": "counts",  # [E]
        "event_scores": "reals",    # [E, N], NaN without one
        "event_flags": "counts",    # [E, N], 1 where one is censored
        **SETTINGS,
    },
    "pinball": {"tau": "milli", "truth": "reals", "bound": "reals"},
}
REFUSALS = ("NexCP level must be strictly below rho", "cannot use seed scores", "can never give a finite bound")


def score(c: dict) -> Score:
    match SCORES[c["score"]]:
        case "UpperQuantiles":
            return UpperQuantiles(c["quantiles"])
        case "NestedQuantiles":
            return NestedQuantiles(c["quantiles"])
        case name:
            return {"Signed": Signed, "Absolute": Absolute, "Asymmetric": Asymmetric, "CQR": CQR}[name]()


def scorecaster(c: dict):
    match SCORECASTERS[c["scorecaster"]]:
        case "none":
            return None
        case "SeasonalNaive":
            return SeasonalNaive(c["scorecaster_size"])
        case "WindowAverage":
            return WindowAverage(c["scorecaster_size"])
        case _:
            return AR1(c["slope_limit"])


def calibrator(c: dict) -> Calibrator:
    form, window, gamma = score(c), c["window"] or None, float(c["gammas"][0]) if len(c["gammas"]) else 0.0
    cap = ("infinite", "max_score")[c["cap"]]
    censoring = ("km", "as_observed")[c["as_observed"]]
    scale = (UnitScale(), ForecastScale(c["power"], c["floor"] or 1.0), ResidualScale(c["scale_window"] or None, c["floor"] or 1.0))[c["scale"]]
    groups = c["groups"] if len(c["groups"]) else None
    pool = None if groups is None else Pool(groups, c["weights"] if len(c["weights"]) else None, "node" if c["node_state"] else "pool")
    loss = (Miss(), ExponentialShortfall(c["loss_size"] or 1.0), LinearShortfall(c["loss_size"] or 1.0))[c["loss"]]
    match METHODS[c["method"]]:
        case "RollingSplit":
            return RollingSplit(window, form, groups)
        case "NexCP":
            return NexCP(c["rho"], window, form)
        case "EnbPI":
            return EnbPI(window, c["grid_size"], form)
        case "SPCI":
            return SPCI(window, c["lags"], min_train_samples=c["min_train"], beta_grid_size=c["grid_size"], n_estimators=c["trees"],
                        max_depth=c["depth"] or None, min_samples_leaf=c["min_leaf"], bootstrap=len(c["draws"]) > 0, random_state=c["seed"], score=form)
        case "ACI":
            return ACI(gamma, window, form, cap)
        case "DtACI":
            return DtACI(c["gammas"], c["interval"], window, form, cap)
        case "ConformalPID":
            return ConformalPID(c["lr"], c["ki"], c["c_sat"], window, form, seed_scale=("fixed", "rolling")[c["rolling_scale"]],
                                warm_start=("conformal", "empirical")[c["empirical_start"]], scorecaster=scorecaster(c),
                                scorecast_window=c["scorecast_window"], scorecast_min_history=c["scorecast_min_history"])
        case "QuantileTracker":
            return QuantileTracker(c["lr"], c["start"], form)
        case "RiskControl":
            shape = ([c["grid_rows"]] if c["grid_rows"] else []) + [-1, *form.threshold_shape]
            return RiskControl(loss, c["grid"].reshape(shape), form)
        case "KMSplit":
            return KMSplit(window, form, scale=scale, pool=pool, cap=cap)
        case "KMACI":
            return KMACI(gamma, window, form, scale=scale, pool=pool, censoring=censoring, cap=cap)
        case "OnlineRiskControl":
            return OnlineRiskControl(loss, gamma, window, form, target_risk=c["target_risk"] or None, scale=scale, pool=pool, censoring=censoring)
        case _:
            weight = c["cost_weight"]
            return BCI(gamma, horizon=c["lookahead"], grid_size=c["grid_size"], lambda_init=c["lambda_init"], lambda_max=c["lambda_max"], window=window,
                       score=form, scale=scale, pool=pool, censoring=censoring, cost_weight=float(weight[0]) if len(weight) == 1 else weight)


def claim(g: GuaranteeDescriptor) -> np.ndarray:
    return np.array([g.regime == "long_run_average", g.delay_aware, g.guarantee_holds, g.capped_fraction, g.target_quantity == "observed_series",
                     g.metric == "expected_risk", g.scope == "pool", g.censoring_aware], float)


def forecasts(points: np.ndarray, quantiles: np.ndarray, dates) -> PointForecasts | QuantileForecasts:
    """Forecasts of points `[N, H, O]`, or of quantiles `[N, H, O, Q]`."""
    label = names(len(points))
    return QuantileForecasts(points, label, dates, quantiles) if len(quantiles) else PointForecasts(points, label, dates)


def replayed(c: dict, method: Calibrator | None = None) -> dict[str, np.ndarray]:
    n, horizon, dates = len(c["starts"]), c["horizon"], calendar(c["periods"])
    points = c["points"].reshape(n, horizon, len(c["origins"]), *score(c).input_shape)
    seed = FitResiduals(c["errors"].reshape(n, horizon, -1), names(n), dates[c["error_origins"]]) if len(c["errors"]) else None
    r = replay(forecasts(points, c["quantiles"], dates[c["origins"]]), panel(c), level=c["levels"], calibrator=method or calibrator(c), seed=seed,
               target=Span(c["first"], c["last"], c["columns"]) if c["columns"] else Step(), pending_seed=bool(c["pending"]))
    return {"point": r.point, "truth": r.truth, "score": r.score, "censored": r.censored, "threshold": r.threshold, "lower": r.lower,
            "upper": r.upper, "claim": claim(r.guarantee)}


def stepped(c: dict) -> dict[str, np.ndarray]:
    n, columns, count = len(c["levels"]), c["columns"], len(c["origins"])
    seeded = len(c["errors"]) > 0
    stepper = calibrator(c).stepper(
        c["points"].reshape(n, columns, count, *score(c).input_shape), lags=c["delays"].reshape(n, columns), levels=c["levels"], origin_idx=c["origins"],
        quantiles=c["quantiles"] if len(c["quantiles"]) else None, seed=c["errors"].reshape(n, columns, -1) if seeded else None,
        seed_censored=c["error_flags"].reshape(n, columns, -1) > 0 if seeded else None, seed_origins=c["error_origins"] if seeded else None,
        pending_seed=bool(c["pending"]))
    scores, flags = c["event_scores"].reshape(-1, n), c["event_flags"].reshape(-1, n) > 0
    for o in range(count):
        for e in np.flatnonzero(c["event_steps"] == o):
            stepper.record(int(c["event_origins"][e]), scores[e], flags[e], col=int(c["event_columns"][e]))
        stepper.step(o)
    threshold, guarantee = stepper.finish()
    return {"threshold": threshold, "claim": claim(guarantee)}


def answer(kind: str, case: dict) -> dict[str, np.ndarray]:
    if kind == "pinball":
        truth, bound, tau = case["truth"], case["bound"], case["tau"]
        return {"loss": pinball(truth, bound, tau), "mean": np.array([pinball_loss(truth, bound, tau)])}
    try:
        return {"replay": replayed, "steps": stepped}[kind](case)
    except ValueError as error:
        if any(reason in str(error) for reason in REFUSALS):
            return {}
        raise


if __name__ == "__main__":
    stand_in(KINDS, answer)
