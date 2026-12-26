"""The cases of `cases.inventory`, and the answers of calibre to them.

    python inventory_cases.py INPUT OUTPUT

This stand-in takes the arguments of the Blood program. The format is that of `model_cases.py`, and the fields
are those of `KINDS`, in order. B series, T settled periods, O origins, H steps, C target columns, L lead time.

- `rollout`: `rollout` with a `PolicyStepper`. The answer is the critical ratio, the first step, the last step and the number
  of columns of the target of the policy, then the outcome.
- `closed`: `rollout_closed_loop`. The answer is the outcome, then the truth, the score, the censoring flags, the threshold,
  the lower and upper bounds, and the claim of `conformal_cases.py`.
- `timeline`: `Timeline`, or `Timeline.ending_at`. The answer is the first position and the length of `calibration`, `decisions`,
  `origins`, `settlements`, `settled` and `scored`, then `fit_cutoff` and `data_limit`. It is empty when calibre refuses.
- `interval`: `bootstrap_ci`. The answer is the six fields of `Interval`. Only this kind draws random numbers, and `draws` holds
  them: calibre draws them from `seed`, which only the stand-in reads.
- `vn2`: the core from the sales to the cost, see `vn2`. The answer is the model of each node, then at the decisions the
  coherent points `[N, H, orders]` and the upper bounds `[B, orders]`, then the outcome.

The outcome of a rollout is the orders and the capped flags `[B, T]`, then the arrivals, the sales, the lost sales, the stock,
the holding cost and the shortage cost `[B, T]`, the last stock `[B]` and transit `[B, L]`, then the capped fraction, the
holding, shortage and total cost, and the cost from `start_step`.
"""

import numpy as np
import pandas as pd

from calibre import (BootstrapConfig, FitResiduals, FrozenBestPerStratum, Hierarchy, InventoryState, MinTShrink, OrderUpTo, PolicyStepper,
                     ProjectedOrderUpTo, RolloutResult, RolloutStep, Timeline, WindowAverage, bootstrap_ci, critical_ratio, iter_rollout, replay,
                     residual_window, rolling_forecasts, rollout, rollout_closed_loop)
from case_check import calendar, names, panel, stand_in
from conformal_cases import REFUSALS as CONFORMAL_REFUSALS, SETTINGS, calibrator, claim, forecasts, score

POLICIES = ("OrderUpTo", "ProjectedOrderUpTo")
STATISTICS = ("mean", "sum", "rmse")
UNITS = ("series", "group", "time")

STOCK = {
    "on_hand": "reals",         # [B]
    "in_transit": "reals",      # [B, L]
    "lead_time": "count",       # L
    "holding": "milli",
    "shortage": "milli",
    "start_step": "count",      # argument of cost_from
    "order_steps": "count",     # periods that order, from the first one. `rollout` accepts more than T
}
POLICY = {
    "policy": "count",          # an index of POLICIES
    "review": "count",
    "max_order": "reals",       # empty is None, one value for all series, or [B]
    "round_orders": "count",
    "lookahead_steps": "count",
}
KINDS = {
    "rollout": {
        **STOCK,
        **POLICY,
        "demand": "reals",          # [B, T]
        "columns": "count",         # C
        "points": "reals",          # [B, C, O]
        "bounds": "reals",          # [B, C, O], can be infinite or NaN
        "step_points": "reals",     # [B, H, O], empty is None
    },
    "closed": {
        **STOCK,
        **POLICY,
        "demand": "reals",          # [B, T]
        "horizon": "count",
        "points": "reals",          # [B, H, O] or [B, H, O, Q]
        "origin": "count",          # period of the first origin, the others follow
        "errors": "reals",          # [B, H, K], the seed, empty without one
        "error_origins": "counts",  # [K]
        **SETTINGS,
    },
    "timeline": {
        "periods": "count",
        "ending": "count",          # 1 is ending_at, with at as the cutoff. 0 has at as the first order
        "at": "count",
        "orders": "count",
        "lead_time": "count",
        "calibration_origins": "count",
        "horizon": "count",
        "review": "count",
    },
    "interval": {
        "values": "reals",          # [rows, columns]
        "columns": "count",         # 0 for a vector
        "baseline": "reals",        # as values, empty is None
        "relative": "count",
        "statistic": "count",       # an index of STATISTICS
        "unit": "count",            # an index of UNITS
        "groups": "counts",         # [rows], for the group unit only
        "level": "milli",
        "block_size": "count",
        "n_boot": "count",
        "seed": "count",            # for the stand-in only
        "draws": "counts",          # [n_boot, blocks], positions of units, or first periods of blocks
    },
    "vn2": {
        "periods": "count",
        "starts": "counts",         # [B]
        "lengths": "counts",        # [B]
        "data": "reals",            # sales of the series one after another
        "attributes": "counts",     # [A, B], one level each. Value v has the text of 100000 + v, so text and number sort alike
        "windows": "counts",        # window_size of each WindowAverage
        "validation_end": "count",  # position of a period
        "validation_window": "count",
        "first_order": "count",     # position of a period
        "orders": "count",
        "calibration_origins": "count",
        "horizon": "count",
        **STOCK,
        **POLICY,
        **SETTINGS,                 # levels is empty: the level is the critical ratio
    },
}
REFUSALS = ("review must be 1", "first_order needs at least one", "a decision falls after", "periods before cutoff are too few",
            "must be an integer of at least")


def state(c: dict) -> InventoryState:
    return InventoryState(c["on_hand"], c["in_transit"].reshape(len(c["on_hand"]), c["lead_time"]))


def policy(c: dict) -> OrderUpTo | ProjectedOrderUpTo:
    most = c["max_order"]
    return (OrderUpTo, ProjectedOrderUpTo)[c["policy"]](
        c["lead_time"], c["review"], None if not len(most) else float(most[0]) if len(most) == 1 else most, bool(c["round_orders"]), c["lookahead_steps"])


def outcome(result: RolloutResult, steps: list[RolloutStep] | None, start_step: int) -> dict[str, np.ndarray]:
    """The arrays of a rollout. The capped flags of each order are in its `steps`, which a closed loop does not give."""
    arrays = {"orders": result.orders}
    if steps is not None:
        arrays["capped"] = np.stack([step.order.capped_mask for step in steps], axis=1)
    for name in ("arrivals", "sales", "missed", "end_inventory", "holding_cost", "shortage_cost"):
        arrays[name] = np.stack([getattr(settled, name) for settled in result.settlements], axis=1)
    return arrays | {"on_hand": result.final_state.on_hand, "in_transit": result.final_state.in_transit, "totals": np.array(
        [result.capped_fraction, result.holding_cost, result.shortage_cost, result.total_cost, result.cost_from(start_step)])}


def rolled(c: dict, points: np.ndarray, bounds: np.ndarray, step_points: np.ndarray | None, demand: np.ndarray) -> dict[str, np.ndarray]:
    stepper, settings = PolicyStepper(policy(c), points, bounds, step_points), dict(holding=c["holding"], shortage=c["shortage"], order_steps=c["order_steps"])
    return outcome(rollout(state(c), demand, stepper, **settings), list(iter_rollout(state(c), demand, stepper, **settings)), c["start_step"])


def opened(c: dict) -> dict[str, np.ndarray]:
    count, columns = len(c["on_hand"]), c["columns"]
    points, bounds = (c[name].reshape(count, columns, -1) for name in ("points", "bounds"))
    steps = c["step_points"].reshape(count, -1, points.shape[2]) if len(c["step_points"]) else None
    target = policy(c).target
    return {"ratio": critical_ratio(c["holding"], c["shortage"]), "target": np.array([target.first, target.last, target.steps])} | rolled(
        c, points, bounds, steps, c["demand"].reshape(count, -1))


def closed(c: dict) -> dict[str, np.ndarray]:
    count, horizon = len(c["on_hand"]), c["horizon"]
    points = c["points"].reshape(count, horizon, -1, *score(c).input_shape)
    dates = calendar(c["origin"] + points.shape[2])
    seed = FitResiduals(c["errors"].reshape(count, horizon, -1), names(count), dates[c["error_origins"]]) if len(c["errors"]) else None
    r = rollout_closed_loop(state(c), forecasts(points, c["quantiles"], dates[c["origin"]:]), c["demand"].reshape(count, -1), policy(c), calibrator(c),
                            level=c["levels"], holding=c["holding"], shortage=c["shortage"], seed=seed, order_steps=c["order_steps"])
    p = r.replay
    return outcome(r.rollout, None, c["start_step"]) | {"truth": p.truth, "score": p.score, "censored": p.censored, "threshold": p.threshold,
                                                        "lower": p.lower, "upper": p.upper, "claim": claim(p.guarantee)}


def timeline(c: dict) -> dict[str, np.ndarray]:
    dates = calendar(c["periods"])
    settings = {name: c[name] for name in ("orders", "lead_time", "calibration_origins", "horizon", "review")}
    try:
        line = (Timeline.ending_at if c["ending"] else Timeline)(dates, dates[c["at"]].date(), **settings)
    except ValueError as error:
        if any(reason in str(error) for reason in REFUSALS):
            return {}
        raise
    ranges = [getattr(line, name) for name in ("calibration", "decisions", "origins", "settlements", "settled", "scored")]
    return {"ranges": np.array([[span.start, len(span)] for span in ranges]), "limits": np.array([line.fit_cutoff, line.data_limit])}


def interval(c: dict) -> dict[str, np.ndarray]:
    shape = (-1, c["columns"]) if c["columns"] else -1
    config = BootstrapConfig(c["n_boot"], c["level"], c["seed"], UNITS[c["unit"]], c["block_size"])
    r = bootstrap_ci(c["values"].reshape(shape), statistic=STATISTICS[c["statistic"]], config=config, relative=bool(c["relative"]),
                     baseline=c["baseline"].reshape(shape) if len(c["baseline"]) else None, groups=c["groups"] if len(c["groups"]) else None)
    return {"interval": np.array([r.estimate, r.lower, r.upper]), "counts": np.array([r.n, r.n_units, r.n_draws])}


def vn2(c: dict) -> dict[str, np.ndarray]:
    """Window averages of every node, one of them for each level, MinT, the bounds of `replay`, then the orders."""
    bottoms, rule = panel(c), policy(c)
    dates = bottoms.periods
    line = Timeline(dates, dates[c["first_order"]].date(), c["orders"], c["lead_time"], c["calibration_origins"], c["horizon"], c["review"])
    bottoms = bottoms.head(line.data_limit)
    table = pd.DataFrame({f"a{i}": [f"v{100000 + v}" for v in values] for i, values in enumerate(c["attributes"].reshape(-1, bottoms.n_series))},
                         index=bottoms.series)
    tree = Hierarchy.from_attributes(table)
    truth = tree.aggregate(bottoms)
    raw = rolling_forecasts(truth, [WindowAverage(int(size)) for size in c["windows"]], dates[line.origins], line.horizon)
    choice = FrozenBestPerStratum(dates[c["validation_end"]].date(), c["validation_window"])
    mixed = choice.combine(raw, truth, strata=tree.level)
    residuals = residual_window(mixed, truth, dates[choice.fit_origins(dates, line.calibration)])
    nodes = MinTShrink().reconcile(mixed, tree, residuals=residuals)
    level = float(critical_ratio(c["holding"], c["shortage"]))
    bounds = replay(nodes, truth, target=rule.target, level=level, calibrator=calibrator(c))
    count, last = tree.n_bottom, line.orders
    at = {"points": bounds.point[:count, :, -last:], "bounds": bounds.upper[:count, :, -last:], "step_points": nodes.points[:count, :, -last:]}
    demand = bottoms.to_dense(fill=0.0)[0][:, line.settled]
    return {"selected": choice.select_models(raw, truth, tree.level), "coherent": nodes.points[:, :, -last:], "upper": at["bounds"][:, 0]} | rolled(
        c, demand=demand, **at)


def answer(kind: str, case: dict) -> dict[str, np.ndarray]:
    try:
        return {"rollout": opened, "closed": closed, "timeline": timeline, "interval": interval, "vn2": vn2}[kind](case)
    except ValueError as error:
        if any(reason in str(error) for reason in CONFORMAL_REFUSALS):
            return {}
        raise


if __name__ == "__main__":
    stand_in(KINDS, answer)
