"""Compare the rest of the conformal calibrators of the Blood core with calibre on random cases.

    python fuzz_conformal.py PROGRAM [CASES] [SEED]

PROGRAM is `cases.conformal`, or `"python conformal_cases.py"` to check this file. `conformal_cases.py` gives the format.

- Most values match to 32 bits: a threshold is a known score, a point of a grid, or a short sum.
- The thresholds and the bounds of `ConformalPID`, of the Kaplan-Meier methods and of `BCI` match to 1e-5: they hold
  sums over the scores, where two orders are both right. So do the scores and the bounds on a curve of quantiles, which
  often fall half way between two float32 values.
- `SPCI` reads its draws from the case. scikit-learn breaks a tie between two lags with a draw that it does not show.

A case where only rounding or that hidden draw breaks a tie has two right answers, so it is drawn again: see `stable`.
With a rounding error in every sum of calibre, one that `stable` does not try, 2 cases of the 48,000 that are left still
change. A forest that reads only the case gives the bounds of `SPCI` on 2,000 of 2,000 cases.
"""

import sys
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial, partialmethod

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from calibre import SPCI
from calibre.conformal import rank, scores
from calibre.conformal.calibrators import bci, dtaci, km, pid, spci
from case_check import EXACT, SUM, Answer, as_read, judge, misses, some
from conformal_cases import KINDS, METHODS, SCORECASTERS, SCORES, SETTINGS, answer, calibrator, replayed

warnings.filterwarnings("ignore")

SUMMED = ("ConformalPID", "KMSplit", "KMACI", "OnlineRiskControl", "BCI")
BATCH = ("NexCP", "EnbPI", "SPCI", "RiskControl")
"""Methods without a stepper."""
WIDE = ("RollingSplit", "NexCP", "ACI", "DtACI")
"""Methods that also get more nodes than the 64 levels where calibre changes how it ranks."""
DRIFT = 0.56
"""The only level in thousandths that needs the rounding guard of that ranking on these cases: 0.56 * 25 is above 14 in float64."""
LEVELS = (0.5, 0.6, 0.75, 0.8, 0.9, 0.95, 0.99)
BLANK = {name: [] if form.endswith("s") else 0 for name, form in SETTINGS.items()}


def on_curve(c: dict) -> bool:
    return SCORES[c["score"]] in ("UpperQuantiles", "NestedQuantiles")


def hidden_tie(x: np.ndarray, y: np.ndarray, weight: np.ndarray, context: np.ndarray, depth: int, least: int) -> bool:
    """Does another split, or no split, tie with the best one on the way of `context` down a tree, and leave it with other rows?"""
    inside = np.ones(len(y), bool)
    for _ in range(depth):
        rows, gains, sides = np.flatnonzero(inside & (weight > 0)), [], []
        if np.ptp(y[rows]) == 0:
            return False
        for lag in range(x.shape[1]):
            order = rows[np.argsort(x[rows, lag], kind="stable")]
            value, mass, total = x[order, lag], np.cumsum(weight[order]), np.cumsum((weight * y)[order])
            for i in range(least - 1, len(rows) - least):
                if value[i + 1] > value[i] + np.float32(1e-7):
                    cut = value[i] / 2.0 + value[i + 1] / 2.0
                    gains.append(total[i] ** 2 / mass[i] + (total[-1] - total[i]) ** 2 / (mass[-1] - mass[i]))
                    sides.append(inside & ((x[:, lag] <= cut) == (context[lag] <= cut)))
        if not gains:
            return False
        gains.append(total[-1] ** 2 / mass[-1])  # scikit-learn can stop at a split that gains nothing
        sides.append(inside)
        near = [side for gain, side in zip(gains, sides, strict=True) if gain >= max(gains) - 1e-9 * max(max(gains), 1.0)]
        if any((side != near[0]).any() for side in near):
            return True
        inside = near[0]
    return False


class Traced(SPCI):
    """`plain`, with NaN for a bound that depends on how a tree breaks a tie."""

    def __init__(self, plain: SPCI) -> None:
        self.__dict__ = plain.__dict__

    def _interval(self, features, targets, context, level):
        rows = [np.arange(len(targets))]
        if self.bootstrap:
            rows = RandomForestRegressor(self.n_estimators, max_depth=1, random_state=self.random_state).fit(features, targets).estimators_samples_
        x, at = features.astype(np.float32), context.astype(np.float32)
        weights = [np.bincount(drawn, minlength=len(targets)).astype(float) for drawn in rows]
        if any(hidden_tie(x, targets, weight, at, self.max_depth or len(targets), self.min_samples_leaf) for weight in weights):
            return np.full(2, np.nan, np.float32)
        return super()._interval(features, targets, context, level)


def nudge(values: np.ndarray, shake: int) -> np.ndarray:
    """Move values by a rounding error, equal values in the same way. `shake` picks the sides."""
    values = np.asarray(values, float) + 0.0
    side = np.frombuffer(values.tobytes(), np.uint64) * np.uint64(0x9E3779B97F4A7C15) >> np.uint64(63 - 3 * shake) & np.uint64(1)
    return values * (1 + 4e-16 * (side.reshape(values.shape) - 0.5))


def nudged(plain: Callable, shake: int, *args) -> np.ndarray:
    return nudge(plain(*args), shake)


def nudged_curve(plain: Callable, shake: int, knots: np.ndarray, *args) -> np.ndarray:
    value, size = plain(knots, *args), 4 * np.abs(knots).max(axis=-1)
    return np.where((value[..., None] == knots).any(axis=-1), value, value + (nudge(size, shake) - size))  # a knot is exact


def nudged_pool(plain: Callable, shake: int, data, *args) -> np.ndarray:
    return nudged(plain, shake, data, *args) if data.n_states < len(data.weights) else plain(data, *args)


def nudged_weights(plain: Callable, shake: int, values: np.ndarray, weights: np.ndarray, levels: np.ndarray) -> np.ndarray:
    return plain(values, nudge(weights, shake), levels)


def nudged_interval(plain: Callable, shake: int, values: np.ndarray, weights: np.ndarray, *args) -> np.ndarray:
    held = weights[weights > 0]
    alike = np.allclose(held, held[0], rtol=1e-9, atol=0)  # calibre counts the scores when all weigh the same
    return plain(values, np.where(weights > 0, held[0], 0.0) if alike else nudge(weights, shake), *args)


GRIDS = (lambda i, last, miss: i * miss / last, lambda i, last, miss: i * (miss / last), lambda i, last, miss: i / last * miss,
         lambda i, last, miss: miss - (last - i) * miss / last, lambda i, last, miss: miss - (last - i) / last * miss,
         lambda i, last, miss: np.cumsum((i > 0) * (miss / last), axis=0))
"""Other ways to write split `i` of 0 to `last` of the miss rate `miss`. A split that every way gives exactly does not move."""


def another_grid(plain: Callable, shake: int, ordered: np.ndarray, counts: np.ndarray, levels: np.ndarray, size: int, cumulative=None) -> np.ndarray:
    """The shortest interval of `plain`, with a grid of `GRIDS`."""
    below = GRIDS[shake](np.arange(size)[:, None], size - 1, 1 - levels)
    shares = np.clip([below, levels + below], 0, 1)
    ranks = np.ceil(counts * shares).astype(int) - 1 if cumulative is None else np.searchsorted(cumulative, shares)
    rows = np.arange(len(counts))
    lower, upper = ordered[rows, np.clip(ranks, 0, counts - 1)]
    best = np.argmin(upper - lower, axis=0)
    return np.stack([lower[best, rows], upper[best, rows]], axis=-1).astype(np.float32)


def nudged_method(self, plain: Callable, shake: int, *args) -> np.ndarray:
    return nudged(plain, shake, self, *args)


SUMS = ((scores, "_curve", nudged_curve), (rank, "_weighted_quantile", nudged_weights), (km, "state_mean", nudged_pool), (bci, "state_mean", nudged_pool),
        (bci, "_bellman", nudged), (pid, "_seed_scale", nudged), (pid, "_forecast_scores", nudged), (pid.ConformalPID, "_integrator", nudged_method),
        (dtaci.DtACI, "_target_level", nudged_method), (spci, "weighted_interval", nudged_interval),
        (rank, "_shortest_interval", another_grid))
"""The functions of calibre whose sums or grids another program can round in another way."""


@contextmanager
def another_rounding(sums: tuple, shake: int):
    """Calibre as if `sums`, in the form of `SUMS`, ran in another order."""
    kept = [getattr(owner, name) for owner, name, _ in sums]
    try:
        for (owner, name, change), plain in zip(sums, kept, strict=True):
            setattr(owner, name, (partialmethod if isinstance(owner, type) else partial)(change, plain, shake))
        yield
    finally:
        for (owner, name, _), plain in zip(sums, kept, strict=True):
            setattr(owner, name, plain)


def unmoved(kind: str, c: dict, answer: Answer, tolerance: Callable[[str, dict, str], float], sums: tuple, shakes: int = 6) -> bool:
    """False when another rounding of `sums` moves a value."""
    want = answer(kind, c)
    if len(c.get("groups", ())):
        c = c | {"weights": (c["weights"] if len(c["weights"]) else np.ones(len(c["groups"]))) * 1.1}  # the same law
    for shake in range(shakes):
        with another_rounding(sums, shake):
            other = answer(kind, c)
        if any(misses(other[name], array, tolerance(kind, c, name)).any() for name, array in want.items()):
            return False
    return True


def stable(kind: str, c: dict, answer: Answer, tolerance: Callable[[str, dict, str], float]) -> bool:
    """False when another rounding, or a draw that scikit-learn hides, moves a value."""
    method = METHODS[c["method"]]
    if method == "SPCI" and np.isnan(replayed(c, Traced(calibrator(c)))["threshold"]).any():
        return False
    if method not in (*SUMMED, "NexCP", "EnbPI", "SPCI", "DtACI") and not on_curve(c):
        return True
    return unmoved(kind, c, answer, tolerance, SUMS)


def tree_rows(seed: int, trees: int, first: int, last: int) -> np.ndarray:
    """Rows that scikit-learn draws for each tree of a forest of `seed`, for each size of the training set."""
    forest = RandomForestRegressor(n_estimators=trees, max_depth=1, random_state=seed).fit(np.zeros((2, 1)), np.zeros(2))
    states = [tree.random_state for tree in forest.estimators_]
    return np.concatenate([np.random.RandomState(state).randint(0, size, size) for size in range(first, last + 1) for state in states])


def draw_score(rng: np.random.Generator, method: str) -> str:
    allowed = {
        "EnbPI": ("Asymmetric",), "SPCI": ("Asymmetric",), "KMSplit": ("Signed", "UpperQuantiles"), "KMACI": ("Signed", "UpperQuantiles"),
        "OnlineRiskControl": ("Signed", "UpperQuantiles"),
    }.get(method, SCORES if method in ("RollingSplit", "NexCP", "QuantileTracker", "RiskControl") else tuple(s for s in SCORES if s != "Asymmetric"))
    return str(rng.choice(allowed))


def draw_settings(rng: np.random.Generator, method: str, n: int, whole: bool) -> dict:
    """Settings of `method` for `n` nodes. `whole` gives thresholds that tie with whole scores."""
    form = draw_score(rng, method)
    levels = rng.choice(LEVELS, n) if n < 64 else rng.choice(np.arange(500, 990), n, replace=False) / 1000
    window = int(rng.choice([0, 1, 4, 12, 52]))
    if n > 64:
        levels[: n - 65] = DRIFT  # at least 65 levels are left
        window = some(rng, 0, 24, 24, 24)  # the test point is the 25th score
    curve = on_curve({"score": SCORES.index(form)})
    c = BLANK | dict(method=METHODS.index(method), score=SCORES.index(form), levels=levels, window=window,
                     cap=int(rng.random() < 0.4), gammas=[rng.choice([0.01, 0.05, 0.3, 2.0])], scale=0 if curve else int(rng.integers(3)))
    if form == "CQR" or curve:
        c["quantiles"] = np.sort(rng.choice(np.arange(1, 20), 2 if form == "CQR" else int(rng.integers(2, 6)), replace=False)) * 0.05
    # A pool ranks its own levels only, which are too few for the second ranking.
    if method in ("RollingSplit", "KMSplit", "KMACI", "OnlineRiskControl", "BCI") and n < 64 and rng.random() < 0.5:
        c |= dict(groups=rng.integers(0, 3, n), node_state=int(rng.random() < 0.5))
        c["weights"] = rng.choice([0.5, 1.0, 3.0], n) if method != "RollingSplit" and rng.random() < 0.8 else []
    if method in ("KMSplit", "KMACI", "OnlineRiskControl", "BCI"):
        c |= dict(power=rng.choice([0.0, 0.5, 0.65, 1.0]), floor=rng.choice([0.1, 1.0]), scale_window=int(rng.choice([0, 3, 10])),
                  as_observed=int(method != "KMSplit" and rng.random() < 0.4))
    match method:
        case "NexCP":
            if rng.random() < 0.5:  # a low level leaves room for a rho that forgets fast
                c["levels"] = levels = np.minimum(levels, rng.choice(LEVELS[:3], n))
            tail = levels.max() if form != "Asymmetric" else (1 + levels.max()) / 2
            above = [rho for rho in (0.7, 0.9, 0.97, 0.99, 0.999, 1.0) if rho > tail]
            # calibre refuses a rho below the highest level, or equal to it
            c["rho"] = rng.choice([*above, 1.0, 1.0]) if rng.random() < 0.8 else some(rng, 0.4, tail, tail)
        case "EnbPI":
            c |= dict(window=int(rng.integers(1, 31)), grid_size=int(rng.integers(2, 22)))
        case "SPCI":
            lags, least, trees, seed = int(rng.integers(1, 4)), int(rng.integers(2, 11)), int(rng.integers(1, 7)), int(rng.integers(2**31))
            window = lags + least + int(rng.integers(0, 31))
            c |= dict(window=window, lags=lags, min_train=least, trees=trees, seed=seed, depth=int(rng.choice([0, 0, 0, 1, 2, 4])),
                      min_leaf=int(rng.choice([1, 1, 1, 2, 4])),
                      grid_size=int(rng.integers(2, 22)), draws=tree_rows(seed, trees, least, window - lags) if rng.random() < 0.7 else [])
        case "DtACI":
            c |= dict(interval=int(rng.choice([2, 10, 100])), gammas=rng.choice([0.001, 0.008, 0.05, 0.128, 0.5], int(rng.integers(1, 6)), replace=False)
                      if rng.random() < 0.6 else 0.001 * 2.0 ** np.arange(8))
        case "ConformalPID":
            helper = SCORECASTERS[int(rng.integers(4))]
            size = int(rng.integers(1, 5))
            c |= dict(lr=rng.choice([0.0, 0.05, 0.3]), ki=rng.choice([0.0, 0.5, 2.0]), c_sat=rng.choice([0.05, 0.3, 5.0]), rolling_scale=int(rng.random() < 0.4),
                      empirical_start=int(rng.random() < 0.4), scorecaster=SCORECASTERS.index(helper), scorecaster_size=size, slope_limit=rng.choice([0.5, 0.99]),
                      scorecast_window=int(rng.choice([1, 5, 64])), scorecast_min_history=max(int(rng.integers(1, 7)), 3 if helper == "AR1" else size))
        case "QuantileTracker":
            c |= dict(lr=rng.choice([0.05, 0.5, 1.0]), start=rng.choice([0.0, 1.0, -2.5]))
        case "RiskControl" | "OnlineRiskControl":
            c |= dict(loss=0 if method == "OnlineRiskControl" and curve else int(rng.integers(3)), loss_size=rng.choice([0.2, 1.0, 4.0]),
                      target_risk=rng.choice([0.0, 0.05, 0.3]) if method == "OnlineRiskControl" else 0)
            if method == "RiskControl":
                rows, size = int(rng.random() < 0.5) * n, int(rng.integers(1, 12))
                steps = rng.integers(1, 4, (max(rows, 1), size)) if whole or curve else rng.gamma(1.0, 2.0, (max(rows, 1), size)) + 0.01
                grid = np.cumsum(steps, axis=1) - (0 if curve else 5)
                if curve:
                    grid = grid / 34
                c |= dict(grid_rows=rows, grid=np.stack([-grid - rng.integers(0, 3), grid], axis=-1) if form == "Asymmetric" else grid)
        case "BCI":
            most = float(rng.choice([2.0, 20.0]))
            c |= dict(lookahead=int(rng.integers(1, 5)), grid_size=int(rng.integers(5, 42)), lambda_init=round(rng.uniform(0, most), 3), lambda_max=most,
                      cost_weight=rng.choice([0.5, 1.0, 2.0], n if rng.random() < 0.6 else 1),
                      as_observed=c["as_observed"] if form in ("Signed", "UpperQuantiles") else 1)
    return c


def draw_points(rng: np.random.Generator, shape: tuple, quantiles, whole: bool) -> np.ndarray:
    points = rng.poisson(3, (*shape, len(quantiles) or 1)) if whole else rng.gamma(2.0, 2.0, (*shape, len(quantiles) or 1))
    if rng.random() < 0.7:
        points = np.sort(points, axis=-1)
    points = np.where(rng.random(points.shape) < rng.choice([0.0, 0.05, 0.2]), np.nan, points)
    return points if len(quantiles) else points[..., 0]


def draw_errors(rng: np.random.Generator, shape: tuple, whole: bool) -> np.ndarray:
    errors = rng.integers(-5, 9, shape) if whole else rng.normal(0.5, 4.0, shape)
    return np.where(rng.random(shape) < rng.choice([0.0, 0.2]), np.nan, errors)


def draw_origins(rng: np.random.Generator, periods: int) -> np.ndarray:
    if rng.random() < 0.3:
        return np.sort(rng.choice(np.arange(1, periods), int(rng.integers(1, periods - 1)), replace=False))
    return np.arange(int(rng.integers(0, periods // 2)), periods)


def draw_replay(rng: np.random.Generator, method: str) -> dict:
    whole, forest = rng.random() < 0.5, method == "SPCI"
    n = 70 if method in WIDE and rng.random() < 0.25 else int(rng.integers(1, 3 if forest else 7))
    periods, horizon = int(rng.integers(30 if n > 6 else 14, 46)), int(rng.integers(1, 3 if n > 6 or forest else 6))
    settings = draw_settings(rng, method, n, whole)
    quantiles = settings["quantiles"]
    starts = rng.integers(0, periods - 3, n) * (rng.random(n) < 0.4)
    lengths = np.where(rng.random(n) < 0.7, periods - starts, rng.integers(1, periods - starts + 1))
    data = rng.poisson(3, lengths.sum()) if whole else rng.gamma(0.7, 6.0, lengths.sum())
    origins = draw_origins(rng, periods)
    if forest:
        periods, starts, lengths, origins = 45, np.zeros(n, int), np.full(n, 45), np.arange(39, 45) - int(rng.integers(0, 10))
        data = rng.poisson(3, 45 * n) if whole else rng.gamma(0.7, 6.0, 45 * n)
    # A sum of quantiles is no quantile of the sum, and the nodes of a BCI column share their last step.
    columns = 0 if rng.random() < 0.3 and not forest else int(rng.integers(1, 2 if forest else min(horizon, 3) + 1))
    first = rng.integers(1, horizon - max(columns, 1) + 2, n)
    last = first if len(quantiles) else rng.integers(first, horizon - max(columns, 1) + 2)
    if method == "BCI" or rng.random() < 0.4:
        first, last = np.full(n, first[0]), np.full(n, last[0])
    pending = method == "ConformalPID" and not len(quantiles) and origins[0] >= 1 and rng.random() < 0.4
    seeded = not len(quantiles) and (pending or rng.random() < (0.15 if method == "RiskControl" else 0.8 if forest else 0.5))
    past = np.arange(origins[0]) if pending or forest else np.arange(periods)
    seeds = np.sort(rng.choice(past, int(rng.integers(len(past) * 3 // 4 if forest else 1, len(past) + 1)), replace=False)) if seeded else []
    flags = rng.random(len(data)) < rng.choice([0.0, 0.1, 0.4, 1.0], p=[0.2, 0.4, 0.35, 0.05])
    return settings | dict(
        periods=periods, starts=starts, lengths=lengths, data=data, censored=flags if rng.random() < 0.8 else [], origins=origins, horizon=horizon,
        points=draw_points(rng, (n, horizon, len(origins)), quantiles, whole), columns=columns, first=first, last=last,
        errors=draw_errors(rng, (n, horizon, len(seeds)), whole), error_origins=seeds, pending=int(pending))


def draw_steps(rng: np.random.Generator, method: str) -> dict:
    whole, n, columns = rng.random() < 0.5, int(rng.integers(1, 6)), int(rng.integers(1, 4))
    settings = draw_settings(rng, method, n, whole)
    quantiles = settings["quantiles"]
    origins = 10 + draw_origins(rng, int(rng.integers(12, 36)))
    count = len(origins)
    delays = np.broadcast_to(rng.integers(1, 5, columns), (n, columns)) if method == "BCI" or rng.random() < 0.5 else rng.integers(1, 5, (n, columns))
    pending = method == "ConformalPID" and rng.random() < 0.4
    seeds = np.sort(rng.choice(np.arange(origins[0]), int(rng.integers(1, 11)), replace=False)) if pending or rng.random() < 0.5 else []
    # The nodes of a column can differ in their delay: the first one that is known brings the scores of all.
    due = np.searchsorted(origins, origins[:, None] + delays.min(axis=0))
    events = []
    for j in range(count):
        for col in range(columns):
            moved = rng.random()
            at = due[j, col] + (int(rng.integers(1, 4)) if moved < 0.15 else -int(rng.integers(1, 4)) if moved < 0.3 else 0)
            if moved < 0.9:
                events.append((max(at, 0), j, col))
            if moved < 0.1:
                events.append((due[j, col] + int(rng.integers(0, 4)), j, col))
    events = np.array(sorted(event for event in events if event[0] < count), int).reshape(-1, 3)
    curve = on_curve(settings)
    values = draw_errors(rng, (len(events), n), whole)
    return settings | dict(
        points=draw_points(rng, (n, columns, count), quantiles, whole), columns=columns, delays=delays, origins=origins,
        errors=draw_errors(rng, (n, columns, len(seeds)), whole) / (20 if curve else 1), error_flags=rng.random((n, columns, len(seeds))) < 0.2, error_origins=seeds,
        event_steps=events[:, 0], event_origins=events[:, 1], event_columns=events[:, 2], event_scores=np.abs(values) / 9 if curve else values,
        event_flags=rng.random(values.shape) < rng.choice([0.0, 0.3]), pending=int(pending))


def draw_pinball(rng: np.random.Generator) -> dict:
    size = int(rng.integers(1, 40))
    bound = np.where(rng.random(size) < 0.2, rng.choice([np.inf, -np.inf, np.nan], size), rng.integers(0, 9, size))
    return dict(tau=rng.choice(LEVELS), truth=draw_errors(rng, (size,), rng.random() < 0.5), bound=bound)


def label(kind: str, case: dict) -> str:
    return kind if kind == "pinball" else f"{kind} {METHODS[case['method']]}"


def tolerance(kind: str, case: dict, name: str) -> float:
    if name == "mean" or name in ("threshold", "lower", "upper") and METHODS[case["method"]] in SUMMED:
        return SUM
    return SUM if name in ("score", "threshold", "lower", "upper") and on_curve(case) else EXACT


def main(program: str, cases: str = "1000", seed: str = "0") -> int:
    rng = np.random.default_rng(int(seed))
    online = [method for method in METHODS if method not in BATCH]
    drawn = []
    for turn in range(int(cases)):
        kind = "pinball" if turn % 20 == 0 else "steps" if turn % 3 == 0 else "replay"
        if kind == "pinball":
            drawn.append((kind, as_read(kind, draw_pinball(rng), KINDS)))
            continue
        draw, method = {"steps": draw_steps, "replay": draw_replay}[kind], str(rng.choice(online if kind == "steps" else METHODS))
        case = as_read(kind, draw(rng, method), KINDS)
        while not stable(kind, case, answer, tolerance):
            case = as_read(kind, draw(rng, method), KINDS)
        drawn.append((kind, case))
    return judge(program, KINDS, drawn, answer, label, tolerance)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
