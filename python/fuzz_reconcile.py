"""Compare the combiners, the reconcilers and the local models of the Blood core with calibre on random cases.

    python fuzz_reconcile.py PROGRAM [CASES] [SEED]

PROGRAM is `cases.reconcile`, or `"python reconcile_cases.py"` to check this file. `reconcile_cases.py` gives the format.

Two tolerances come from the noise of other correct algorithms on 20,000 cases, as a share of the largest value of the
array. The other values match to 32 bits, or to 1e-5 where they hold a sum over series or origins.

- `FIT` 1e-6 for `OLS`, `WlsStruct`, `WlsVar`, `AR1` and `BootstrapEnsemble`. Dense least squares, an explicit inverse and
  the constraint form differ from calibre by 1.4e-7 at most, exact or sequential sums by 3.8e-8.
- `SHRINK` 2e-5 for `MinTShrink`. An LU solve in the place of Cholesky differs by 4e-6 at most, on a series without errors.

`BestPerStratum` takes the model with the lowest mean loss, so where only rounding breaks a tie, two answers are right. Such a
case is drawn again: the answer must stay when each mean moves by the rounding error of a running sum. Equal means move apart
too, because another order of the sum can separate them. A mean of errors that every order adds exactly, such as whole
errors, does not move. Its ties stay in the cases, and prove that the first model wins. So a mean is a sum divided by its
count: a sum of divided errors breaks these ties.
"""

import sys
from collections.abc import Callable

import numpy as np
from coreforecast.grouped_array import GroupedArray
from coreforecast.lag_transforms import ExpandingMean, RollingMean

from case_check import EXACT, SUM, as_read, judge, some
from fuzz_conformal import unmoved
from reconcile_cases import COMBINERS, KINDS, LEARNERS, MODELS, RECONCILERS, answer, hierarchy

FIT, SHRINK = 1e-6, 2e-5
SHAKES = 16


def another_mean(self, plain: Callable, shake: int, rows: GroupedArray) -> np.ndarray:
    """The means of `plain`, moved by the rounding error of a running sum in each row where the order of the sum can matter."""
    data = np.where(np.isfinite(rows.data), rows.data, 0.0).reshape(-1, rows.indptr[1])
    rounded = (data * 2.0**20 % 1 != 0).any(axis=1, keepdims=True)  # without a longer fraction, each sum is exact
    moves = np.random.default_rng(shake).uniform(-1, 1, data.shape) * rounded * 1e-14 * data.max(initial=0.0)
    return plain(self, rows) + moves.ravel()


MEANS = ((RollingMean, "transform", another_mean), (ExpandingMean, "transform", another_mean))


def draw_values(rng: np.random.Generator, shape, whole: bool) -> np.ndarray:
    return rng.poisson(3, shape) if whole else rng.gamma(0.7, 9.0, shape)


def draw_panel(rng: np.random.Generator, n: int, periods: int, whole: bool) -> dict:
    starts = rng.integers(0, periods - 3, n) * (rng.random(n) < 0.4)
    lengths = np.where(rng.random(n) < 0.7, periods - starts, rng.integers(1, periods - starts + 1))
    data = np.concatenate([np.full(m, 2.3) if rng.random() < 0.1 else draw_values(rng, m, whole) for m in lengths])
    origins = np.arange(int(rng.integers(0, periods)), periods)
    if rng.random() < 0.3:
        origins = np.sort(rng.choice(periods, int(rng.integers(1, periods)), replace=False))
    return dict(periods=periods, starts=starts, lengths=lengths, data=data, origins=origins)


def draw_forecast(rng: np.random.Generator) -> dict:
    model, size = some(rng, "SeasonalNaive", "WindowAverage", "AR1", "AR1"), int(rng.integers(1, 9))
    return draw_panel(rng, int(rng.integers(1, 7)), int(rng.integers(5, 60)), rng.random() < 0.5) | dict(
        horizon=int(rng.integers(1, 8)), max_history=some(rng, 0, 0, 1, 4, 12), model=MODELS.index(model), size=size,
        min_samples=int(rng.integers(0, size + 1)), slope_limit=some(rng, 0.99, 0.99, 0.5, 0.1))


def draw_ensemble(rng: np.random.Generator) -> dict:
    c = draw_panel(rng, int(rng.integers(1, 5)), int(rng.integers(8, 40)), rng.random() < 0.5)
    lags, seed, estimators, memory = int(rng.integers(1, 5)), int(rng.integers(2**31)), int(rng.integers(1, 12)), some(rng, 0, 0, 8, 20)
    if rng.random() < 0.3:  # the first window is around the shortest that calibre fits
        c["origins"] = np.arange(min(lags + int(rng.integers(0, 3)), c["periods"] - 1), c["periods"])
    else:
        c["origins"] = c["origins"][c["origins"] >= min(lags + 4, c["periods"] - 1)]
    if not len(c["origins"]):
        c["origins"] = np.array([c["periods"] - 1])
    seen = np.clip(c["origins"][0] - c["starts"] + 1, 0, c["lengths"]).max()
    rows, most = (min(seen, memory) if memory else seen) - lags, estimators + some(rng, 0, 3, 20)
    stream = np.random.default_rng(seed)
    draws = [np.sort(stream.integers(0, rows, size=rows)) for _ in range(most)] if rows >= 2 else []
    return c | dict(max_history=memory, learner=int(rng.integers(len(LEARNERS))), lags=lags, estimators=estimators, max_estimators=most, seed=seed, draws=draws)


def draw_combine(rng: np.random.Generator) -> dict:
    method = some(rng, *COMBINERS, *COMBINERS[1:], *2 * ("FrozenBestPerStratum",))
    n, periods, horizon, whole = int(rng.integers(1, 9)), int(rng.integers(10, 40)), int(rng.integers(1, 5)), rng.random() < 0.5
    models = int(rng.random() < 0.3) + 1 if method == "PassThrough" else 1 if rng.random() < 0.05 else int(rng.integers(2, 5))
    c = draw_panel(rng, n, periods, whole)
    from_start = method == "FrozenBestPerStratum" and rng.random() < 0.1  # the validation window starts at the first period
    if from_start or rng.random() < 0.7:
        c["origins"] = np.arange(0 if from_start else int(rng.integers(0, periods // 2)), periods)
    size = rng.choice([1, 8], n)
    points = draw_values(rng, (models, n, horizon, len(c["origins"])), whole) * size[:, None, None]
    points = np.where(rng.random(points.shape) < some(rng, 0.0, 0.05, 0.2), np.nan, points)
    strata = rng.integers(0, 3, n)
    window = int(rng.integers(1, 9)) if method == "FrozenBestPerStratum" else some(rng, 0, 1, 3, 10)
    end = window if from_start else int(rng.integers(min(window + c["origins"][0], periods - 1), periods))
    # Each series changes its size after the validation, which a choice made then cannot know.
    later = np.concatenate([np.arange(first, first + length) for first, length in zip(c["starts"], c["lengths"], strict=True)]) > end
    c["data"] = np.where(later, c["data"] * np.repeat(rng.choice([1, 0, 9], n), c["lengths"]), c["data"]) * np.repeat(size, c["lengths"])
    if method == "FrozenBestPerStratum" and rng.random() < 0.6:
        # Half of the series sell nothing up to the validation, each in the stratum of one that sells. Their forecasts
        # are small, so that either series can decide the model.
        quiet = np.arange(n) < n // 2
        strata[quiet] = strata[n - n // 2 :]
        c["data"] = np.where(np.repeat(quiet, c["lengths"]) & ~later, 0, c["data"])
        points[:, quiet] *= 0.3 / size[quiet, None, None]
    kept = np.flatnonzero(rng.random(models) < 0.8) if rng.random() < 0.6 else []
    width = int(rng.integers(1, 8))
    first, chance = max(end - window, 0), rng.random()  # the first validation origin
    calibration = [int(rng.integers(0, first + 1)), periods - 1]
    if chance < 0.1:
        calibration = [0, int(rng.integers(1, periods))]
    elif chance < 0.2:  # calibre refuses a start after the first validation origin
        calibration[0] = min(first + some(rng, 1, 1, 2), periods - 1)
    elif chance < 0.3 and method == "FrozenBestPerStratum":  # calibre refuses a validation that ends one period after the first decision
        calibration[1] = end - 1
    # A few cases leave a stratum out, or do not cover the validation window: calibre refuses them.
    eligible = np.maximum(rng.random((3 - (rng.random() < 0.25), models)) < 0.6, np.arange(models) == rng.integers(models))
    return c | dict(
        horizon=horizon, points=points, method=COMBINERS.index(method), strata=strata if rng.random() < 0.8 else [], window=window, loss=int(rng.integers(2)),
        eta=some(rng, 0.0, 1.0, 20.0, 1000.0), max_weight=some(rng, 1.0, 0.8, 0.6, 0.3), validation_end=end,
        eligible=eligible if method == "FrozenBestPerStratum" and rng.random() < 0.5 else [],
        calibration=calibration,
        error_models=kept, errors=np.where(rng.random((len(kept), n, horizon, width)) < 0.1, np.nan, rng.normal(0, 3, (len(kept), n, horizon, width))),
        error_origins=[np.sort(rng.choice(periods, width, replace=False)) for _ in kept])


def draw_residuals(rng: np.random.Generator) -> dict:
    c, horizon = draw_panel(rng, int(rng.integers(1, 7)), int(rng.integers(5, 40)), rng.random() < 0.5), int(rng.integers(1, 4))
    before_last = c["origins"][c["origins"] < c["periods"] - 1]
    if not len(before_last):
        c["origins"] = before_last = np.arange(c["periods"] - 1)
    points = draw_values(rng, (len(c["starts"]), horizon, len(c["origins"])), False)
    return c | dict(horizon=horizon, points=np.where(rng.random(points.shape) < 0.03, np.nan, points),
                    wanted=np.sort(rng.choice(before_last, int(rng.integers(1, len(before_last) + 1)), replace=False)))


def near_sums(rng: np.random.Generator, rows: np.ndarray, values: np.ndarray, noise: float, whole: bool) -> np.ndarray:
    """Bottom `values` summed by the `rows` of a hierarchy, then moved away from coherence."""
    sums = np.einsum("nb,b...->n...", rows, values)
    moved = sums + rng.normal(0, noise, sums.shape)
    return np.round(moved) if whole else moved


def draw_reconcile(rng: np.random.Generator) -> dict:
    method, bottoms, total = some(rng, *RECONCILERS), int(rng.integers(1, 13)), int(rng.random() < 0.8)
    a, b, horizon, whole = rng.integers(0, 3, bottoms), rng.integers(0, 3, bottoms), int(rng.integers(1, 5)), rng.random() < 0.5
    summing = hierarchy(a, b, total).summing.toarray()
    nodes = int(method != "BottomUp" or rng.random() < 0.5)
    rows = summing if nodes else summing[:bottoms]
    points = near_sums(rng, rows, draw_values(rng, (bottoms, horizon, int(rng.integers(1, 8))), whole), 3.0, whole)
    if rng.random() < (0.5 if method == "BottomUp" else 0.05):
        points[rng.random(points.shape) < 0.15] = np.nan
    errors = near_sums(rng, rows, rng.normal(0, 3, (bottoms, horizon, int(rng.integers(1, 8)))), 1.0, whole)
    if rng.random() < 0.6:
        errors[rng.random(errors.shape) < 0.03] = np.nan
    if rng.random() < 0.05:
        errors[rng.random(errors.shape) < 0.2] = 3e38
    history = []
    if method in ("WlsVar", "MinTShrink"):
        # A series without sales has no error, and neither has a node of such series.
        sold, periods = rng.random((bottoms, 1)) < 0.85, some(rng, 2, 3, 8, 30, 60)
        errors_of_bottoms = rng.normal(0, 3, (bottoms, periods)) * rng.choice([0.1, 1.0, 10.0], (bottoms, 1)) * sold
        noise = rng.normal(0, 1, (len(summing), periods)) * (summing @ sold > 0)
        history = summing @ errors_of_bottoms + noise
        if rng.random() < 0.4:
            history[:, 1:][rng.random((len(summing), periods - 1)) < some(rng, 0.02, 0.1)] = np.nan
    return dict(a=a, b=b, total=total, method=RECONCILERS.index(method), nodes=nodes, horizon=horizon, points=points, history=history,
                fitted=int(method == "MinTShrink" and rng.random() < 0.5), errors=errors)


DRAWS = {"forecast": draw_forecast, "ensemble": draw_ensemble, "combine": draw_combine, "residuals": draw_residuals, "reconcile": draw_reconcile}
TURNS = ("reconcile", "combine", "reconcile", "forecast", "combine", "reconcile", "ensemble", "combine", "forecast", "residuals")


def label(kind: str, case: dict) -> str:
    member = {"forecast": lambda: MODELS[case["model"]], "ensemble": lambda: LEARNERS[case["learner"]],
              "combine": lambda: COMBINERS[case["method"]], "reconcile": lambda: RECONCILERS[case["method"]]}
    return f"{kind} {member[kind]()}" if kind in member else kind


def tolerance(kind: str, case: dict, name: str) -> float:
    match label(kind, case), name:
        case "reconcile MinTShrink", _:
            return SHRINK
        case ("reconcile OLS" | "reconcile WlsStruct" | "reconcile WlsVar" | "forecast AR1", _) | ("ensemble linear" | "ensemble mean", "points" | "errors" | "weights"):
            return FIT
        case ("reconcile BottomUp", _) | ("forecast WindowAverage" | "combine ExpWeights" | "combine BestPerStratum", "points"):
            return SUM
        case _:
            return EXACT


def main(program: str, cases: str = "1000", seed: str = "0") -> int:
    rng = np.random.default_rng(int(seed))
    drawn = []
    for turn in range(int(cases)):
        kind = TURNS[turn % len(TURNS)]
        case = as_read(kind, DRAWS[kind](rng), KINDS)
        while label(kind, case) == "combine BestPerStratum" and not unmoved(kind, case, answer, tolerance, MEANS, SHAKES):
            case = as_read(kind, DRAWS[kind](rng), KINDS)
        drawn.append((kind, case))
    return judge(program, KINDS, drawn, answer, label, tolerance)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
