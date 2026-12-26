"""Compare the forecasting models of the Blood core with calibre, LightGBM and statsforecast on random cases.

    python fuzz_models.py PROGRAM [CASES] [SEED]

- `features`: forecasts of the probe model. Every value must match: they hold no tree and no random draw.
- `trees`: small tables without sampling. Two histogram boosters break ties in their own way, so the losses are
  compared: on the rows of the fit and on new rows, Blood may be 1% worse on average, and 25% on the new rows of one table.
- `sarima`: 9 series in 10 must match within 2% of the level of the series, and the average error may be 1% worse.
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model_cases import DATES, FREQS, LOSSES, read_answers, write
from reference import answer


def booster(**changes) -> dict:
    one = dict(loss=0, power=0.0, trees=1, rate=0.1, leaves=31, depth=0, min_leaf=20, rows=1.0, columns=1.0, l2=0.0) | changes
    return {name: np.array([value]) for name, value in one.items()} | {"seed": 0}


def draw_panel(rng: np.random.Generator) -> dict:
    freq, n = int(rng.integers(3)), int(rng.integers(1, 9))
    periods, horizon = int(rng.integers(20, 90)), int(rng.integers(1, 9))
    first = pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(rng.integers(0, 1500)))
    dates = pd.date_range(first, periods=periods + horizon, freq=FREQS[freq])
    whole = rng.random() < 0.7
    starts = np.where(rng.random(n) < 0.5, 0, rng.integers(0, periods - 1, n))
    ends = np.where(rng.random(n) < 0.8, periods, rng.integers(starts + 1, periods + 1))
    lengths = ends - starts
    count = whole and rng.random() < 0.4
    level = rng.choice([0.0, 0.3, 4.0, 60.0], n, p=[0.1, 0.2, 0.4, 0.3]) if count else rng.choice([4.0, 60.0], n)
    draw = lambda: np.concatenate([rng.poisson(k, m) if whole else rng.normal(k, 5.0, m) for k, m in zip(level, lengths)])  # noqa: E731
    origins = np.arange(int(rng.integers(2, periods - 1)), periods)[-int(rng.integers(1, 12)):]
    if rng.random() < 0.3:
        origins = np.sort(rng.choice(np.arange(2, periods), int(rng.integers(1, 8)), replace=False))
    frozen = int(rng.random() < 0.3)
    some = lambda values, low=0: rng.choice(values, int(rng.integers(low, min(len(values), 5) + 1)), replace=False)  # noqa: E731
    transform_lags = rng.choice([1, 1, 2, 7], int(rng.integers(0, 4)))
    windows = rng.choice([0, 2, 4, 13], len(transform_lags), replace=False)
    covariates = int(rng.integers(0, 3))
    return dict(
        freq=freq, days=dates.to_numpy().astype("datetime64[D]").astype(int), horizon=horizon, starts=starts, lengths=lengths,
        data=draw(), history=draw() if frozen and rng.random() < 0.5 else [], origins=origins, frozen=frozen,
        refit_every=int(rng.choice([1, 2, 5, 13])), fit_periods=int(rng.choice([0, 0, 10, 30])), lookback=int(rng.choice([0, 0, 8, 20])),
        max_history=int(rng.choice([0, 0, 0, 15])), lags=np.sort(some([1, 2, 3, 4, 7, 13, 28], 1)), transform_lags=np.sort(transform_lags),
        transform_windows=windows, dates=some(range(len(DATES))), covariates=rng.normal(0, 3, (covariates, n, periods + horizon)),
        scaled=int(not count and rng.random() < 0.5), dropna=int(rng.random() < 0.3), count_targets=int(count),
        pools=rng.integers(0, 3, n) if rng.random() < 0.3 else [], **booster(loss=LOSSES.index("probe")))


def draw_matrix(rng: np.random.Generator) -> dict:
    rows, columns = int(rng.integers(200, 3000)), int(rng.integers(1, 9))
    both = rng.choice([rng.integers(0, 12, (rows + 1000, columns)).astype(float), rng.normal(0, 1, (rows + 1000, columns))])
    pull = both @ rng.normal(0, 0.2, columns) + 0.5 * np.sin(2 * both[:, 0]) * (both[:, -1] > 0)
    mean = np.exp(np.clip(pull - pull.mean(), -3, 3))
    y = rng.poisson(3 * mean).astype(float)
    both[rng.random(both.shape) < rng.choice([0.0, 0.1])] = np.nan
    loss = int(rng.integers(4))
    power = {"tweedie": rng.choice([1.1, 1.3, 1.6]), "quantile": rng.choice([0.1, 0.5, 0.833, 0.95])}.get(LOSSES[loss], 0.0)
    deep = loss == 0 and rng.random() < 0.4  # the XGBoost form: no limit on the leaves, a small depth
    shape = dict(leaves=0, depth=4, min_leaf=1, l2=1.0) if deep else dict(
        leaves=int(rng.choice([4, 15, 31])), min_leaf=int(rng.choice([5, 20])), l2=float(rng.choice([0.0, 1.0])))
    return dict(shape=[rows, columns], x=both[:rows], y=y[:rows], test=np.vstack([both[:rows], both[rows:]]), truth=y,
                **booster(loss=loss, power=power, trees=int(rng.choice([1, 10, 100])), rate=float(rng.choice([0.05, 0.1])), **shape))


def draw_sarima(rng: np.random.Generator) -> dict:
    season, horizon = int(rng.choice([4, 7, 12, 52])), int(rng.integers(1, 9))
    n = 2 * season + 3 + int(rng.integers(20, 120))
    noise, level = rng.normal(0, 1, n + horizon), np.zeros(n + horizon)
    ar, ma = rng.uniform(-0.3, 0.8), rng.uniform(-0.4, 0.6)
    for t in range(1, n + horizon):
        level[t] = ar * level[t - 1] + noise[t] + ma * noise[t - 1]
    y = 40 + 8 * np.sin(2 * np.pi * np.arange(n + horizon) / season) + rng.uniform(0, 0.05) * np.arange(n + horizon) + 3 * level
    return dict(season=season, horizon=horizon, y=y[:n], truth=y[n:])


def deviance(loss: str, power: float, y: np.ndarray, p: np.ndarray) -> float:
    """Mean loss, 0 for a perfect prediction."""
    if loss == "squared":
        return float(np.mean((y - p) ** 2))
    if loss == "quantile":
        return float(np.mean(np.maximum(power * (y - p), (power - 1) * (y - p))))
    p = np.maximum(p, 1e-9)
    if loss == "poisson":
        return float(np.mean(2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / p), 0.0) - y + p)))
    return float(np.mean(2 * (y ** (2 - power) / ((1 - power) * (2 - power)) - y * p ** (1 - power) / (1 - power) + p ** (2 - power) / (2 - power))))


def main(program: str, cases: str = "400", seed: str = "0") -> int:
    rng = np.random.default_rng(int(seed))
    drawn, expected = [], []
    for kind, draw, share in (("panel", draw_panel, 1.0), ("matrix", draw_matrix, 0.5), ("sarima", draw_sarima, 0.25)):
        while sum(k == kind for k, _ in drawn) < int(int(cases) * share):
            case = draw(rng)
            try:
                want = answer(kind, case | {name: np.asarray(case[name], np.float32) for name in ("data", "history", "covariates", "x", "y", "test") if name in case})
            except Exception as error:  # noqa: BLE001 - calibre and mlforecast reject some settings
                print(f"skipped a {kind} case: {str(error)[:90]}") if "-v" in sys.argv else None
                continue
            drawn.append((kind, case)), expected.append(np.ravel(want).astype(np.float32))
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in", Path(folder) / "out"
        write(source, drawn)
        start = time.perf_counter()
        subprocess.run([*program.split(), source, target], check=True)
        print(f"{len(drawn)} cases in {time.perf_counter() - start:.1f} s")
        got = read_answers(target, len(drawn))
    for number, ((kind, _), have, want) in enumerate(zip(drawn, got, expected)):
        if have.shape != want.shape:
            sys.exit(f"case {number} ({kind}) has {have.size} values, expected {want.size}")
    return int(any([features(drawn, got, expected), trees(drawn, got, expected), sarimas(drawn, got, expected)]))


def features(drawn, got, expected) -> bool:
    values = wrong = 0
    first = ""
    for number, ((kind, _), have, want) in enumerate(zip(drawn, got, expected)):
        if kind == "panel":
            bad = ~np.isclose(have, want, rtol=1e-4, atol=1e-4, equal_nan=True)
            values, wrong = values + want.size, wrong + int(bad.sum())
            if bad.any() and not first:
                i = int(np.argmax(bad))
                first = f"case {number}: value {i} is {have[i]}, expected {want[i]}"
    print(f"features  {values:>8,} values  {wrong:>6,} wrong  {first}")
    return wrong > 0


def ratio(case: dict, have: np.ndarray, want: np.ndarray, part: slice, least: float = 0.0) -> float:
    """Loss of a fit over that of the reference, with each count forecast raised to `least`."""
    loss, power, y = LOSSES[case["loss"][0]], float(case["power"][0]), case["truth"][part]
    floor = least if loss in ("poisson", "tweedie") else -np.inf
    return deviance(loss, power, y, np.maximum(np.nan_to_num(have[part], nan=1e9), floor)) / deviance(loss, power, y, np.maximum(want[part], floor))


def trees(drawn, got, expected) -> bool:
    failed = False
    for loss in range(4):
        ratios = []
        for (kind, case), have, want in zip(drawn, got, expected):
            if kind == "matrix" and case["loss"][0] == loss:
                past, new = slice(case["shape"][0]), slice(case["shape"][0], None)
                # A sale where both forecast almost 0 has a huge Tweedie loss. A few of them would decide on a single fit.
                ratios.append([ratio(case, have, want, past), ratio(case, have, want, new), ratio(case, have, want, new, least=0.01)])
        fit, new, _ = np.mean(ratios, axis=0)
        worst = np.max(ratios, axis=0)[2]
        bad = max(fit, new) > 1.01 or worst > 1.25
        failed |= bad
        print(f"trees     {LOSSES[loss]:9s} {len(ratios):4d} fits  loss against the reference: fit {fit:.4f}, new rows {new:.4f}, worst on new rows {worst:.3f}  {'FAILED' if bad else ''}")
    return failed


def sarimas(drawn, got, expected) -> bool:
    near, errors = [], []
    for (kind, case), have, want in zip(drawn, got, expected):
        if kind == "sarima":
            near.append(np.abs(have - want).max() <= 0.02 * np.abs(case["y"]).mean())
            errors.append([np.abs(have - case["truth"]).mean(), np.abs(want - case["truth"]).mean()])
    ratio = np.divide(*np.mean(errors, axis=0))
    bad = np.mean(near) < 0.9 or not ratio <= 1.01
    print(f"sarima    {len(near)} series  {np.mean(near):.0%} within 2%  average error {ratio:.4f} of the reference  {'FAILED' if bad else ''}")
    return bad


if __name__ == "__main__":
    sys.exit(main(*[a for a in sys.argv[1:] if a != "-v"]))
