"""Inventory cost on VN2 when PROGRAM trains the boosters of calibre, against LightGBM and XGBoost.

    python vn2_cost.py PROGRAM DATA CALIBRE            compare with results/models.json
    python vn2_cost.py PROGRAM DATA CALIBRE --write    store the numbers of PROGRAM there

Calibre does the rest in both: model choice, reconciliation, bounds, orders and costs. The cost moves by 1 to 3%
with the seed alone, so it is a mean over 120 seeds: chance then moves the comparison by less than half of the margin.
"""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from calibre import Panel
from calibre.forecast.core import FittedForecaster, Forecaster
from demand.config import MLForecastSpec
from model_cases import DATES, FREQS, LOSSES, read_answers, write

STORE = Path(__file__).resolve().parent.parent / "results" / "models.json"
CONFIGS, SEEDS, MARGIN = ("ml", "ml-count"), range(1000, 1120), 1.01
LEAFWISE = dict(leaves=31, depth=0, min_leaf=20, l2=0.0)
BOOSTERS = {
    "lightgbm": dict(loss="squared", power=0.0, **LEAFWISE),
    "lightgbm_poisson": dict(loss="poisson", power=0.0, **LEAFWISE),
    "lightgbm_tweedie": dict(loss="tweedie", power=1.3, **LEAFWISE),
    "xgboost": dict(loss="squared", power=0.0, leaves=0, depth=4, min_leaf=1, l2=1.0),
}


def padded(past: Panel, now: Panel) -> np.ndarray:
    """The data of `now` in the layout of `past`: 0 in the periods after its end, which no origin can see."""
    if not np.array_equal(past.starts, now.starts):
        sys.exit("the history of a prediction starts at another period than that of the fit")
    out = np.zeros(len(past.data), np.float32)
    for s in range(now.n_series):
        row = now.data[now.indptr[s] : now.indptr[s + 1]]
        out[past.indptr[s] : past.indptr[s] + len(row)] = row
    return out


class ProgramForecaster(Forecaster):
    """The engine of a `MLForecastSpec`, with its fits and forecasts made by PROGRAM."""

    def __init__(self, program: str, spec: MLForecastSpec) -> None:
        self.program, self.spec = program, spec

    @property
    def partition(self):
        return "global"

    @property
    def models(self):
        return list(self.spec.boosters)

    @property
    def refit_every(self) -> int:
        return self.spec.refit_every

    def forecast(self, panel, windows, horizon):
        return self.run(panel, panel, windows.origins, horizon, frozen=0)

    def fit(self, panel, windows):
        return ProgramFit(panel.series, windows.origins[0], self, panel)

    def run(self, past, now, origins, horizon, frozen):
        spec = self.spec
        if spec.level_pools or spec.fit_periods or spec.lookback:
            sys.exit("vn2_cost.py does not pass these settings on")
        boosters = [BOOSTERS[name] for name in spec.boosters]
        days = past.periods.append(pd.date_range(past.periods[-1], periods=horizon + 1, freq=spec.freq)[1:])
        windows = spec.rolling_windows + ((0,) if spec.expanding_mean else ())
        case = dict(
            freq=FREQS.index(spec.freq), days=days.to_numpy().astype("datetime64[D]").astype(int), horizon=horizon, starts=past.starts,
            lengths=np.diff(past.indptr), data=past.data, history=padded(past, now) if frozen else [], origins=past.origin_indices(origins),
            frozen=frozen, refit_every=spec.refit_every, fit_periods=0, lookback=0, max_history=0, lags=spec.lags,
            transform_lags=[1] * len(windows), transform_windows=windows, dates=[DATES.index(d) for d in spec.date_features], covariates=[],
            scaled=int(spec.local_scale), dropna=0, count_targets=int("lightgbm_tweedie" in spec.boosters or "lightgbm_poisson" in spec.boosters),
            pools=[], trees=[spec.n_estimators] * len(boosters), rate=[spec.learning_rate] * len(boosters), rows=[0.8] * len(boosters),
            columns=[0.8] * len(boosters), seed=spec.seed, loss=[LOSSES.index(b["loss"]) for b in boosters],
            **{name: [b[name] for b in boosters] for name in ("power", "leaves", "depth", "min_leaf", "l2")})
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "in", Path(folder) / "out"
            write(source, [("panel", case)])
            subprocess.run([*self.program.split(), source, target], check=True)
            return read_answers(target, 1)[0].reshape(len(boosters), past.n_series, horizon, -1)


@dataclass(frozen=True, slots=True)
class ProgramFit(FittedForecaster):
    forecaster: ProgramForecaster
    past: Panel

    def _forecast(self, panel, windows, horizon):
        origins = windows.origins
        # The case trains at its first origin, so that one is the origin of the fit.
        asked = origins if origins[0] == self.fit_origin else origins.insert(0, self.fit_origin)
        return self.forecaster.run(self.past, panel, asked, horizon, frozen=1)[..., -len(origins):]


def cost(config: str, seed: int, folder: str, calibre: Path) -> float:
    from benchmarks.vn2.runner import main as runner

    settings = json.loads((calibre / "benchmarks/vn2/configs" / f"{config}.json").read_text())
    for one in settings["models"]:
        one["seed"] = seed
    with tempfile.TemporaryDirectory() as store:
        path = Path(store) / "config.json"
        path.write_text(json.dumps(settings))
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            runner(["--source", folder, "--config", str(path), "--store", store + "/facts"])
    return float(json.loads(printed.getvalue())["report"]["loop2"]["controllable_cost"])


def prepare(program: str, root: Path) -> None:
    """Set up a process that computes costs."""
    sys.path.insert(0, str(root))
    if program != "calibre":  # the real engines, to check this file
        MLForecastSpec.build = lambda spec, *, hierarchy=None: ProgramForecaster(program, spec)


def main(program: str, folder: str, calibre: str, *options: str) -> int:
    root, data = Path(calibre).expanduser(), str(Path(folder).expanduser())
    found, failed = {}, False
    with ProcessPoolExecutor(initializer=prepare, initargs=(program, root)) as pool:
        for config in CONFIGS:
            jobs = [pool.submit(cost, config, seed, data, root) for seed in SEEDS]
            found[config] = [round(job.result(), 2) for job in jobs]
            print(f"{config:9s} " + " ".join(f"{c:.0f}" for c in found[config]), flush=True)
    store = json.loads(STORE.read_text()) if STORE.exists() else {}
    if "--write" in options:
        STORE.write_text(json.dumps(store | {"vn2": found}, indent=2) + "\n")
        return 0
    for config, costs in found.items():
        want = np.mean(store["vn2"][config])
        ratio = np.mean(costs) / want
        failed |= not ratio <= MARGIN
        print(f"{config:9s} cost {np.mean(costs):.0f}  LightGBM and XGBoost {want:.0f}  {ratio - 1:+.2%}  {'' if ratio <= MARGIN else 'FAILED'}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
