"""Compare the policies, the settlement and the intervals of the Blood core with calibre on random cases, then on VN2.

    python fuzz_inventory.py PROGRAM DATA [CASES] [SEED]

PROGRAM is `cases.inventory`, or `"python inventory_cases.py"` to check this file. `inventory_cases.py` gives the format.
DATA is the folder of the VN2 files.

- Flags, counts and positions match to 32 bits. Stock, orders, costs and the ends of an interval match to 1e-5: they hold
  sums, where two orders are both right. A wrong rounding of an order is one unit, so it shows.
- `interval` reads its draws from the case. No other kind draws.
- `vn2` is one case: 599 series, 165 weeks and 6 orders, without a random draw. Its points and bounds get `SOLVE`, as a share
  of the largest value. Other solvers of MinT differ from calibre by 1.5e-11 units there before the rounding to float32, so
  `SOLVE` leaves room for a few last bits. No order is within 1.5e-4 units of a tie, so the orders have one right answer.
- A closed loop that only rounding decides is drawn again. After a stockout the score is the threshold up to one rounding of
  float32, so each method runs again with other orders of the sums of `fuzz_conformal.py` and of the inventory position.
"""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

import fuzz_conformal
from calibre import InventoryState, OrderUpTo
from case_check import EXACT, SUM, as_read, judge, some
from conformal_cases import METHODS, SCORES
from fuzz_conformal import BATCH, BLANK, SUMS, draw_errors, draw_points, draw_settings, unmoved
from inventory_cases import KINDS, POLICIES, STATISTICS, UNITS, answer

SOLVE = 1e-6
FLAGS = ("target", "capped", "censored", "claim", "ranges", "limits", "counts", "selected")
ONLINE = [method for method in METHODS if method not in BATCH]
KEYS, LEVELS = ["Store", "Product"], ["Store", "ProductGroup", "Division", "Department", "DepartmentGroup"]
TURNS = ("rollout", "closed", "interval", "closed", "rollout", "timeline")


def another_position(self, plain: Callable, shake: int, points: np.ndarray, bounds: np.ndarray, state: InventoryState, step_points: np.ndarray):
    """The result of `plain` with the inventory position from an exact sum, or from a float32 sum in another order."""
    _, point, bound = plain(self, points, bounds, state, step_points)
    parts = np.column_stack([state.on_hand, state.in_transit])
    if shake == 0:
        return parts.sum(axis=1, dtype=float).astype(np.float32).astype(float), point, bound
    turned = np.roll(parts[:, :: 1 if shake % 2 else -1], shake // 2, axis=1)
    return np.cumsum(turned, axis=1)[:, -1].astype(float), point, bound


CLOSED_SUMS = (*SUMS, (OrderUpTo, "_position_and_demand", another_position))


def draw_units(rng: np.random.Generator, shape, whole: bool) -> np.ndarray:
    """Quantities that tie: whole, or half units that a rounded order breaks to the even side."""
    return rng.poisson(6, shape) / 2 if whole else rng.gamma(0.7, 5.0, shape)


def draw_stock(rng: np.random.Generator, n: int, whole: bool) -> dict:
    lead = int(rng.integers(0, 4))
    return dict(on_hand=draw_units(rng, n, whole), in_transit=draw_units(rng, (n, lead), whole), lead_time=lead, holding=some(rng, 0.2, 1.0, 0.035),
                shortage=some(rng, 1.0, 0.5, 9.0), policy=int(rng.integers(len(POLICIES))), review=some(rng, 1, 1, 2, 3),
                max_order=some(rng, [], [], [some(rng, 1.5, 4.0, 2.5)], draw_units(rng, n, whole)), round_orders=int(rng.random() < 0.5))


def draw_rollout(rng: np.random.Generator) -> dict:
    whole, n, periods = rng.random() < 0.6, int(rng.integers(1, 7)), int(rng.integers(1, 10))
    c = draw_stock(rng, n, whole)
    # Without step points, a projection of one review reads them from the columns of the points.
    lead, alone = c["lead_time"], c["policy"] == 0 or c["review"] == 1 or c["lead_time"] == 0
    inside = alone and rng.random() < 0.5
    columns = lead + 1 + int(rng.integers(0, 2)) if inside and c["policy"] else int(rng.integers(1, 4))
    # calibre accepts more ordering periods than the demand has, and orders in the periods of the demand only.
    orders = some(rng, periods, int(rng.integers(0, periods + 1)), periods + int(rng.integers(1, 4)))
    bounds = draw_units(rng, (n, columns, periods), whole) * 3
    bounds = np.where(rng.random(bounds.shape) < some(rng, 0.0, 0.3), rng.choice([np.inf, -np.inf, np.nan], bounds.shape), bounds)
    points, steps = (draw_units(rng, (n, size, periods), whole) * 2 - 1 for size in (columns, lead + int(rng.integers(0 if lead else 1, 3))))
    return c | dict(demand=draw_units(rng, (n, periods), whole), columns=columns, points=points, bounds=bounds, step_points=[] if inside else steps,
                    start_step=int(rng.integers(0, periods + 1)), order_steps=orders, lookahead_steps=int(rng.integers(1, 4)))


def draw_closed(rng: np.random.Generator) -> dict:
    whole, n, periods = rng.random() < 0.6, int(rng.integers(1, 6)), int(rng.integers(8, 40))
    c, settings = draw_stock(rng, n, whole), draw_settings(rng, str(rng.choice(ONLINE)), n, whole)
    quantiles, first = settings["quantiles"], int(rng.integers(1, 20))
    looks = int(rng.integers(1, 4))
    if len(quantiles):  # a quantile bounds one step
        c["review"] = 1
        c["policy"] = c["policy"] if c["lead_time"] == 0 else 1
    horizon = c["lead_time"] + c["review"] + looks - 1 + int(rng.integers(0, 2))
    origins = periods + int(rng.integers(-3, 4))
    seeds = np.sort(rng.choice(first, int(rng.integers(1, first + 1)), replace=False)) if not len(quantiles) and rng.random() < 0.5 else []
    points = np.nan_to_num(draw_points(rng, (n, horizon, origins), quantiles, whole))
    return settings | c | dict(demand=draw_units(rng, (n, periods), whole), horizon=horizon, points=points, origin=first, lookahead_steps=looks,
                               errors=draw_errors(rng, (n, horizon, len(seeds)), whole), error_origins=seeds, start_step=int(rng.integers(0, periods)),
                               order_steps=min(origins, periods) if rng.random() < 0.5 else int(rng.integers(1, min(origins, periods) + 1)))


def draw_timeline(rng: np.random.Generator) -> dict:
    periods, lead, wrong = int(rng.integers(5, 60)), int(rng.integers(0, 4)), rng.random() < 0.05
    return dict(periods=periods, ending=int(rng.random() < 0.4), at=int(rng.integers(0, periods)), orders=int(rng.integers(0 if wrong else 1, 9)), lead_time=lead,
                calibration_origins=int(rng.integers(0 if wrong else 1, 30)), horizon=lead + int(rng.integers(0 if wrong else 1, 4)), review=2 if rng.random() < 0.03 else 1)


def draw_interval(rng: np.random.Generator) -> dict:
    statistic, unit, vector, whole = some(rng, *STATISTICS), some(rng, *UNITS), rng.random() < 0.2, rng.random() < 0.5
    rows, columns = int(rng.integers(1, 40)), 0 if vector else int(rng.integers(1, 30))
    shape = (rows, columns) if columns else (rows,)
    paired = rng.random() < 0.6
    panels = [draw_units(rng, shape, whole) - some(rng, 0, 2) for _ in range(1 + paired)]
    holes = [np.where(rng.random(shape) < some(rng, 0.0, 0.2, 0.9), some(rng, np.nan, np.inf), array) for array in panels]
    span = (columns or rows) if unit == "time" else 1
    relative, chance = int(paired and rng.random() < 0.5), rng.random()
    if paired and chance < 0.1:
        holes[1] = np.zeros(shape)
    elif paired and chance < 0.2:  # the baseline sums to 0 as a whole, but not in each draw
        steps = rng.poisson(6, shape)
        holes = [panels[0], steps - rng.permutation(steps.ravel()).reshape(shape)]
        statistic, relative = some(rng, "mean", "sum"), 1
    elif unit == "time" and chance > 0.65:  # only one period has values, so many draws have none. The sum of nothing is not 0
        holes[0] = np.where(np.arange(span) == rng.integers(span), panels[0], np.nan)
        statistic, relative = "sum", 0
    c = dict(values=holes[0], columns=columns, baseline=holes[1] if paired else [], relative=relative, statistic=STATISTICS.index(statistic),
             unit=UNITS.index(unit), groups=rng.integers(0, 6, rows) if unit == "group" else [], level=some(rng, 0.5, 0.8, 0.95), seed=int(rng.integers(2**31)),
             block_size=int(rng.integers(1, min(span, 9) + 1)), n_boot=some(rng, 1, 7, 100, 300), draws=[])
    size = span if unit == "time" else int(answer("interval", as_read("interval", c, KINDS))["counts"][1])
    if size:
        c["draws"] = np.random.default_rng(c["seed"]).integers(size, size=(c["n_boot"], -(-size // c["block_size"])))
    return c


def table(folder: Path, name: str, keys: pd.MultiIndex | None = None) -> pd.DataFrame:
    found = pd.read_csv(folder / name).set_index(KEYS, verify_integrity=True)
    return found if keys is None else found.loc[keys]


def read_vn2(folder: Path) -> dict:
    """The six orders of VN2 with the settings of `frozen-mase.json` in calibre, and the state of week 0."""
    sales = table(folder, "week_8_sales.csv")
    start = table(folder, "week_0_initial_state.csv", sales.index)
    codes = [pd.factorize(column, sort=True)[0] for _, column in table(folder, "week_0_master.csv", sales.index).reset_index()[LEVELS].items()]
    count, weeks = sales.shape
    return BLANK | dict(
        periods=weeks, starts=np.zeros(count, int), lengths=np.full(count, weeks), data=sales.fillna(0.0).to_numpy(float), attributes=codes, windows=[4, 13],
        validation_end=sales.columns.get_loc("2023-04-03"), validation_window=51, first_order=weeks - 9, orders=6, calibration_origins=104, horizon=3,
        on_hand=start["End Inventory"], in_transit=start[["In Transit W+1", "In Transit W+2"]], lead_time=2, holding=0.2, shortage=1.0, start_step=2, order_steps=6,
        policy=POLICIES.index("ProjectedOrderUpTo"), review=1, max_order=[], round_orders=1, lookahead_steps=1,
        method=METHODS.index("ConformalPID"), score=SCORES.index("Signed"), window=52, lr=0.05, ki=0.5, c_sat=5.0, scorecast_window=64, scorecast_min_history=3)


DRAWS = {"rollout": draw_rollout, "closed": draw_closed, "timeline": draw_timeline, "interval": draw_interval}


def label(kind: str, case: dict) -> str:
    member = {"rollout": lambda: POLICIES[case["policy"]], "closed": lambda: METHODS[case["method"]], "interval": lambda: UNITS[case["unit"]]}
    return f"{kind} {member[kind]()}" if kind in member else kind


def tolerance(kind: str, case: dict, name: str) -> float:
    if kind == "vn2" and name in ("coherent", "upper"):
        return SOLVE
    if kind == "closed" and name == "threshold":
        return fuzz_conformal.tolerance("steps", case, name)
    return EXACT if name in FLAGS else SUM


def main(program: str, folder: str, cases: str = "1000", seed: str = "0") -> int:
    rng = np.random.default_rng(int(seed))
    drawn = [("vn2", as_read("vn2", read_vn2(Path(folder).expanduser()), KINDS))]
    for turn in range(int(cases)):
        kind = TURNS[turn % len(TURNS)]
        case = as_read(kind, DRAWS[kind](rng), KINDS)
        while kind == "closed" and not unmoved(kind, case, answer, tolerance, CLOSED_SUMS):
            case = as_read(kind, DRAWS[kind](rng), KINDS)
        drawn.append((kind, case))
    return judge(program, KINDS, drawn, answer, label, tolerance)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
