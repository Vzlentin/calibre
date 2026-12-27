"""The orders of the setup `averages` and what they cost, from the Python calibre.

    python reference.py FOLDER ORDERS

FOLDER holds the M5 files, ORDERS is the CSV file to write, in the layout of the program. The settings are those of `pipeline.blood`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from calibre import (BestPerStratum, ConformalPID, Hierarchy, InventoryState, MinTShrink, OrderResult, OrderStepper, Panel, PolicyStepper,
                     ProjectedOrderUpTo, Signed, WindowAverage, critical_ratio, replay, residual_window, rolling_forecasts, rollout)

ATTRIBUTES = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
LEVELS = ["state_id", "store_id", "cat_id", "dept_id", ("state_id", "cat_id"), ("state_id", "dept_id"), ("store_id", "cat_id"),
          ("store_id", "dept_id"), "item_id", ("item_id", "state_id")]
REVIEW, LEAD_TIME, HORIZON, ORDERS, CALIBRATION, WINDOWS, HOLDING, SHORTAGE = 7, 14, 21, 8, 52, (28, 91), 0.2, 1.0


class Weekly(OrderStepper):
    """The orders of `policy` on every seventh day, and none on the others."""

    def __init__(self, policy: PolicyStepper) -> None:
        self.policy = policy

    def step(self, t: int, state: InventoryState) -> OrderResult:
        if t % REVIEW == 0:
            return self.policy.step(t // REVIEW, state)
        return OrderResult(np.zeros(state.n_bottom, np.float32), np.zeros(state.n_bottom, bool))


def main(folder: str, target: str) -> None:
    sales = pd.read_csv(Path(folder) / "sales_train_evaluation.csv")
    days = [name for name in sales if name.startswith("d_")]
    dates = pd.DatetimeIndex(pd.read_csv(Path(folder) / "calendar.csv", parse_dates=["date"])["date"][: len(days)])
    units, count = sales[days].to_numpy(np.float32), len(sales)
    starts = np.where((units > 0).any(axis=1), (units > 0).argmax(axis=1), len(days) - 1)
    names = (sales.item_id + "_" + sales.store_id).to_numpy(str)
    bottoms = Panel(names, dates, "D", np.concatenate([row[s:] for row, s in zip(units, starts)]), np.append(0, np.cumsum(len(days) - starts)), starts)
    tree = Hierarchy.from_attributes(sales[ATTRIBUTES].set_index(names), LEVELS, series=names)
    truth = tree.aggregate(bottoms)

    origins = len(days) - 1 - HORIZON - REVIEW * np.arange(CALIBRATION + ORDERS)[::-1]
    models = rolling_forecasts(truth, [WindowAverage(window, min_samples=0) for window in WINDOWS], dates[origins], HORIZON)
    mixed = BestPerStratum(loss="rmse").combine(models, truth, strata=tree.level)
    nodes = MinTShrink().reconcile(mixed, tree, residuals=residual_window(mixed, truth, dates[origins[:CALIBRATION]]))
    policy = ProjectedOrderUpTo(LEAD_TIME, REVIEW, round_orders=True)
    bounds = replay(nodes, truth, target=policy.target, level=float(critical_ratio(HOLDING, SHORTAGE)), calibrator=ConformalPID(score=Signed()))
    stepper = PolicyStepper(policy, bounds.point[:count, :, -ORDERS:], bounds.upper[:count, :, -ORDERS:], nodes.points[:count, :, -ORDERS:])

    first = origins[CALIBRATION]
    week = np.round(units[:, first + 1 - 4 * REVIEW : first + 1].sum(axis=1, dtype=float) / 4)
    in_transit = np.zeros((count, LEAD_TIME))
    in_transit[:, ::REVIEW] = week[:, None]
    done = rollout(InventoryState(week, in_transit), units[:, first + 1 :], Weekly(stepper), holding=HOLDING, shortage=SHORTAGE, order_steps=ORDERS * REVIEW)
    orders = done.orders[:, : ORDERS * REVIEW : REVIEW].astype(int)
    # From the arrival of the first order on: the stock of the last day of each week, and the lost sales of each day.
    holding = sum(day.holding_cost.astype(float) for day in done.settlements[LEAD_TIME + REVIEW - 1 :: REVIEW])
    shortage = sum(day.shortage_cost.astype(float) for day in done.settlements[LEAD_TIME:])
    rows = zip(names, holding, shortage, orders, strict=True)
    Path(target).write_text("".join(f"averages,{name},{held},{lost},{','.join(map(str, row))}\n" for name, held, lost, row in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
