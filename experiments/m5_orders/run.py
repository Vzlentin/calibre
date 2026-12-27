#!/usr/bin/env python3
"""Run the M5 experiment, and print the tables of the README.

    ./run.py             build the program and run it on all of M5, with all the threads
    ./run.py one         the same with one thread
    ./run.py check       compare the orders and the costs of 300 series with the Python calibre, and look for orders that read a later sale
    ./run.py tables      print the tables again, with the fastest run of each kind

M5 is in `--data`, and the checkout of the Python calibre in `--calibre`. A program that runs for 15 minutes is stopped.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
PROGRAM = DIST / "m5orders"
SALES, OTHERS = "sales_train_evaluation.csv", ("calendar.csv", "sell_prices.csv")
LABELS, SAMPLE, MOST_SECONDS = 5, 300, 900
SAME_COST = 0.1
"""Costs that differ by less are the same: a unit in stock costs 0.2, and the program adds in float32."""


def build() -> None:
    DIST.mkdir(exist_ok=True)
    subprocess.run(["blood", "build", "m5_orders.main", "-o", PROGRAM], cwd=HERE, check=True)


def run_program(*args: Path, env: dict[str, str] | None = None) -> tuple[str, float | None]:
    """What the program prints, and its peak memory in GB. macOS compresses pages, and only the footprint counts these."""
    timer = ["/usr/bin/time", "-l"] if sys.platform == "darwin" else []
    # Its own group, so that the time limit also stops the program below `time`.
    with subprocess.Popen([*timer, PROGRAM, *args], env=os.environ | (env or {}), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as process:
        try:
            out, err = process.communicate(timeout=MOST_SECONDS)
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            raise
    if process.returncode:
        sys.exit(err)
    peak = re.search(r"(\d+)\s+peak memory footprint", err)
    return out, int(peak[1]) / 1e9 if peak else None


def measure(data: Path, name: str, env: dict[str, str]) -> None:
    load = os.getloadavg()[0]
    out, peak = run_program(data, env=env)
    found = json.loads(out)
    found |= {"load": load, "peak": peak or max(stage["peak"] for stage in found["stages"])}
    path = DIST / f"{name}.json"
    before = json.loads(path.read_text()) if path.exists() else {}
    # Other programs only add time, so the fastest run with these results stays.
    if any(before.get(key) != found[key] for key in ("rows", "silence")) or seconds(before) > seconds(found):
        path.write_text(json.dumps(found, indent=2) + "\n")


def seconds(run: dict) -> float:
    return sum(stage["seconds"] for stage in run["stages"])


def tables() -> None:
    runs = {name: json.loads(path.read_text()) for name in ("all", "one") if (path := DIST / f"{name}.json").exists()}
    if not runs:
        sys.exit("there is no run to print: start with ./run.py")
    one = next(iter(runs.values()))
    print(f"{one['series']:,} series, {one['nodes']:,} nodes\n")
    print("| Setup | Holding | Shortage | Total | Against the plain rule | Bounds that hold | Days without stock |\n|---|---:|---:|---:|---:|---:|---:|")
    for i, row in enumerate(one["rows"]):
        total, change = row["total"], row["change"]
        against = f"{change['estimate']:+.1f}% ({change['lower']:+.1f}% to {change['upper']:+.1f}%)" if i else ""
        print(f"| {row['setup']} | {row['holding']:,.0f} | {row['shortage']:,.0f} | {total['estimate']:,.0f} ({total['lower']:,.0f} to {total['upper']:,.0f}) "
              f"| {against} | {row['covered']:.1%} | {row['empty']:.1%} |")
    print(f"\nForecasts at the orders that come from the trees: {min(one['rows'][-1]['last_model']):.0%} or more at each level")
    print(f"Days that look like stockouts: {one['silence']['days']:.1%} of the days, {one['silence']['units']:.1%} of the units")
    titles = {"all": "All threads", "one": "One thread"}
    print("\n| Stage, in seconds | " + " | ".join(titles[name] for name in runs) + " |\n|---|" + "---:|" * len(runs))
    for stages in zip(*(run["stages"] for run in runs.values()), strict=True):
        print(f"| {stages[0]['name']} | " + " | ".join(f"{s['seconds']:.2f}" for s in stages) + " |")
    print("| **total** | " + " | ".join(f"{seconds(run):.1f}" for run in runs.values()) + " |")
    print("| **peak memory** | " + " | ".join(f"{run['peak']:.1f} GB" for run in runs.values()) + " |")
    print("| load of the machine before | " + " | ".join(f"{run['load']:.0f}" for run in runs.values()) + " |")


def sample(data: Path, folder: Path, last: int | None = None) -> Path:
    """The files of `SAMPLE` series. The sales after the day `last` are other ones."""
    folder.mkdir()
    header, *rows = (data / SALES).read_text().splitlines()
    rows = [rows[i * len(rows) // SAMPLE].split(",") for i in range(SAMPLE)]
    if last is not None:
        rows = [row[: LABELS + last + 1] + [str(3 * int(x) + 7) for x in row[LABELS + last + 1 :]] for row in rows]
    (folder / SALES).write_text("\n".join([header, *map(",".join, rows)]) + "\n")
    for name in OTHERS:
        (folder / name).symlink_to((data / name).resolve())
    return folder


class Placed(NamedTuple):
    """The orders of a series, and their holding and shortage cost."""

    orders: list[int]
    costs: list[float]


def place(folder: Path) -> tuple[list[int], dict[tuple[str, str], Placed]]:
    """The days that order, as positions in the sales, and what each setup orders for each series."""
    target = folder / "orders.csv"
    out, _ = run_program(folder, target)
    return json.loads(out)["order_days"], read_placed(target)


def read_placed(path: Path) -> dict[tuple[str, str], Placed]:
    rows = (line.split(",") for line in path.read_text().splitlines())
    return {(setup, series): Placed([int(x) for x in orders], [float(holding), float(shortage)]) for setup, series, holding, shortage, *orders in rows}


def check(data: Path, calibre: Path) -> bool:
    """True when both proofs hold."""
    with tempfile.TemporaryDirectory() as root:
        whole = sample(data, Path(root) / "whole")
        days, found = place(whole)
        subprocess.run(["uv", "run", "--project", calibre, "--frozen", "python", HERE / "reference.py", whole, whole / "calibre.csv"], check=True)
        want = read_placed(whole / "calibre.csv")
        have = {key: row for key, row in found.items() if key[0] == "averages"}
        same = len(want) == SAMPLE and have.keys() == want.keys()
        if not same:
            print(f"averages: {len(have)} series, and the Python calibre has {len(want)}: they must be the same {SAMPLE}")
        else:
            orders = sum(have[key].orders != row.orders for key, row in want.items())
            costs = sum(any(abs(a - b) >= SAME_COST for a, b in zip(have[key].costs, row.costs, strict=True)) for key, row in want.items())
            print(f"averages: {len(have)} series, {orders} with other orders and {costs} with other costs than the Python calibre")
            same = orders == costs == 0
        early, moved = 0, set()
        for k, day in enumerate(days):
            _, other = place(sample(data, Path(root) / f"after{k}", day))
            early += sum(row.orders[: k + 1] != other[key].orders[: k + 1] for key, row in found.items())
            moved |= {key[0] for key, row in found.items() if row.orders[k + 1 :] != other[key].orders[k + 1 :]}
        print(f"other sales after each of the {len(days)} orders: {early} earlier orders move, and later ones move in {len(moved)} of the 3 setups")
    return same and early == 0 and len(moved) == 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", default="all", choices=("all", "one", "check", "tables"))
    parser.add_argument("--data", type=Path, default=Path("~/data/m5"), help="folder with the M5 files")
    parser.add_argument("--calibre", type=Path, default=Path(os.environ.get("CALIBRE_PYTHON", "~/Dev/calibre")), help="checkout of the Python calibre")
    args = parser.parse_args()
    data, calibre = args.data.expanduser().resolve(), args.calibre.expanduser().resolve()
    if args.step != "tables":
        build()
    if args.step == "check":
        return 0 if check(data, calibre) else 1
    if args.step != "tables":
        measure(data, args.step, {"BLOOD_THREADS": "1"} if args.step == "one" else {})
    tables()
    return 0


if __name__ == "__main__":
    sys.exit(main())
