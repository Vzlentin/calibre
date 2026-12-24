"""Compare the raw outputs of the two programs, value by value: `python compare.py PYTHON BLOOD`."""

import sys
from pathlib import Path

import numpy as np

left, right = map(Path, sys.argv[1:])
names = sorted(path.name for path in left.glob("*.f32"))
assert names == sorted(path.name for path in right.glob("*.f32")), "the two programs wrote different files"
failed = False
for name in names:
    a, b = (np.memmap(folder / name, dtype="<f4", mode="r") for folder in (left, right))
    if a.shape != b.shape:
        print(f"{name:22s} SHAPES DIFFER {a.shape} {b.shape}")
        failed = True
        continue
    same = differ = 0
    worst = 0.0
    for at in range(0, len(a), 1 << 24):
        x, y = a[at : at + (1 << 24)], b[at : at + (1 << 24)]
        equal = (x == y) | (np.isnan(x) & np.isnan(y))
        same += int(equal.sum())
        if not equal.all():
            x, y = x[~equal].astype(float), y[~equal].astype(float)
            differ += len(x)
            worst = max(worst, float(np.nanmax(np.abs(x - y) / np.maximum(np.abs(x), 1e-9))))
            worst = np.inf if (np.isnan(x) != np.isnan(y)).any() else worst
    print(f"{name:22s} {same + differ:>12,} values  {differ:>9,} differ" + (f"  largest relative gap {worst:.1e}" if differ else ""))
    failed = failed or worst > 1e-5
sys.exit(int(failed))
