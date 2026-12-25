"""What the checks of conformal, reconcile and inventory share: a stand-in program, and a judge of a program.

A check has a dictionary `kinds` in the format of `model_cases.py`, and a function `answer(kind, case)` that
gives the named arrays of the Python calibre. The answer of a program is these arrays one after the other.
A case that calibre refuses has an empty answer.
"""

import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from calibre import Panel
from model_cases import pack, read, read_answers, unpack, write, write_answers

EXACT = 0.0
"""The same 32 bits."""
SUM = 1e-5
"""Two orders of a sum are both right."""

Answer = Callable[[str, dict], dict[str, np.ndarray]]


def some(rng: np.random.Generator, *options):
    """One of the options, which can have any type."""
    return options[int(rng.integers(len(options)))]


def names(count: int) -> np.ndarray:
    return np.array([f"s{100000 + i}" for i in range(count)])


def calendar(periods: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=periods, freq="D")


def panel(c: dict) -> Panel:
    """The panel of a case with `periods`, `starts`, `lengths`, `data`, and maybe `censored`."""
    flags = c.get("censored", ())
    return Panel(names(len(c["starts"])), calendar(c["periods"]), "D", c["data"], np.append(0, np.cumsum(c["lengths"])), c["starts"],
                 np.asarray(flags) > 0 if len(flags) else None)


def as_read(kind: str, case: dict, kinds: dict) -> dict:
    """The case that a program reads, after the rounding of the file."""
    return unpack(np.frombuffer(pack(kind, case, kinds), "<u4"), 0, kinds)[1]


def flat(answer: dict[str, np.ndarray]) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.concatenate([np.ravel(value).astype(np.float32) for value in answer.values()] or [np.zeros(0, np.float32)])


def stand_in(kinds: dict, answer: Answer) -> None:
    """Take the arguments of the Blood program, and answer with calibre."""
    write_answers(sys.argv[2], [flat(answer(kind, case)) for kind, case in read(sys.argv[1], kinds)])


def misses(have: np.ndarray, want: np.ndarray, tolerance: float) -> np.ndarray:
    """Where `have` is wrong. A tolerance other than `EXACT` and `SUM` is a share of the largest value of the array."""
    same = (have == want) | (np.isnan(have) & np.isnan(want))
    if tolerance == EXACT:
        return ~same
    if tolerance == SUM:
        return ~(same | np.isclose(have, want, rtol=SUM, atol=SUM))
    finite = np.abs(want[np.isfinite(want)])
    return ~(same | np.isclose(have, want, rtol=0, atol=tolerance * float(finite.max(initial=0.0))))


def judge(program: str, kinds: dict, cases: list[tuple[str, dict]], answer: Answer, label: Callable[[str, dict], str],
          tolerance: Callable[[str, dict, str], float]) -> int:
    """Run `program` on `cases`, print one line per label, and return 1 when a value is wrong."""
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in", Path(folder) / "out"
        write(source, cases, kinds)
        start = time.perf_counter()
        subprocess.run([*program.split(), source, target], check=True)
        print(f"{len(cases)} cases in {time.perf_counter() - start:.1f} s")
        got = read_answers(target, len(cases))
    count, values, refused, wrong, first = Counter(), Counter(), Counter(), Counter(), {}
    for number, ((kind, case), have) in enumerate(zip(cases, got, strict=True)):
        key, want = label(kind, case), answer(kind, case)
        size, at = len(flat(want)), 0
        count[key], values[key], refused[key] = count[key] + 1, values[key] + size, refused[key] + (not want)
        if have.size != size:
            wrong[key] += max(size, 1)
            first.setdefault(key, f"case {number} has {have.size} values, expected {size}")
            continue
        for name, array in want.items():
            array = flat({name: array})
            part, at = have[at : at + array.size], at + array.size
            bad = misses(part, array, tolerance(kind, case, name))
            wrong[key] += int(bad.sum())
            if bad.any():
                i = int(np.argmax(bad))
                first.setdefault(key, f"case {number}: {name}[{i}] is {part[i]}, expected {array[i]}")
    for key in sorted(count):
        print(f"{key:28s} {count[key]:>5} cases  {refused[key]:>4} refused  {values[key]:>10,} values  {wrong[key]:>8,} wrong  {first.get(key, '')}")
    return int(sum(wrong.values()) > 0)
