"""The protocol of a measured program, the same as in `main.blood`: settings in JSON, a line for each timed step, a wait after `done`."""

import json
import sys
import time
from collections.abc import Callable

SLOW = 20.0
"""A call above that many seconds runs once, as in `main.blood`."""


def read_settings() -> dict:
    print("ready", flush=True)
    return json.loads(sys.argv[1])


def lap(step: str, start: float) -> float:
    spent = time.perf_counter() - start
    print(f"{step} {spent:.6f}", flush=True)
    return spent


def timed(step: str, function: Callable, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    lap(step, start)
    return result


def finish() -> None:
    print("done", flush=True)
    sys.stdin.readline()
