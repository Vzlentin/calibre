"""The file format of `cases.models`, which runs the forecasting models of the Blood core.

    PROGRAM INPUT OUTPUT

Both files hold little-endian 32-bit words. INPUT is the number of cases, then each case: its kind as one
u32, then the fields of `KINDS[kind]` in order.

- `count`: one u32
- `counts`: the length, then u32 values
- `real`, `reals`: float32 bits, `reals` after its length
- `milli`, `millis`: one u32, a thousandth of the value, `millis` after its length

The other checks write their own `kinds` in this format. OUTPUT is one array per case, its length then float32 bits.

- `panel`: forecasts `[M, S, H, O]` of a global model on lag features. It behaves as `MLForecastEngine` in calibre.
- `matrix`: predictions `[rows of test]` of one boosted model fitted on a plain table.
- `sarima`: forecasts `[H]` of ARIMA(1,0,1)(0,1,0) with a constant.

The columns of a panel model are, in order: the covariates, the lags, the lag transforms, the date features.
"""

import numpy as np

MODEL = {
    "loss": "counts",       # [M], an index of LOSSES
    "power": "reals",       # [M], variance power of tweedie or level of quantile
    "trees": "counts",      # [M]
    "rate": "reals",        # [M], learning rate
    "leaves": "counts",     # [M], most leaves of a tree, 0 is no limit
    "depth": "counts",      # [M], most splits above a leaf, 0 is no limit
    "min_leaf": "counts",   # [M], fewest rows of a leaf
    "rows": "reals",        # [M], share of the rows drawn for each tree
    "columns": "reals",     # [M], share of the columns drawn for each tree
    "l2": "reals",          # [M]
    "seed": "count",
}
LOSSES = ("squared", "poisson", "tweedie", "quantile", "probe")
"""`probe` is no booster: see `Probe` in `reference.py`. It makes every feature and every fit window visible."""
FREQS = ("D", "W-MON", "MS")
DATES = ("week", "month", "dayofweek", "dayofyear", "quarter", "year", "day")
KINDS = {
    "panel": {
        "freq": "count",            # an index of FREQS
        "days": "counts",           # [T + H], date of each period as days since 1970-01-01, past the panel too
        "horizon": "count",
        "starts": "counts",         # [S], first period of each series
        "lengths": "counts",        # [S]
        "data": "reals",            # the series one after another
        "history": "reals",         # as data: what a prediction reads. Empty is data
        "origins": "counts",        # [O]
        "frozen": "count",          # 1 trains once at the first origin, and refit_every is not used
        "refit_every": "count",
        "fit_periods": "count",     # 0 is None, as in the next two
        "lookback": "count",
        "max_history": "count",
        "lags": "counts",
        "transform_lags": "counts",     # one rolling or expanding mean per item
        "transform_windows": "counts",  # 0 is an expanding mean
        "dates": "counts",          # indices of DATES
        "covariates": "reals",      # [K, S, T + H]
        "scaled": "count",          # 1 standardizes each series (LocalStandardScaler)
        "dropna": "count",
        "count_targets": "count",
        "pools": "counts",          # [S], empty without pools, 0 is a series in no pool
        **MODEL,
    },
    "matrix": {"shape": "counts", "x": "reals", "y": "reals", "test": "reals", **MODEL},  # shape is [rows, columns]
    "sarima": {"season": "count", "horizon": "count", "y": "reals"},
}


def pack(kind: str, case: dict, kinds: dict = KINDS) -> bytes:
    parts = [np.array([list(kinds).index(kind)], "<u4").tobytes()]
    for name, form in kinds[kind].items():
        value = np.ravel(case[name])
        if form.startswith("milli"):
            value = np.rint(np.asarray(value, float) * 1000)
        if form.endswith("s"):
            parts.append(np.array([value.size], "<u4").tobytes())
        parts.append(value.astype("<f4" if form.startswith("real") else "<u4").tobytes())
    return b"".join(parts)


def write(path, cases: list[tuple[str, dict]], kinds: dict = KINDS) -> None:
    with open(path, "wb") as out:
        out.write(np.array([len(cases)], "<u4").tobytes())
        for kind, case in cases:
            out.write(pack(kind, case, kinds))


def unpack(words: np.ndarray, at: int = 0, kinds: dict = KINDS) -> tuple[str, dict, int]:
    """The case at word `at`, and the word after it."""
    kind, case, at = list(kinds)[words[at]], {}, at + 1
    for name, form in kinds[kind].items():
        size, at = (int(words[at]), at + 1) if form.endswith("s") else (1, at)
        value, at = words[at : at + size], at + size
        value = value.view("<f4") if form.startswith("real") else value.astype(np.int64)
        if form.startswith("milli"):
            value = value / 1000
        case[name] = value if form.endswith("s") else value[0].item()
    return kind, case, at


def read(path, kinds: dict = KINDS) -> list[tuple[str, dict]]:
    words, at, cases = np.fromfile(path, "<u4"), 1, []
    for _ in range(int(words[0])):
        kind, case, at = unpack(words, at, kinds)
        cases.append((kind, case))
    return cases


def write_answers(path, answers: list[np.ndarray]) -> None:
    with open(path, "wb") as out:
        for answer in answers:
            out.write(np.array([answer.size], "<u4").tobytes() + np.ravel(answer).astype("<f4").tobytes())


def read_answers(path, count: int) -> list[np.ndarray]:
    words, at, answers = np.fromfile(path, "<u4"), 0, []
    for _ in range(count):
        size = int(words[at]) if at < len(words) else 0
        answers.append(words[at + 1 : at + 1 + size].view("<f4"))
        at += 1 + size
    if at != len(words):
        raise SystemExit(f"the output has {len(words)} words, expected {at}")
    return answers
