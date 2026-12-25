# Calibre

Forecasting and conformal prediction for panels of time series, written from scratch in
[Blood](https://blood-lang.org). No Nixtla, no NumPy, no Python at run time.

This branch is a rewrite of the Python library on `main`. It's early, and Blood itself is pre-alpha.

## What works

| | |
|---|---|
| Data | `Panel` with series of different lengths, `Hierarchy` from attributes |
| Forecasts | `SeasonalNaive`, `WindowAverage`, combined with `ExpWeights` |
| Reconciliation | bottom-up |
| Conformal | rolling split and delayed ACI, one-sided or symmetric, per step or on a span of steps |

```rust
let panel = calibre.Panel.new(move series, periods, move data, move indptr, move starts)?
let hierarchy = calibre.Hierarchy.from_attributes(panel.series, attributes, [[0], [1], [0, 1]], true)?
let truth = hierarchy.aggregate(panel)?

let model = calibre.Model.SeasonalNaive { season: 7 }
let nodes = calibre.bottom_up(model.forecast(panel, origins, 28)?, hierarchy)?

// 90% upper bound on the total of the next 7 days, at every origin
let week = calibre.Target.Span { first: 1, last: 7 }
let bounds = calibre.replay(nodes, truth, week, 0.9, .Signed, .Split { window: 28 })?
bounds.of(0, .Upper)
```

A bound only reads the targets that were complete at its origin.

## Speed

All of M5: 42,840 nodes, 64 origins, 28 steps, on an M5 Pro. Median of 5 runs.

| | Python calibre | Blood | Blood, 1 thread |
|---|---:|---:|---:|
| Seasonal naive, bottom-up, 2 split calibrations | 6.60 s | 0.38 s | 1.54 s |
| 2 models, `ExpWeights`, bottom-up, ACI | 1.88 s | 0.11 s | 0.65 s |

The outputs are bit-identical. The Python version runs mostly on one core, and part of the gap is
the algorithm: Blood slides a sorted window where NumPy sorts at every origin. Per-stage times are in
[`results/`](results).

## Run it

You need Blood 0.0.22, and Clang 16 or newer on Linux.

```sh
./repro.py build            # check, test, lint, compile
./m5bench ~/data/m5         # time M5, from the folder with sales_train_evaluation.csv
```

`./repro.py all` also fuzzes and times it against the Python library. That needs a version of it that
isn't public yet.

## Next

Our own models to replace the Nixtla ones: lag features, gradient boosting and ARIMA. Then Kaplan-Meier and
Bellman conformal inference for censored sales. MinT, conformal PID and ordering policies come after.

## License

[MIT](LICENSE)
