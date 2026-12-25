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
| Conformal | rolling split, also on pools of nodes, NexCP, EnbPI, SPCI, delayed ACI, DtACI, conformal PID, quantile tracking and risk control, per step or on spans of steps, with a level per node, a seed from the errors of a fit, and the guarantee of each method |
| Scores | one-sided, symmetric or asymmetric on point forecasts, CQR and quantile curves on quantile forecasts, and the pinball loss |
| Censored sales | Kaplan-Meier split and ACI, online risk control and Bellman conformal inference, with score scales and pools of nodes |
| Inventory | order-up-to and projected order-up-to policies, rollouts with lost sales, backtest timelines, bootstrap intervals |

```rust
let panel = calibre.Panel.new(move series, periods, move data, move indptr, move starts, .None)?
let hierarchy = calibre.Hierarchy.from_attributes(panel.series, attributes, [[0], [1], [0, 1]], true)?
let truth = hierarchy.aggregate(panel)?

let model = calibre.Model.SeasonalNaive { season: 7 }
let nodes = calibre.bottom_up(model.forecast(panel, origins, 28)?, hierarchy)?

// 90% upper bound on the total of the next 7 days, at every origin
let week = calibre.Target.Span { first: 1, last: 7 }
let levels = Vec.filled<f64>(nodes.count, 0.9)
let bounds = calibre.replay(nodes, truth, week, levels, .Signed, .Split { window: 28 })?
bounds.of(0, .Upper)
```

A stockout hides demand, so its sales are only a lower limit. Give `Panel.new` the flags of those days
instead of `.None`, and use a method that knows about them:

```rust
let law = calibre.Law { window: 52 }
let method = calibre.Calibrator.Censored { law: move law, method: .KmSplit { cap: false } }
let demand = calibre.replay(nodes, truth, week, levels, .Signed, method)?
```

A bound only reads the targets that were complete at its origin.

In production, a `Stepper` gives the same thresholds one origin at a time. A score can come late, come
early, change, or never come. NexCP, EnbPI, SPCI and risk control only run in `replay`:

```rust
let columns = calibre.Columns { points: move points, delays: move delays, origins: move origins }
let stepper = calibre.Stepper.new(columns, levels, .Signed, .Split { window: 28 })?
stepper.record(j, 0, scores, censored)?   // the scores of the target of origin j, column 0
let thresholds = stepper.step(o)?
```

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

Our own models to replace the Nixtla ones: lag features, gradient boosting and ARIMA. MinT comes
after.

## License

[MIT](LICENSE)
