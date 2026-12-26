# Calibre

Forecasting and conformal prediction for panels of time series, written from scratch in
[Blood](https://blood-lang.org). No Nixtla, no NumPy, no Python at run time.

This branch is a rewrite of the Python library on `main`. It's early, and Blood itself is pre-alpha.

## What works

| | |
|---|---|
| Data | `Panel` with series of different lengths, `Hierarchy` from attributes |
| Forecasts | `SeasonalNaive`, `WindowAverage`, `Ar1`, `SeasonalArima` for ARIMA(1,0,1)(0,1,0) with a constant, `BootstrapEnsemble` |
| Global models | `GlobalForecaster` trains any regressor on lags, rolling and expanding means, date features, covariates and scaled series, with refits and pools |
| Boosted trees | `Booster`, a regressor on histograms with missing values, for the squared, Poisson, Tweedie and quantile loss |
| Model choice | `BestPerStratum`, `FrozenBestPerStratum`, `ExpWeights` |
| Reconciliation | bottom-up, `Ols`, `WlsStruct`, `WlsVar`, `MinTShrink`, for forecasts and their errors |
| Conformal | rolling split, also on pools of nodes, NexCP, EnbPI, SPCI, delayed ACI, DtACI, conformal PID, quantile tracking and risk control, per step or on spans of steps, with a level per node, a seed from the errors of a fit, and the guarantee of each method |
| Scores | one-sided, symmetric or asymmetric on point forecasts, CQR and quantile curves on quantile forecasts, and the pinball loss |
| Censored sales | Kaplan-Meier split and ACI, online risk control and Bellman conformal inference, with score scales and pools of nodes |
| Inventory | order-up-to and projected order-up-to policies, rollouts with lost sales, also in a closed loop where the bounds learn from the sales that the orders allow, backtest timelines, bootstrap intervals |

```rust
let panel = calibre.Panel.new(move series, periods, move data, move indptr, move starts)?
let hierarchy = calibre.Hierarchy.from_attributes(panel.series, attributes, levels: [[0], [1], [0, 1]])?
let truth = hierarchy.aggregate(panel)?

let forecasts = calibre.forecast(panel, calibre.SeasonalNaive { season: 7 }, origins, 28)?
let nodes = calibre.reconcile(forecasts, calibre.BottomUp {}, hierarchy)?

// 90% upper bound on the total of the next 7 days, at every origin
let week = calibre.Target.Span { first: 1, last: 7 }
let bounds = calibre.replay(nodes, calibre.RollingSplit { window: 28 }, truth, target: week, level: [0.9])?
bounds.of(0, .Upper)
```

A stockout hides demand, so its sales are only a lower limit. Give the flags of those days to
`Panel.with_censored`, and a `Law` to `replay`. It works next to the method, so `RollingSplit` becomes KMSplit, and `Aci`
becomes KMACI:

```rust
let demand = calibre.replay(nodes, calibre.RollingSplit {}, truth, target: week, level: [0.9], law: .Some(calibre.Law {}))?
```

A bound only reads the targets that were complete at its origin.

In production, a `CalibratorStepper` gives the same thresholds one origin at a time. A score can come late, come
early, change, or never come. NexCP, EnbPI, SPCI and risk control only run in `replay`:

```rust
let targets = calibre.TargetForecasts { points: move points, delays: move delays, origins: move origins }
let stepper = calibre.CalibratorStepper.new(move targets, calibre.RollingSplit { window: 28 }, [0.9], .Signed)?
stepper.record(j, 0, scores, censored)?   // the scores of the target of origin j, column 0
let thresholds = stepper.step()?
```

## Accuracy

`Booster` on the features of `GlobalForecaster`, against LightGBM and XGBoost on the same features. Lower is better.

| | Blood | LightGBM, XGBoost | |
|---|---:|---:|---:|
| M5, 28 days ahead, WRMSSE | 0.6081 | 0.6590 | -7.7% |
| M5, 1 day ahead, RMSE | 1.9426 | 1.9388 | +0.2% |
| M5, 1 day ahead, Tweedie deviance | 1.4158 | 1.4154 | +0.0% |
| VN2, inventory cost, squared loss | 5169 | 5148 | +0.4% |
| VN2, inventory cost, Tweedie and Poisson loss | 6502 | 6526 | -0.4% |

M5 is all 30,490 series at 3 cutoffs, with a Tweedie loss. The 28-day score is a mean over 5 seeds, and
LightGBM alone is the reference. Its bin for zero has an edge next to 0, so a forecast of 0.3 counts as a sale
when the next day reads it. `Booster` puts that edge at 0.5, and its forecasts drift less.

The VN2 cost is a mean over 120 seeds, and chance alone moves the difference by up to 0.4%.

One fit and forecast of M5 takes about a minute on an M5 Pro: 23.5 million rows, 20 features, 600 trees of 128 leaves.

`SeasonalArima` is compared with the ARIMA of statsforecast on 500 random series, by `./repro.py models --cases 2000`.
For 98% of them, every forecast is within 2% of the mean level of the series. The average error is within 0.2% of
that of statsforecast, above or below it with the draw of the series.

## VN2, from the sales to the orders

`vn2.main` runs the whole pipeline on the VN2 inventory competition, 599 series and 165 weeks. It reads the CSV files,
forecasts every node, reconciles, bounds the demand, and places six weekly orders.
[`vn2/pipeline.blood`](vn2/pipeline.blood) shows how to put the library together.

```sh
blood build vn2.main -o ./vn2bin
./vn2bin ~/data/vn2                              # print the cost
./vn2bin ~/data/vn2 orders.csv --setup trees     # also write the orders
```

Each level of the hierarchy takes one model. With `averages`, the default, it picks from window averages of 4 and 13 weeks.
With `trees`, it can also pick a `Booster` with a Tweedie loss.

| | Holding | Shortage | Total | From the third week on | Run time |
|---|---:|---:|---:|---:|---:|
| `averages` | 2977.20 | 2313.00 | 5290.20 | 4376.40 | 0.01 s |
| `averages`, Python calibre | 2977.20 | 2313.00 | 5290.20 | 4376.40 | |
| `trees` | 3343.00 | 1728.00 | 5071.00 | 4157.20 | 2.1 s |

The cost covers the 8 weeks from 2024-04-15. The first two sell what was already in transit, so the orders only drive the
cost from the third week on. The VN2 rows of `Accuracy` are that last cost too, but for other models, other
reconcilers and a mean over 120 seeds, so they don't compare with this table.

`trees` is one seed. Seeds 0 to 6 give a total between 5071 and 5093. The run time is the median of 15 runs of the whole
program on an M5 Pro.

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

## License

[MIT](LICENSE)
