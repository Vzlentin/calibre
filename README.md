# Calibre

Forecasts, conformal bounds and stock orders for panels of time series, written from scratch in
[Blood](https://blood-lang.org). No Nixtla, no NumPy, no Python at run time.

How much coffee and tea will the shop sell in the next two weeks, at most?

```rust
namespace first

/// How much coffee and tea will the shop sell in the next two weeks, at most?
pub fn main() needs { std.sys.Stdio } fails { calibre.Invalid, std.sys.IoError } {
    provide { std.tasks.PoolTasks } {
        // The units sold each week, oldest first.
        let sales = calibre.Panel.complete(["coffee", "tea"], [
            52.0, 47.0, 55.0, 61.0, 49.0, 50.0, 58.0, 46.0, 53.0, 57.0, 48.0, 54.0, 51.0, 56.0, 60.0, 47.0
            18.0, 22.0, 17.0, 25.0, 20.0, 19.0, 23.0, 16.0, 21.0, 24.0, 18.0, 20.0, 22.0, 19.0, 26.0, 21.0
        ])?

        // From each of the last 12 weeks, forecast the 2 weeks after it.
        let forecasts = calibre.forecast(sales, calibre.WindowAverage { window: 4 }, sales.last_periods(12), 2)?

        // The errors so far give the bound: 4 times out of 5, the total of the two weeks stays under it.
        let bounds = calibre.replay(forecasts, calibre.RollingSplit {}, sales, target: .Span { first: 1, last: 2 }, level: [0.8])?

        for s in 0..sales.count() {
            std.sys.Stdio.write_out("${sales.series()[s]}: at most ${bounds.last(s, .Upper)} in the next two weeks\n")?
        }
    }
}
```

You need Blood 0.0.22, and Clang 16 or newer on Linux. Run every command from the root of this repository.

```sh
blood run first.main
```

```text
coffee: at most 115.5 in the next two weeks
tea: at most 50.0 in the next two weeks
```

The bounds come from the errors of the past forecasts. That is conformal prediction, and it works with any model.

| You have | Start from |
|---|---|
| sales | the program above |
| a file with a row per product and day | `calibre.Panel.from_rows`, which takes the rows in any order |
| forecasts from another tool | `calibre.Forecasts.from_rows`, then `replay` as above |
| sales and a stock, and you want to know what to order | [Order every Monday](#order-every-monday) |
| a rule of your own, or the bounds of another tool | `to_bounds`, which takes forecasts as bounds, then `policy.order` |
| forecasts of many products, and an order for some of them | `bounds.only`, which cuts the forecasts too, then `policy.order` |
| a method of your own | [Add a method](#add-a-method) |

The whole pipeline is five verbs: `forecast`, `combine`, `reconcile`, `replay` and `rollout`.
[`core/package.blood`](core/package.blood) says what each one does, and defines the words and the letters of the docs.
[`vn2/pipeline.blood`](vn2/pipeline.blood) runs all five, from the sales to the orders.
[`experiments/m5_orders`](experiments/m5_orders) does the same on all of M5.
[`experiments/nixtla`](experiments/nixtla) compares the speed, the memory and the answers with the Nixtla stack.
[`examples/weekly`](examples/weekly/weekly.blood) is a backtest of a shop that sells each day and orders every Monday.

Your own program needs no clone of this repository. Start it in any folder, and put the code above in its `main.blood`, with
`namespace my_shop`:

```sh
blood new my_shop && cd my_shop
blood pkg add github:Vzlentin/calibre --branch blood --path core --name calibre --caps Scheduler
blood run
blood map calibre --docs      # what the library has
```

`Scheduler` lets the library run its tasks in parallel. The library asks for nothing else, so it can't read a file or the
network.
`package.lock` keeps the commit, until `blood pkg update calibre`.

`blood show calibre.RollingSplit` gives the settings of a method and their defaults, and `blood show --docs calibre.replay`
the doc of a function. The map leaves out the functions of a contract, such as `policy.order`: `blood show calibre.Policy`
has them.

This branch is a rewrite of the Python library on `main`. It's early, and Blood itself is pre-alpha.

## Order every Monday

[`examples/live`](examples/live/live.blood) is a shop that orders once a week from its files:

```rust
    // The new sales say how wrong the forecasts were, and that gives the bounds of this week.
    let bounds = calibre.replay(made, calibre.ConformalPid {}, sales, target: policy.target(), level: [COSTS.critical_ratio(policy)?])?
    let now = calibre.Outlook.new(made, bounds, last_week)?
    let placed = policy.order(now, stock)?
```

`made` holds the forecasts of each week so far, and `last_week` is the last week with sales. An order is the bound on the
sales that it is for, minus the stock that should be left when it arrives. `now` has the forecasts and the bounds behind the
orders, and `placed.projected_stock` that stock. `live` writes them next to each order, and
[`live.blood`](examples/live/live.blood) shows the lines of the files. A product can come or go: `append` keeps the products
of this week, and a new one has no bound until it has past errors.

```sh
blood run live.main -- ~/shop     # reads sales.csv and stock.csv, writes orders.csv and forecasts.bin
```

`lead_time` and `review` count periods. On daily sales, `lead_time: 2, review: 7` is an order each Monday for a truck on
Wednesday. `policy.horizon()` is how many steps to forecast, here 9. When nothing is on its way, the stock is
`calibre.InventoryState.new(on_hand)`.

## Add a method

A method is a struct for its settings, a type for what it remembers of one series, and two or three functions. This one is
in [`examples/new_method`](examples/new_method/new_method.blood), and the library does not change:

```rust
/// Adaptive conformal inference with steps that shrink: it adapts fast at first, then it settles.
///
///     alpha(t + 1) = alpha(t) - gamma / t^decay * (miss(t) - alpha)
///     q(t + 1)     = the quantile of the past scores at the level 1 - alpha(t + 1)
@derive(Copy)
pub struct SettlingAci {
    pub gamma: f64 = 0.2
    pub decay: f64 = 0.6
}

/// What the method remembers of one series.
@derive(Copy)
pub struct Memory {
    pub alpha: f64
    pub t: f64
}

impl calibre.Calibrator<Memory> for SettlingAci {
    fn initial_state(m: Self, alpha: f64) -> Memory { Memory { alpha, t: 0.0 } }

    fn threshold(m: Self, mut now: Memory, known: calibre.Scores) -> f64 { known.quantile(1.0 - now.alpha) }

    // `seen.error` is miss(t) - alpha.
    fn learn(m: Self, mut now: Memory, seen: calibre.Outcome) {
        now.t += 1.0
        now.alpha -= m.gamma / std.f64.pow(now.t, m.decay) * seen.error
    }
}
```

At each origin, the library calls `learn` for each target that is now complete, then `threshold`. `known.quantile` ranks the
past scores, and a score is the truth minus its forecast by default. `replay` runs the method on every series and origin, in
parallel:

```sh
blood run new_method.main
```

```text
method         coverage   pinball loss   no bound
SettlingAci    88.3%      32.30          17.2%
Aci            89.6%      55.03          38.5%
RollingSplit   89.1%      16.87          7.5%
ConformalPid   86.9%      16.07          7.5%
```

A bound at 90% should cover 90% of the weeks, with a low loss. A week without a bound costs as much as the worst bound that
the errors of its shop could give. So the four losses are over the same weeks, and `Aci` pays for the 38.5% where it gives
none.

No list can hold two methods, because each one has a type of its own. So `compare` is generic over the method, as
`compare<S, M: calibre.Calibrator<S>>(name: str, method: M, ...)`, and the program calls it once for each:

```rust
        compare("SettlingAci  ", SettlingAci {}, forecasts, sales)?
        compare("Aci          ", calibre.Aci {}, forecasts, sales)?
        compare("RollingSplit ", calibre.RollingSplit {}, forecasts, sales)?
        compare("ConformalPid ", calibre.ConformalPid {}, forecasts, sales)?
```

The other steps of the pipeline have a contract too:

| You add | You write | You get |
|---|---|---|
| a conformal method, `Calibrator` | `initial_state`, `threshold`, maybe `learn` | `replay` and the closed loop, with late targets, pools of series and censored values |
| a model, `Forecaster` | `predict` | `forecast` on every series and origin |
| a combiner, `Combiner` | `weigh` | `combine`, with the errors that are known at each origin, and `choose`, which says which model each stratum took |
| a reconciler, `Reconciler` | `spread`: how far off each node is | `reconcile` |
| a policy, `Policy` | `lead_time`, `review`, `target`, `act` | `order` for one period, and `rollout` through a `PolicyStepper` |
| another source of orders, `OrderStepper` | `lead_time`, `decisions`, `step`, maybe `review` and `record` | `rollout` |

[`tests/contracts_tests.blood`](tests/contracts_tests.blood) has a small one of each.

## The folders

| Folder | What is in it |
|---|---|
| [`core/numbers`](core/numbers) | the checks and the statistics that every other folder may use |
| [`core/data`](core/data) | `Panel` with series of different lengths, `Hierarchy` from attributes, `Forecasts` and how to save them |
| [`core/forecast`](core/forecast) | `forecast` with `SeasonalNaive`, `WindowAverage`, `Ar1` and `SeasonalArima`, which is ARIMA(1,0,1)(0,1,0) with a constant. `BootstrapEnsemble`. `GlobalForecaster` trains any regressor on lags, means, dates, scaled series and covariates, which are per node, per period or both, with refits and pools. `Booster` has boosted trees for the squared, Poisson, Tweedie and quantile loss |
| [`core/combine`](core/combine) | `combine` with `BestPerStratum`, `FrozenBestPerStratum` and `ExpWeights` |
| [`core/reconcile`](core/reconcile) | `reconcile` with `BottomUp`, `Ols`, `WlsStruct`, `WlsVar` and `MinTShrink`, for forecasts and their errors |
| [`core/conformal`](core/conformal) | `replay` with `RollingSplit`, `NexCp`, `EnbPi`, `Spci`, `Aci`, `DtAci`, `ConformalPid`, `QuantileTracker`, `RiskControl`, `OnlineRiskControl` and `Bci`, on steps or spans of steps. Scores for points and quantiles. A `Law` for pools of nodes and for sales that a stockout cut short. `CalibratorStepper` gives the thresholds one origin at a time |
| [`core/inventory`](core/inventory) | `rollout` and `rollout_closed_loop` with `OrderUpTo` and `ProjectedOrderUpTo`, and the `Timeline` of a backtest. An order can come in each period, or once per review of several periods |
| [`core/stats`](core/stats) | `bootstrap_ci`, the interval of a mean, a sum or a root mean square |
| [`examples`](examples) | `first`, `new_method`, `live` and `weekly` |
| [`vn2`](vn2) | the VN2 inventory competition, from the CSV files to the cost |
| [`m5`](m5) | the M5 benchmark |
| [`tests`](tests) | the library as its users see it. [`core/tests`](core/tests) has the tests of private parts |
| [`cases`](cases), [`python`](python) | the random cases that compare every step with the Python library |

Each folder is a module: it says which others it may use, and which of its files are its doors. The methods in
`core/conformal/methods`, `core/forecast/models`, `combiners.blood` and `reconcilers.blood` may use only what your own method
can use. [`python/lint.py`](python/lint.py) checks this with the call graph of the compiler, and
[`python/debts.txt`](python/debts.txt) lists what does not follow it yet.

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

## Run the checks

```sh
./repro.py build            # check, test, lint, compile
./m5bench ~/data/m5         # time M5, from the folder with sales_train_evaluation.csv
```

`./repro.py all` also fuzzes and times it against the Python library. That needs a version of it that
isn't public yet.

## License

[MIT](LICENSE)
