# What the core does with bad input

The core refuses bad input with `Invalid` and a reason. This folder looks for the input that it does not refuse:
the program stops, takes all the time or the memory, or gives a wrong answer without a word.

```sh
./abuse.py                   # every try, 2 minutes on a free machine
./abuse.py --seed 7          # other random mixes
./abuse.py --only replay     # the functions whose name starts with replay
```

It ends with status 0 when it finds only the faults below, and with 1 when there is a new one. The script knows each fault by
the inputs that cause it, such as `horizon=1e9`. The same outcome from other inputs is new, and so is any fault on the usual input.
A refusal of the usual input is new too, because it hides all the other tries of the function.

The status is also 1 when a function has fewer refusals than its row in the last table, with any seed. The core then takes an input that
it refused before. More refusals keep the status at 0. After a change that is right, `./abuse.py --write` writes the new counts.

`main.blood` calls one public function once, with the inputs that the command line names. `abuse replay method=RollingSplit window=1`
is one try. The script reads the list of functions from the compiler, and each input tells its own labels, so
a new function shows up with 0 tries. For each function and each method, model or policy, it tries

- each bad value of each input alone, and the inputs that such a value adds
- the sets of `TOGETHER` in the script, for the refusals and the faults that no bad value alone reaches
- 40 random mixes of two to four values that are good alone, on other data

Each try is a process of its own with 2 s of processor time and 1 GB. The usual input takes a few milliseconds.
A mix that fails is cut down to the inputs that it needs.

An answer is wrong when it breaks a promise of the function: a sum that is not the sum, NaN next to a finite forecast,
labels of other series. A value that the `requires` of a function excludes counts as refused: the signature says it.
For most constructors, the try checks the promises itself, also in the mixes. The other tries do not look at what
the core took: there, only the count of refusals shows a check that the core loses.
The tries do not compare numbers with the Python calibre, `repro.py` does that.

## Faults

The order is how likely a real user is to meet them. `FAULTS` in the script has the same titles in the same order, and the script
stops when they differ. In the programs, `one(data)` is a panel with one series
from the first period to the last one: `calibre.Panel.complete(["a"], data)?`.

"Python" is what the Python calibre does with the same input. I ran it, except where it says otherwise.

The first three are the same in the Python calibre, and `repro.py` compares the two versions. The owner decided to keep 1 and 2.
`core/inventory/` has 6, 8 and 9, and the lead time and the review of 5.

### 1. A series that ended gets a forecast

```rust
let p = calibre.Panel.new(["old"], 12, [1.0, 2.0, 3.0, 4.0, 1.0, 2.0], [0, 6], [0])?
calibre.forecast(p, calibre.SeasonalNaive { season: 4 }, [7], 4)?.points()
```

- **What happens**: the last sale is in period 5 and the origin is 7. The forecasts are 3 4 1 2, those of the periods 6 to 9, and they
  are given as those of 8 to 11. `Ar1` and `SeasonalArima` do the same. A product that left the shop has a forecast forever.
- **Python**: the same.
- **Should**: the owner decided to keep it, and the doc of `forecast` says it. A product that left the shop needs a design in the product
  that uses the library. `GlobalForecaster` gives NaN for a series that does not end at the origin.

`BootstrapEnsemble` does it too when the series that ended has the longest history, and it also gives wrong origins to its errors:

```rust
let p = calibre.Panel.new(["old"], 20, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [0, 8], [0])?
let set = calibre.BootstrapEnsemble { learner: .Linear, lags: 1, estimators: 20, max_estimators: 80 }
let out = set.forecast(p, [15, 16], set.draw(p, [15, 16], 0)?)?
let issued = if out.errors is .Some(e) { e.origins().to_vec() } else { [] }
"${out.points.points().to_vec()} $issued"
```

- **What happens**: the last sale is in period 7. The forecast is 9 at both origins, which is the value of period 8. The errors have the origins
  8 to 14, and their rows are those of 0 to 6. A calibration that starts from these errors reads them as newer than they are.
- **Python**: the same, for the forecasts and for the origins.
- **Should**: the same decision, and the doc of `BootstrapEnsemble.forecast` says both.

`WindowAverage` also gives one, but its doc promises the mean of the last values, so I don't count it.

### 2. A best model without a forecast hides the others

```rust
let p = calibre.Panel.new(["old", "new"], 8, [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 5.0, 5.0], [0, 8, 10], [0, 6])?
let naive = calibre.forecast(p, calibre.SeasonalNaive { season: 4 }, [5, 6, 7], 1)?
let average = calibre.forecast(p, calibre.WindowAverage { window: 1 }, [5, 6, 7], 1)?
calibre.combine([naive, average], calibre.BestPerStratum {}, p, [0, 0])?.points()
```

- **What happens**: `new` is too young for the seasonal naive, which is the best model of its stratum. It gets NaN at the origins 6 and 7,
  and `average` has 5 there. `FrozenBestPerStratum` does the same.
- **Python**: the same.
- **Should**: the owner decided to keep it, and the docs of the two combiners say it. A new product needs a design in the product that uses the library.

### 3. The window is too short for the level

```rust
let p = one([(t % 5).to_f32() for t in 0..400u64])?
let f = calibre.forecast(p, calibre.WindowAverage { window: 5 }, [o for o in 5..399u64], 1)?
calibre.replay(f, calibre.RollingSplit { window: 8 }, p, target: .Step, level: [0.9])?.of(0, .Upper)
```

- **What happens**: every bound is `+inf`, at all the 394 origins. A level of 0.9 needs 9 scores, and the window holds 8. It is the same on a law
  without a cap, in a pool that is too small, and in a `CalibratorStepper`. `NexCp` does it too, and it needs a little more: with the
  default `rho`, a window of 9 is still too short, and 10 is enough.
- **Python**: the same.
- **Should**: refuse, with the smallest window for the level, as `ConformalPid` does. Python has to refuse it too.

### 4. A long history for MinTShrink

```rust
let random = std.rand.seeded(1)
let h = calibre.Hierarchy.from_attributes(["s$i" for i in 0..20u64], [])?
let errors: Vec<f32> = [random.normal_f32() for _ in 0..21 * 8760u64]
let history = calibre.FitErrors.new(h.nodes().to_vec(), move errors, 1, [o for o in 0..8760u64])?
let _ = calibre.fit_reconciler(calibre.MinTShrink { errors: move history }, h)?
```

- **What happens**: a year of hourly errors of 21 nodes is 0.7 MB, and the fit takes 6.8 GB. It makes 11 tables of 8760 x 8760 values, and 16 with more nodes.
- **Python**: works in 0.01 s, with tables of 21 x 21.
- **Should**: work over the pairs of nodes when there are fewer nodes than origins.

### 5. A count that is too large

```rust
calibre.OrderUpTo { lead_time: std.u64.MAX }.target()
```

- **What happens**: `std.u64.MAX` as a lead time or a review stops on `integer_overflow` in the two policies. A billion takes all the memory, or never ends. The counts are
  `horizon`, `models`, `trees`, `grid`, `n_boot` and `max_estimators`.
- **Python**: a lead time or a review that large is an `OverflowError` when `replay` reads the target, and a smaller one is the `ValueError` of the span.
- **Should**: refuse a lead time or a review whose sum overflows.
  A billion is what the user asked for, a limit is only worth it where a value above it changes nothing.

### 6. A position outside of an array

A policy of a user, on forecasts of one step:

```rust
fn act(p: Self, now: calibre.Outlook, state: calibre.InventoryState) -> calibre.OrderResult fails { calibre.Invalid } {
    calibre.OrderResult { orders: [now.step(0, 2).to_f32()] }
}
```

- **What happens**: `bounds_check` in the core, for a step or a node that is not there, and `integer_overflow` for the step 0.
- **Python**: `act` gets an array, so a step after the last one is an `IndexError`, and the step 0 reads the last one.
- **Should**: a `requires` that names the argument, as `Bounds.of`, `Hierarchy.children` and `Table.column` have.

### 7. Bounds that a user fills himself

```rust
let p = calibre.Panel.complete(["a", "b"], [1.0, 1.0, 1.0, 1.0, 90.0, 80.0, 70.0, 60.0])?
let f = calibre.forecast(p, calibre.SeasonalNaive { season: 1 }, [0, 1, 2], 1)?
let b = calibre.replay(f, calibre.RollingSplit { window: 2 }, p, target: .Step, level: [0.5])?
let _ = b.cells.try_pop()
b.of(1, .Truth)
```

- **What happens**: 1 80 70, and the truths of `b` are 80 70 60. The fields of `Bounds` are public, and nothing checks them. One cell too few moves the values
  of the other nodes. Without any cell, `Bounds.of`, `Outlook.new` and the first order of a `PolicyStepper` stop on `bounds_check`. Without an origin, `Bounds.last` stops on `integer_overflow`.
- **Python**: `Replay` takes a field with too few cells too. Each field is an array of its own, so the others keep their values.
- **Should**: `priv` fields and a constructor, as `Forecasts` has.

### 8. Sums above the limit of f32

```rust
let p = one([1.0, 1.0, 1.0, 1.0])?
let f = calibre.forecast(p, calibre.SeasonalNaive { season: 1 }, [0, 1], 2)?
let policy = calibre.OrderUpTo { lead_time: 1 }
let bounds = calibre.replay(f, calibre.RollingSplit {}, p, target: policy.target(), level: [0.5])?
let orders = calibre.PolicyStepper.new(move policy, f, bounds, 0..2)?
let stock = calibre.InventoryState.new([3e38], [3e38])?
calibre.rollout(stock, mut orders, p, calibre.UnitCosts { holding: 0.2, shortage: 1.0 })?.end_inventory
```

- **What happens**: the stock is `+inf`, and it stays infinite. The costs of `rollout` and the stock of `rollout_closed_loop` do it too.
  A huge unit cost also gives an infinite cost, with a finite stock: a unit cost of 1e30 needs only an order near 1e30.
- **Python**: the same for the stock, with a warning.
- **Should**: refuse, as `Hierarchy.aggregate` and `reconcile` do.

### 9. A level that rounds to 0 or 1

```rust
calibre.UnitCosts { holding: 1.0, shortage: 1e17 }.critical_ratio(calibre.OrderUpTo { lead_time: 1 })?
```

- **What happens**: the level is 1, and `replay` then refuses it.
- **Python**: the same.
- **Should**: refuse, with the two costs.

## Types

What each public type takes. The fields of a type marked * are public and only checked where the type is used, or not at all.

| Type | What it takes |
|---|---|
| `Panel` | From `Panel.new`, `Panel.complete` or `Panel.from_rows`: unique ids, one or more finite values per series, inside the calendar |
| `Attribute` *, `HierarchyOptions` * | One text per series, levels that name attributes |
| `Group` * | A name that no other node has, and one or more positions of series, each one once |
| `Hierarchy` | From `from_attributes` or `Hierarchy.new`: bottom series first, members in increasing order |
| `Forecasts` | From `Forecasts.new`, `from_rows` or `from_bytes`: unique names, a value per series, step, origin and quantile, NaN for none, origins and quantiles in strict order |
| `FitErrors` | From `FitErrors.new`: unique names, a value per series, step and origin, finite or NaN, origins in strict order |
| `ForecastOptions` * | A `max_history` that the model can use, or none |
| `SeasonalNaive` *, `WindowAverage` *, `Ar1` *, `SeasonalArima` * | A season or a window from 1, `min_samples` up to the window, a slope limit in (0, 1) |
| `BootstrapEnsemble` *, `Learner`, `Bagged` | One or more lags and estimators, `max_estimators` at or above `estimators`. `Bagged` is an answer |
| `History` | Only from the library, for the model of a user |
| `Table`, `Columns` | A `Table` comes from `from_rows` or a forecaster. The columns of a user write every value that they are asked for. NaN and infinities are valid |
| `Booster` *, `Objective`, `Boosted` | One or more trees and rows in a leaf, 0 or 2 leaves and more, shares in (0, 1], a finite rate above 0, `l2` from 0, a power in (1, 2), a level in (0, 1). `Boosted` is an answer |
| `Calendar`, `Covariate` *, `DateFeature` | Anything. A `GlobalForecaster` refuses days that are not in strict order or after the year 9999, and covariates that are not finite or do not have a value for each node, each period or both |
| `Features` *, `LagMean` | Distinct lags and windows from 1 |
| `GlobalForecaster` *, `GlobalFit` | Counts from 1, `lookback` up to `max_history`, a pool or none for each series. `GlobalFit` is an answer |
| `ExpWeights` *, `ModelLoss` | A finite `eta` from 0, a window from 1, `max_weight` in (0, 1] |
| `BestPerStratum` * | A window from 1 |
| `FrozenBestPerStratum` *, `Evidence` | A window from 1 up to the origins before its end, an end inside the calendar, a row of flags for each label from 0, with one or more eligible models |
| `BottomUp`, `Ols`, `WlsStruct` | Nothing |
| `WlsVar` *, `MinTShrink` * | One-step errors of every node, in the order of the tree |
| `Spread`, `Projection` | A finite variance above 0 for each node. `Projection` is an answer |
| `Score`, `Target` | Quantile forecasts for the last three scores. Steps with `1 <= first <= last <= horizon`, and a stride from 1 |
| `ReplayOptions` * | A level in (0, 1) for all the nodes or for each one, a law that the method takes, a seed of the same nodes in the same order, and of the same steps |
| `RollingSplit` *, `Aci` *, `DtAci` *, `EnbPi` *, `NexCp` * | A window from 1, a finite `gamma` above 0, an `interval` and a `grid` from 2, `rho` in (0, 1] and above the level of each tail |
| `Bci` *, `OnlineRiskControl` * | The same, a `grid` from 5 and a `lookahead` from 1, a target risk in (0, 1) or none |
| `QuantileTracker` * | A finite `lr` above 0, a finite `start` |
| `ConformalPid` *, `Scorecast` *, `Scorecaster` | Finite `lr` and `ki` from 0, `c_sat` above 0, a window that is long enough for the level, a season or a window from 1 and up to `min_history` |
| `Spci` *, `TreeRows` | Counts from 1, `lags + min_train` up to the window, rows inside the training set |
| `RiskControl` *, `Grid` * | Finite candidates in strict order, lower ones only for `Asymmetric` |
| `Law` *, `Pool` *, `Scale`, `Scope`, `Censoring` | Windows from 1, a finite floor above 0, a finite power from 0 that keeps the scale finite and above 0, one label and one weight above 0 for each node |
| `Loss` | A finite rate or scale above 0 |
| `Setup` *, `Window` | The same rules, for the method of a user |
| `Scores`, `Outcome`, `TargetColumns` | Only from the library, for the method of a user |
| `SeedScores` * | One score and one flag per node, column and origin, origins in strict order. It takes infinities |
| `TargetForecasts` * | One value per node, column, origin and quantile, delays from 1, origins in strict order |
| `CalibratorStepper` | One step for each origin, scores of any origin at any time |
| `Bounds` * | An answer. A user can change it, see fault 7 |
| `Field`, `Claim`, `Regime`, `Quantity`, `Metric` | Answers |
| `InventoryState` | From `InventoryState.new`: finite units from 0, and as many slots for each series, or none |
| `UnitCosts` *, `HoldingEach` | Finite costs from 0 for a rollout, above 0 for `critical_ratio` |
| `OrderUpTo` *, `ProjectedOrderUpTo` * | A review and a lookahead from 1, a finite `max_order` from 0. They are checked at the first order |
| `Outlook`, `PolicyStepper` | From `Outlook.new` and `PolicyStepper.new`: point forecasts, bounds of the same nodes and origins, and origins that they have. See fault 6 for `Outlook` |
| `OrderResult` * | A finite order from 0 for each series, then a flag for each one or none, and a projected stock for each one or none |
| `ClosedLoopOptions` * | As `ReplayOptions`, and one or more periods that order |
| `RolloutResult`, `ClosedLoopResult` | Answers |
| `Timeline`, `TimelineOptions` * | A first order after the first period, orders inside the calendar, a policy with a review from 1 and a horizon from the lead time plus the review |
| `BootstrapOptions` *, `Resample`, `Statistic`, `Baseline` *, `Interval` | One label per series, a block from 1 up to the periods, a baseline with the shape of the values. `Interval` is an answer |
| `Invalid` | Any text |

## Tries of each function

`./abuse.py --write` fills the last three columns. "Tries" has all of them. "Refused" leaves out the random mixes, so it is the same with each seed,
and fewer refusals than here give status 1. "Faults" are the numbers above.

<!-- counts -->
| Function | What it takes | Tries | Refused | Faults |
|---|---|---:|---:|---|
| `choose` | As `combine` | 588 | 137 |  |
| `combine` | Models of one shape, the truth of the same series in the same order, a label per series, any number. For `fit_origins`, origins in strict order, a calibration that holds the validation, a decision after it | 590 | 139 | 2 |
| `stratum_rows` | A label per series, any number | 47 | 0 |  |
| `Bounds.all` | Bounds with all their cells, not checked | 55 | 0 | 7 |
| `Bounds.coverage` | The same | 55 | 0 | 7 |
| `Bounds.last` | The same, and a node below the count | 58 | 3 | 7 |
| `Bounds.loss` | The same. Without a level per bound, it is NaN | 55 | 0 | 7 |
| `Bounds.of` | The same, and a node below the count | 58 | 3 | 7 |
| `Bounds.only` | The same, forecasts of the same nodes and origins, and positions below the count, each one once | 64 | 9 | 7 |
| `Bounds.unbounded` | The same | 55 | 0 | 7 |
| `Forecasts.to_bounds` | Point forecasts with the steps of the target | 61 | 7 |  |
| `Outcome.cost_at` | Any two thresholds, for a method that reads the truths | 164 | 67 |  |
| `Outcome.window` | Nothing, for a method that is alone | 164 | 64 |  |
| `TargetColumns.widths` | A column of the target, and as many places as thresholds, for a method that plans | 225 | 98 |  |
| `pinball` | Any numbers, and a level in (0, 1) | 74 | 9 |  |
| `pinball_loss` | A bound per truth, a level in (0, 1) | 82 | 17 |  |
| `replay` | Forecasts and truth of the same nodes, a level in (0, 1), a score and a law that fit the method, maybe a seed | 2636 | 1048 | 3, 5 |
| `check_per_node` | A finite value above 0 per node | 62 | 17 |  |
| `empirical_rank` | Any level, and one or more scores | 58 | 0 |  |
| `scores_needed` | Any level | 52 | 0 |  |
| `Score.is_probability` | Nothing | 47 | 0 |  |
| `Scores.empirical` | Any level. Without a score it is NaN | 225 | 97 |  |
| `Scores.empiricals` | Increasing levels, and as many places | 225 | 97 |  |
| `Scores.history` | Nothing, for a method that is alone | 164 | 64 |  |
| `Scores.is_empty` | Nothing | 225 | 97 |  |
| `Scores.largest` | Nothing | 225 | 97 |  |
| `Scores.quantile` | Any level. NaN gives no bound | 225 | 97 |  |
| `Scores.shares_above` | Increasing thresholds, and as many places | 225 | 97 |  |
| `Scores.smallest` | Nothing | 225 | 97 |  |
| `Scores.tails` | Nothing | 225 | 97 |  |
| `CalibratorStepper.bound` | A node and a column of the forecasts, after the first step | 2488 | 1109 | 3, 5 |
| `CalibratorStepper.finish` | Nothing | 2488 | 1065 | 3, 5 |
| `CalibratorStepper.new` | See `TargetForecasts`, a level in (0, 1), a method with steps, maybe a seed and a law | 2213 | 1010 | 5 |
| `CalibratorStepper.record` | An origin and a column inside the forecasts, a score and a flag per node | 2488 | 1120 | 3, 5 |
| `CalibratorStepper.record_truths` | The same as `record`, with a truth per node | 2488 | 1120 | 3, 5 |
| `CalibratorStepper.step` | Nothing, but there must be an origin left | 2433 | 1076 | 3, 5 |
| `CalibratorStepper.targets` | Nothing | 2422 | 1065 | 3, 5 |
| `CalibratorStepper.to_bounds` | Nothing | 2422 | 1065 | 3, 5 |
| `SeedScores.new` | See `FitErrors`: errors of the same series and steps as the forecasts, a target that they reach, a score on points | 79 | 17 |  |
| `Target.steps` | A target of `TargetForecasts.new`, one of its nodes and columns | 71 | 8 |  |
| `TargetForecasts.new` | Forecasts with the steps of the target | 71 | 8 |  |
| `FitErrors.errors` | Nothing | 55 | 0 |  |
| `FitErrors.new` | See `FitErrors` | 77 | 23 |  |
| `FitErrors.origins` | Nothing | 55 | 0 |  |
| `one_step_errors` | Point forecasts and truth of the same series, origins of the forecasts with a period after them | 76 | 10 |  |
| `selected_errors` | One entry per model, a model or none per series, errors of the same series and steps | 75 | 9 |  |
| `Forecasts.append` | Forecasts of the same steps and quantiles, at later origins, of any series | 61 | 7 |  |
| `Forecasts.count` | Nothing | 53 | 0 |  |
| `Forecasts.from_bytes` | The bytes of `to_bytes` of the same version | 60 | 6 |  |
| `Forecasts.horizon` | Nothing | 53 | 0 |  |
| `Forecasts.new` | See `Forecasts` | 95 | 37 |  |
| `Forecasts.origins` | Nothing | 53 | 0 |  |
| `Forecasts.points` | Nothing | 53 | 0 |  |
| `Forecasts.quantiles` | Nothing | 53 | 0 |  |
| `Forecasts.series` | Nothing | 53 | 0 |  |
| `Forecasts.to_bytes` | Nothing | 53 | 0 |  |
| `Hierarchy.aggregate` | The panel of the bottom series, in order, with sums below the limit of float32 | 57 | 3 |  |
| `Hierarchy.children` | A node below the count | 46 | 2 |  |
| `Hierarchy.count` | Nothing | 43 | 0 |  |
| `Hierarchy.from_attributes` | Unique series, a text per series and attribute, levels that name attributes | 62 | 10 |  |
| `Hierarchy.level` | Nothing | 43 | 0 |  |
| `Hierarchy.new` | Unique series, and see `Group` | 54 | 8 |  |
| `Hierarchy.nodes` | Nothing | 43 | 0 |  |
| `Panel.censored` | Nothing | 53 | 0 |  |
| `Panel.complete` | Unique series, and as many finite values for each one | 62 | 11 |  |
| `Panel.count` | Nothing | 53 | 0 |  |
| `Panel.data` | Nothing | 53 | 0 |  |
| `Panel.last_periods` | Any number | 59 | 0 |  |
| `Panel.new` | See `Panel` | 88 | 32 |  |
| `Panel.of` | A series below the count | 56 | 2 |  |
| `Panel.only` | Positions below the count, each one once | 62 | 6 |  |
| `Panel.periods` | Nothing | 53 | 0 |  |
| `Panel.series` | Nothing | 53 | 0 |  |
| `Panel.starts` | Nothing | 53 | 0 |  |
| `Panel.values` | A range of the calendar | 65 | 4 |  |
| `Panel.with_censored` | One flag for each value | 57 | 3 |  |
| `Forecasts.from_rows` | Columns of one length, each period after its origin, every step up to the last one, a series, an origin and a period only once together | 78 | 22 |  |
| `Panel.from_rows` | Columns of one length, finite values, one row for each period from the first to the last one of a series | 69 | 19 |  |
| `BootstrapEnsemble.draw` | Origins in strict order, a history limit that holds the lags and 2 more, or none | 174 | 36 | 5 |
| `BootstrapEnsemble.forecast` | The same, and the rows of `draw` | 182 | 45 | 1, 5 |
| `History.all` | An origin number below the count, for a model whose origins share work | 73 | 9 | 5 |
| `History.count` | Nothing | 73 | 9 | 5 |
| `History.seen` | The same as `all` | 73 | 9 | 5 |
| `forecast` | Origins in strict order inside the calendar, a horizon from 1, a history limit that the model can use, or none | 399 | 78 | 1, 5 |
| `Calendar.new` | Anything, a `GlobalForecaster` checks it | 9 | 8 |  |
| `Calendar.with_covariates` | The same | 192 | 48 |  |
| `Hierarchy.covariates` | A text per series and attribute | 47 | 2 |  |
| `GlobalForecaster.fit_with` | A calendar for the panel, an origin inside it, a callback that returns `models` models | 296 | 113 |  |
| `GlobalForecaster.forecast` | A calendar for the panel and the horizon, targets that the loss takes, one or more training rows | 429 | 175 |  |
| `GlobalForecaster.forecast_with` | The same, a callback that returns `models` models, and one that returns a value per row, none infinite | 314 | 123 | 5 |
| `GlobalForecaster.predict_with` | The series and the features of the fit, origins from its origin on | 364 | 157 |  |
| `Boosted.predict` | A table with the columns of the fit | 594 | 201 | 5 |
| `Booster.fit` | A row per target, finite targets, from 0 and one above 0 for Poisson and Tweedie | 583 | 194 | 5 |
| `Table.column` | A column below the count | 44 | 2 |  |
| `Table.columns` | Nothing | 1 | 0 |  |
| `Table.from_rows` | A column, and whole rows | 62 | 8 |  |
| `Table.rows` | Nothing | 1 | 0 |  |
| `rollout_closed_loop` | As `replay`, forecasts from origins that are one review apart, a state and the sales of the same series in each period that it settles, a policy, and a method with steps | 2201 | 1096 | 5, 8 |
| `UnitCosts.critical_ratio` | Finite costs above 0, a policy with a review from 1 | 70 | 11 | 9 |
| `InventoryState.count` | Nothing | 72 | 18 |  |
| `InventoryState.in_transit` | Nothing | 72 | 18 |  |
| `InventoryState.new` | Finite units from 0, one per series, and as many slots for each one or none | 72 | 18 |  |
| `InventoryState.on_hand` | Nothing | 72 | 18 |  |
| `Outlook.new` | Point forecasts, bounds of the same nodes and origins, one of these origins | 67 | 12 | 7 |
| `Outlook.step` | A node and a step of the forecasts, not checked | 76 | 16 | 6, 7 |
| `PolicyStepper.new` | Point forecasts, bounds of the same nodes and origins, a decision per review among these origins | 204 | 46 | 5 |
| `RolloutResult.capped_fraction` | Nothing | 128 | 44 | 8 |
| `RolloutResult.cost_by_series` | Any period | 134 | 44 | 8 |
| `RolloutResult.cost_from` | Any period | 134 | 44 | 8 |
| `RolloutResult.total_cost` | Nothing | 128 | 44 | 8 |
| `RolloutResult.total_holding_cost` | Nothing | 128 | 44 | 8 |
| `RolloutResult.total_shortage_cost` | Nothing | 128 | 44 | 8 |
| `rollout` | Sales of the series of the stock in each period that it settles, a first order inside their calendar, finite costs from 0, a finite order from 0 per series | 470 | 194 | 5, 7, 8 |
| `Timeline.calibration` | Nothing | 154 | 43 |  |
| `Timeline.decisions` | Nothing | 154 | 43 |  |
| `Timeline.ending_at` | A last period inside the calendar with room for the orders before it, then as `new` | 77 | 23 |  |
| `Timeline.new` | See `Timeline` | 77 | 20 |  |
| `Timeline.origins` | Nothing | 154 | 43 |  |
| `Timeline.scored` | Nothing | 154 | 43 |  |
| `Timeline.settled` | Nothing | 154 | 43 |  |
| `Timeline.settlements` | Nothing | 154 | 43 |  |
| `Projection.reconcile` | Finite point forecasts of every node in the order of the tree. `BottomUp` also takes the series alone, and missing ones | 386 | 88 |  |
| `Projection.reconcile_errors` | Errors of every node in the order of the tree. `BottomUp` also takes those of the series alone | 386 | 39 |  |
| `fit_reconciler` | A tree, and a history or a variance of every node | 298 | 22 | 4 |
| `reconcile` | Both of the above | 386 | 88 |  |
| `bootstrap_ci` | A value per series and period, a level in (0, 1), a draw from 1, positions below their size | 918 | 243 | 5 |
<!-- counts -->
