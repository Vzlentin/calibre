# All of M5, from the sales to the orders

This runs the library on M5 at its full size: 30,490 series, 42,840 nodes and 1,941 days. It forecasts every node, bounds the demand, and places
an order each week for the last 8 weeks. [`vn2/pipeline.blood`](../../vn2/pipeline.blood) does the same on 599 series.

The library holds at that size. The whole run takes 12 seconds and 6 GB of memory on an M5 Pro.
With window averages it costs 6.5% less than the plain rule of a planner, and with boosted trees 9.1% less.

```sh
./run.py            # build, run on all of M5 with all the threads, print the tables
./run.py one        # the same with one thread, about 2 minutes
./run.py check      # the two checks at the end, needs the Python calibre in $CALIBRE_PYTHON
./run.py tables     # print the tables again, with the fastest run of each kind so far
```

[`pipeline.blood`](pipeline.blood) has the whole program, and `run` at its top shows the order of the steps.

## Cost

| Setup | Holding | Shortage | Total | Against the plain rule | Bounds that hold | Days without stock |
|---|---:|---:|---:|---:|---:|---:|
| plain rule | 463,235 | 259,274 | 722,509 (707,428 to 737,400) |  | 72.4% | 12.6% |
| averages | 390,590 | 285,306 | 675,896 (662,279 to 689,423) | -6.5% (-7.1% to -5.8%) | 82.7% | 14.4% |
| averages and trees | 393,451 | 263,006 | 656,457 (643,707 to 668,870) | -9.1% (-9.9% to -8.4%) | 83.4% | 12.5% |

A range is 95% of 1,000 draws of the series with replacement. The range of a difference uses the same draws for both setups.
The bounds aim at 83.3%, the level that balances the two costs.

- **plain rule**: the mean week of the last 13, times 3 weeks, plus a safety stock of 0.967 deviations of a week times the root of 3. It orders up to that.
- **averages**: window averages of 28 and 91 days. Each level takes the best one so far for each day ahead, then `MinTShrink` and the conformal PID.
- **averages and trees**: the same, and each level can also take a `Booster`. At the orders, 86% or more of the forecasts of each level come from the trees.

The plain rule holds more stock, and its bounds still fail too often. Its bound is on the 3 weeks after the order, and those of the library on the one
week that the order covers. So the difference comes from the forecasts, the bounds and the ordering policy together.

## What I had to choose

- **Costs**: 0.2 for a unit in stock at the end of a week and 1.0 for a unit of lost sales, as in VN2. M5 has none. A cheap and an expensive item count the same.
- **Delay**: an order arrives after 14 days, as in VN2, and covers the 7 days after that. The 8 orders cover the last 56 days of the file.
- **Start**: M5 has no stock. The opening stock comes from the mean of the last 4 weeks before the first order. Each series has that much in stock, as much
  again that arrives the next day, and as much a week later. All setups share it. The 14 days before the first order arrives are not in the cost.
- **Calibration**: 52 weekly origins before the first order choose the models and calibrate the bounds.
- **Trees**: 50 trees on the last 400 days, fitted 3 times, with one seed. 100 trees at
  half the rate cost 653,437, or 9.6% less than the plain rule. I did not try other seeds, or tune anything on the cost.
- **Prices and events** of the 3 weeks after an order are known when it is placed. No order reads a sale from after its day.

## Zeros

M5 does not mark the days without stock, so a zero can be a lack of demand or of stock. The library takes all of them as a lack of demand.
This lowers the forecasts and the bounds. It also lowers the demand that the orders are judged on, so the shortage cost is too low for every setup, and
a setup that orders too little looks better than it is.

2.3% of the days in the 8 weeks look like stockouts: a week or more without a sale, in a series that sold at least a unit a day in the 4 weeks before.
At that rate they hide 4.9% of the units sold. Some can be items that the store stopped selling. Shorter stockouts and slow items are not in that count.

## Time and memory

| Stage, in seconds | All threads | One thread |
|---|---:|---:|
| read the files | 0.38 | 0.37 |
| sum the levels | 0.11 | 0.12 |
| plain rule | 0.03 | 0.03 |
| window averages | 0.01 | 0.07 |
| averages: choose | 0.16 | 0.93 |
| averages: reconcile | 0.10 | 0.36 |
| averages: bound | 0.04 | 0.14 |
| build the covariates | 0.18 | 0.22 |
| fit the trees | 7.94 | 71.05 |
| build their features and predict | 2.66 | 19.24 |
| averages and trees: choose | 0.17 | 1.34 |
| averages and trees: reconcile | 0.11 | 0.33 |
| averages and trees: bound | 0.03 | 0.14 |
| order and settle | 0.27 | 0.25 |
| **total** | 12.2 | 94.6 |
| **peak memory** | 6.1 GB | 5.3 GB |
| load of the machine before | 13 | 14 |

An M5 Pro with 18 cores, which other programs kept busy all the time, so these times are upper limits. The orders are the same with one thread and
with all.

With all the threads, the slowest stage is the fit of the trees. Each of the 3 fits has up to 17 million rows of 20 features. Each of its 50 trees
reads 70% of them for its first split, and a part of them again for each of the next 126. Then come the
forecasts of the trees. Every row walks down every tree: 60 origins, 21 days, 50 trees and 42,840 nodes make 2.7 billion walks. 52 of the 60 origins
only serve the calibration.

`MinTShrink` factors a matrix of 12,350 aggregates, and most of it is zeros. With all the threads, everything but the trees takes 2 seconds.

## What was hard or slow at that size

1. **The table of a fit takes 1.4 GB**, the largest block of the program: 17 million rows of 20 features. The fits and the forecasts of the trees reach
   5.4 GB. The peak of 6.1 GB comes just after them, in the reconciliation, because the system has not taken back all that they freed.
   `GlobalForecaster.forecast` makes no such table, but this program times the fits apart, so it needs `forecast_with`. The covariates take 0.7 GB: the
   price and the food stamps have a value per node and day, the event has one per day, and the five attributes have one per node.
2. **`one_step_errors` only has the error of the next day**, and `MinTShrink` refuses errors of more than one step. With weekly origins, it learns from the
   errors of Mondays, and the orders cover whole weeks two weeks later.
3. **New items stop the reconciler**. 554 series have their first sale after the first origin. The trees give NaN for them, and `reconcile` refuses NaN, so I
   put 0 there. `Forecasts` are read-only, so that takes a copy of all of them.
4. **Small fits get slower with more threads on a busy machine**. On 300 series and 100 trees, with a load between 40 and 60, the fits took 11 s with one thread and
   35 s with 18. Each split is a parallel pass that waits for its last thread.
5. **A rule without a conformal method fills a `Bounds` by hand**. `Outlook.new` and `PolicyStepper.new` want one, and the library only makes one with a conformal method. The
   plain rule only has a stock to reach, but it needs all five fields of each node, although an order reads only the upper one.
6. **A `Panel` does not give the row of one series**. It has all the values and the first day of each series, but not where each row starts. The plain rule, the
   opening stock and the count of stockouts read the table of the sales file instead.
7. **The sales reader of [`m5/`](../../m5) is private**, so [`files.blood`](files.blood) has its own.

None of these is a wrong result.

## Checks

`./run.py check` takes 300 series, one in about a hundred, and checks two things.

- The setup `averages` gives the same 2,400 orders as the Python calibre, and the same holding and shortage cost for each series.
  [`reference.py`](reference.py) has that side. It counts the costs from the arrival of the first order on: the stock of the last day of each week, and the lost
  sales of each day.
- With other sales after the day of an order, neither that order nor an earlier one moves. It does this for each of the 8 orders and all three setups.

`blood test` checks

- the first order of the plain rule, against a safety stock worked out by hand
- the food stamp days of each series, which are those of its own state, and their share in the total
- the days that count as stockouts
- the input that the program refuses: a sales or a price file with another layout, a sale that is not a count, a series without a price, a state without a food
  stamp column, and a food stamp value that is not 0 or 1
