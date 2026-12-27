# calibre against the Nixtla stack

The same questions, on the same data, for calibre and for statsforecast 2.1.1, mlforecast and hierarchicalforecast 1.5.3, the releases of
27 December 2026. **calibre is 3 to 195 times faster, and takes 2 to 250 times less memory.** The errors are close. Their bounds have a
slightly lower loss in three of the four rows that have bounds, and their whole program is half as long.

| question | their fastest | calibre, s | Nixtla, s | calibre, GB | Nixtla, GB | calibre | Nixtla |
|---|---|---:|---:|---:|---:|---|---|
| seasonal naive and window average, all of M5, 28 origins | statsforecast | **0.036** | 4.1 | 0.47 | 8.4 | same forecasts | same forecasts |
| ARIMA, 1,020 series of M5, 2 origins | statsforecast | **0.067** | 13.1 | 0.017 | 4.2 | MAE 1.123 | MAE 1.122 |
| 600 trees, 3,050 series of M5 | mlforecast, 6 threads | **5.4** | 17.5 | 0.53 | 1.1 | WRMSSE 0.761 to 0.783 | WRMSSE 0.775 to 0.799 |
| WLS by structure, all of M5, 42,840 nodes | MinTraceSparse | **0.022** | 0.36 | 0.34 | 5.8 | RMSE 90.576 | RMSE 90.576 |
| MinT with shrinkage, 8,554 nodes of M5 | MinTrace | **0.052** | 3.8 | 0.15 | 4.7 | RMSE 38.60 | RMSE 39.24 |
| symmetric bounds, all of M5 | statsforecast | **0.057** | 3.2 | 0.81 | 7.6 | 93.2% hold, loss 0.235 | 89.8% hold, loss **0.233** |
| bounds with two tails, all of M5, 42,840 nodes | hierarchicalforecast | **0.067** | 1.3 | 0.27 | 2.3 | 84.8% hold, loss **0.367** | 82.4% hold, loss 0.369 |
| from a CSV to a plan, VN2, with MinT | all three | **0.51** | 2.9 | 0.033 | 0.51 | error 33.7%, 96.6% hold, loss 4.71% | error 33.8%, 92.7% hold, loss **4.02%** |
| from a CSV to a plan, all of M5, with WLS | all three | **13.9** | 43.3 | 3.1 | 7.9 | error 21.7%, 87.6% hold, loss 3.35% | error 21.6%, 80.7% hold, loss **3.24%** |

The bounds aim at 90%. The loss is the mean pinball loss of the two bounds, and in the plans a share of the sales.

An Apple M5 Pro with 18 cores and 48 GB, all threads, the median of 2 or 3 runs, and 1 for the last row. Other work ran on the slow cores, at a load of 21 to 36. So read
the orders of magnitude, not the digits.

```sh
./run.py main                                 # the table above, 7 minutes
./run.py --tasks reconcile --data m5          # the table of the reconcilers, 12 minutes
./run.py                                      # every case of every task, also on VN2 and on one thread, a few hours
```

It needs macOS, `blood` 0.0.22, `uv`, and the files in `~/data/m5` and `~/data/vn2`.

## Where Nixtla is better

- **The loss of the bounds**, by 1% to 15%. They interpolate between two past errors, and calibre takes the next higher one, so that a bound holds as often as it says.
  Theirs are narrower and hold less often. On the plan of M5, theirs hold 81% of the time and ours 88%, for an aim of 90%.
- **The length of a program.** [`plan.py`](plan.py) has 43 lines of code and [`plan.blood`](plan.blood) 95. Most of the difference is reading and writing the files.
- **MinT on VN2.** Their RMSE is 16.93, against 18.20 for calibre. They take the errors around their mean, and calibre around 0. With errors of mean 0 calibre gets
  16.92. On M5 calibre has the lower one. [`experiments/mint`](../mint) looks at this over more weeks: neither side wins for certain.

## The reconcilers on M5

One origin of 28 days, and the errors of 382 days. The time is the whole call, without `aggregate`, which their call needs first: 4 s, against 0.014 s in calibre.

| method | nodes | stack | 1 thread, s | all threads, s | peak GB | RMSE |
|---|---:|---|---:|---:|---:|---:|
| OLS | 42,840 | calibre | 0.020 | 0.021 | 0.39 | 91.619 |
| | | MinTraceSparse | 1.03 | 1.03 | 5.8 | 91.620 |
| WLS by structure | 42,840 | calibre | 0.020 | 0.022 | 0.39 | 90.576 |
| | | MinTraceSparse | 0.37 | 0.36 | 5.8 | 90.576 |
| WLS by variance | 42,840 | calibre | 0.039 | 0.037 | 0.37 | 89.631 |
| | | MinTraceSparse | 43 | 45 | 5.7 | 89.643 |
| MinT with shrinkage | 19,054 | calibre | 0.47 | 0.11 | 0.44 | 63.560 |
| | | MinTrace | 80 | 33 | 17.8 | 64.204 |
| MinT with shrinkage | 42,840 | calibre | 1.05 | 0.23 | 0.87 | 87.363 |
| | | MinTrace | | | over 20 | |

- calibre solves one sparse system over the groups. `MinTraceSparse` iterates for each day until a tolerance of 1e-5, which it doesn't let you change. So its OLS is up to 47 units
  away from the exact answer on a node of M5. With 1e-11, the same solver came within 0.002 units of calibre on the two days that I tried.
- `MinTrace` is dense. Half of the items of M5 don't fit in 20 GB.
- For WLS by variance they take the variance around the mean, and calibre the mean square.

## How it measures

- Each run is a process of its own, and the stacks take turns. Before the timing, both answer once, and the script stops when the forecasts, the table of the trees or the errors behind the bounds aren't the same.
- The time is the first call, after the data is loaded. In the two plans it is the whole process. These releases don't use numba, so there's nothing to compile first.
- The peak is the footprint of the process and its children. A run above 20 GB is stopped.
- When their stack has two ways, the table has the faster one. LightGBM is faster on the 6 fastest cores than on all 18, so it gets these.
- Part of the gap is the form of the answer. They give a long table with ids and dates, 24 million rows for the first question, and calibre gives an array.
- Their ARIMA fits by least squares and then by maximum likelihood, and calibre stops after the first. On M5, 85% of the forecasts are within 2% of each other. Their `CSS` option skips the second fit too,
  but its MAE is 1.69.
- The trees have the same 20 columns and 2.35 million rows, and three seeds each. The seeds overlap, so neither side has better trees here.
