# Which past errors should `MinTShrink` learn from?

- **(a) Around their mean, or around 0? Leave it at 0.** With one-step errors, as today, the mean moves the RMSE of the series and the cost by 0.8% or less in
  7 of the 8 cases. With AR(1) on M5 it saves 4.5% of the cost, then 1.3% on the last 8 orders. Its +36% on the RMSE comes from a few bad orders and does not
  survive: it is -1.7% (-3.6 to +0.3) on the last 8. It is no new default, because two losses on the MAE are confirmed, of 0.4% or less. It is no
  option, because 0 has no confirmed win on the RMSE of the series or the cost there. With the covered week, the mean loses for certain on both datasets.
- **(b) Of one step, or of the week that the order covers? Leave it at one step.** On M5 the covered week saves 7.7% then 6.5% of the cost with AR(1), and costs
  1.2% then 1.9% more with the trees. AR(1) with it still costs 13% more than the trees with one step, then 9%, so it only helps a forecast that nobody should
  order with. Its bounds hold 55 to 76% of the time on M5 and aim at 83%. A backtest can tell which side wins, but that is a rule to run and to explain for a
  gain that a better forecast beats.
- **To try (b) anyway**, sum the errors over the steps of `policy.target()`, and give them to `FitErrors.new` with a horizon of 1, as `past_errors` does in
  [`versions.blood`](versions.blood). Leave out the last 2 weekly origins, whose week is not over.

## What ran, and what it gave

VN2 by week and all of M5 by day, with the path and the costs of the two pipelines, on 6 early blocks of 8 weekly orders. `MinTShrink` of today learns from 52
weekly origins, the four versions from the 50 whose covered week is over. The RMSE is on the covered week, with weights fitted at each order. For the cost
they are fitted once a block, and also reconcile the year that sets the bounds.

**"Seasonal naive" is a mix**: `SeasonalNaive` for the series, and a window average for every group, of 28 days on M5 and 13 weeks on VN2. `SeasonalNaive` on
every node already adds up, so a reconciler has nothing to move. The other three forecast every node.

### RMSE of the series / cost / bounds that hold, in %, early blocks

| Forecasts | none | `WlsVar` | `MinTShrink` of today | one step, around 0 | covered week, around 0 |
|---|---:|---:|---:|---:|---:|
| VN2, averages | 7.42 / 43,509 / 86 | +2.3 / -0.4 / 85 | -1.0 / -1.8 / 85 | -0.6 / -2.1 / 85 | -0.7 / -2.8 / 84 |
| VN2, seasonal naive | 6.62 / 46,414 / 86 | +3.6 / -1.4 / 86 | -5.2 / -3.6 / 81 | -4.4 / -2.5 / 82 | -5.9 / -3.2 / 81 |
| VN2, AR(1) | 7.10 / 41,197 / 86 | +0.0 / +0.4 / 86 | -0.5 / +0.6 / 86 | -0.6 / +0.5 / 86 | -0.4 / +0.1 / 86 |
| VN2, trees | 5.93 / 38,744 / 86 | +1.9 / +0.2 / 86 | +1.5 / -0.4 / 86 | +1.3 / -0.3 / 86 | +0.1 / -0.5 / 86 |
| M5, averages | 10.91 / 4,167,806 / 84 | -0.6 / -0.0 / 84 | -0.6 / -0.0 / 84 | -0.6 / -0.0 / 84 | -4.9 / +0.4 / 76 |
| M5, seasonal naive | 11.76 / 4,737,729 / 84 | -4.2 / -2.2 / 84 | +29.2 / +46.7 / 81 | +31.6 / +45.1 / 82 | -11.3 / -2.9 / 58 |
| M5, AR(1) | 12.60 / 4,702,630 / 82 | -0.1 / -0.5 / 82 | +4.8 / +11.5 / 80 | +2.2 / +5.7 / 81 | -16.8 / -2.4 / 69 |
| M5, trees | 10.28 / 4,046,172 / 84 | -0.2 / +0.0 / 84 | -0.2 / +0.0 / 84 | -0.2 / +0.0 / 84 | +5.8 / +1.2 / 70 |

The first column has values, the others changes. The 47% is for the mix, not for plain `SeasonalNaive`. `WlsVar` avoids it, a test I did not plan.

### Against one step around 0, early blocks

| Forecasts | (a) one step, RMSE, series | (a) one step, cost | (b) around 0, RMSE, series | (b) around 0, cost |
|---|---:|---:|---:|---:|
| VN2, averages | +0.3% (+0.1 to +0.3), 4/6 | +0.2% (+0.1 to +0.3), 5/6 | -0.2% (-0.7 to +0.7), 3/6 | -0.7% (-1.1 to -0.2), 3/6 |
| VN2, seasonal naive | -0.5% (-1.4 to +1.4), 2/6 | -0.8% (-1.7 to -0.1), 6/6 | -1.5% (-4.7 to -0.0), 4/6 | -0.6% (-1.0 to -0.2), 4/6 |
| VN2, AR(1) | +0.2% (-0.0 to +0.6), 5/6 | -0.1% (-0.4 to +0.1), 4/6 | +0.2% (-0.3 to +0.5), 2/6 | -0.4% (-0.7 to -0.1), 5/6 |
| VN2, trees | +0.3% (-0.0 to +0.8), 6/6 | -0.2% (-0.4 to +0.1), 5/6 | -1.2% (-1.9 to -0.3), 4/6 | -0.2% (-0.6 to +0.3), 5/6 |
| M5, averages | +0.0% (-0.0 to +0.1), 5/6 | -0.0% (-0.0 to -0.0), 4/6 | **-4.3% (-5.4 to -3.1), 6/6** | +0.4% (+0.1 to +0.7), 4/6 |
| M5, seasonal naive | +0.5% (+0.1 to +0.9), 6/6 | -0.1% (-0.2 to +0.0), 1/6 | **-32.6% (-35.1 to -29.9), 6/6** | **-33.1% (-34.0 to -32.2), 6/6** |
| M5, AR(1) | +35.6% (+30.2 to +43.6), 3/6 | **-4.5% (-5.0 to -4.0), 5/6** | **-18.6% (-23.2 to -13.7), 6/6** | **-7.7% (-8.9 to -6.6), 5/6** |
| M5, trees | +0.0% (-0.0 to +0.0), 2/6 | +0.0% (-0.0 to +0.0), 5/6 | **+5.9% (+5.4 to +6.4), 6/6** | **+1.2% (+0.8 to +1.6), 5/6** |

### Against one step around 0, last 8 orders

| Forecasts | (a) one step, RMSE, series | (a) one step, cost | (b) around 0, RMSE, series | (b) around 0, cost |
|---|---:|---:|---:|---:|
| VN2, averages | +0.1% (-0.1 to +0.3) | +0.2% (-0.0 to +0.4) | +1.9% (-2.5 to +7.7) | -0.7% (-2.8 to +1.3) |
| VN2, seasonal naive | +0.8% (+0.2 to +1.7) | +0.0% (-1.2 to +1.6) | +1.6% (+0.6 to +2.0) | +0.3% (-0.2 to +1.1) |
| VN2, AR(1) | +0.5% (-0.4 to +1.6) | -0.2% (-0.6 to +0.2) | -0.2% (-0.7 to +0.3) | +0.6% (-0.1 to +1.1) |
| VN2, trees | +0.8% (+0.5 to +1.3) | +0.6% (+0.1 to +1.0) | -1.9% (-3.9 to -0.6) | -1.3% (-1.9 to -0.4) |
| M5, averages | +0.0% (-0.0 to +0.0) | -0.0% (-0.0 to +0.0) | -1.5% (-3.7 to +0.4) | -1.5% (-2.1 to -0.9) |
| M5, seasonal naive | +0.2% (+0.1 to +0.3) | +0.1% (+0.0 to +0.2) | **-8.3% (-9.4 to -7.3)** | -0.5% (-1.5 to +0.7) |
| M5, AR(1) | -1.7% (-3.6 to +0.3) | **-1.3% (-1.9 to -0.7)** | **-25.5% (-29.9 to -21.0)** | **-6.5% (-8.5 to -4.5)** |
| M5, trees | -0.0% (-0.0 to +0.0) | -0.0% (-0.0 to +0.0) | **+4.5% (+3.6 to +5.5)** | **+1.9% (+1.1 to +2.6)** |

A minus is a gain. In brackets, 95% of 2,000 draws of whole products, then the blocks with that sign. Bold survives, or is confirmed.

- **Survives**: p below 5% after Holm for all 160 comparisons (4 changes, 8 cases, RMSE and MAE of series and groups, and cost), and the same sign in 5 of 6 blocks.
  68 pass the p and 52 both. **Confirmed**: same sign on the last 8 orders, read once, with a range that leaves out 0. 39 are.
- **Default**: a confirmed gain on the RMSE of the series or the cost, and no confirmed loss. **Option**: a confirmed win for each side on one of these two, and
  something that the user sees before the order tells them apart.
- **The backtest as a rule for (b)**: on the cost, the early blocks pick the covered week for seasonal naive and AR(1) on M5. The last 8 orders then give -0.5% (not
  sure) and -6.5%. It avoids the 1.9% of the trees on M5, and misses 1.5% with the M5 averages and 1.3% with the VN2 trees.
  It needs the strict p, 5% over 160: a plain 5% also picks AR(1) on VN2, which then costs 0.6% more (-0.1 to +1.1).
  This is no blind test: I wrote this rule after I read the last 8 orders, and the others before.

## Why, one step / covered week

| Forecasts | left | mean, series | mean, groups | by luck | shrinkage, 0 | condition, 0 | year / orders |
|---|---:|---:|---:|---:|---:|---:|---:|
| VN2, averages | 51 / 41 | 0.6 / 0.9 | 0.3 / 0.7 | 1.9 / 2.5 | 0.59 / 0.54 | 100 / 134 | 0.84 / 0.79 / 0.72 |
| VN2, seasonal naive | 31 / 29 | 9.3 / 9.4 | 0.8 / 1.2 | 3.2 / 3.4 | 0.72 / 0.72 | 44 / 47 | 1.15 / 0.73 / 0.72 |
| VN2, AR(1) | 51 / 35 | 4.2 / 7.3 | 4.9 / 10.2 | 2.0 / 2.9 | 0.69 / 0.63 | 63 / 97 | 0.86 / 0.85 / 0.84 |
| VN2, trees | 52 / 44 | 2.7 / 4.0 | 2.2 / 4.3 | 1.9 / 2.3 | 0.83 / 0.80 | 20 / 24 | 1.02 / 0.93 / 0.89 |
| M5, averages | 51 / 22 | 3.0 / 2.5 | 3.4 / 3.5 | 1.9 / 4.6 | 1.00 / 0.64 | 1 / 1,839 | 1.02 / 1.03 / 0.55 |
| M5, seasonal naive | 52 / 50 | 0.1 / 0.5 | 3.4 / 1.4 | 1.9 / 2.0 | 0.86 / 0.80 | 249 / 424 | 1.06 / 0.38 / 0.09 |
| M5, AR(1) | 36 / 15 | 10.1 / 20.1 | 12.7 / 26.6 | 2.8 / 6.7 | 0.71 / 0.28 | 1,906 / 24,106 | 1.03 / 0.97 / 0.35 |
| M5, trees | 51 / 41 | 3.9 / 4.1 | 3.1 / 3.3 | 2.0 / 2.4 | 1.00 / 0.80 | 1 / 483 | 1.06 / 1.06 / 0.31 |

`left`: periods after the correlation between them, of 52 / 50. `mean`: share of the squared mean in the mean square, in %, and `by luck` without a bias. The
condition is that of the shrunk correlations. `year / orders`: RMSE of the year that teaches over that of the orders, for none, one step and covered week.

- **The mean is above luck in all cases but the VN2 averages**: AR(1) and the trees on both datasets, the series of VN2 seasonal naive (9%), and with one step the M5
  averages and the groups of M5 seasonal naive. It is largest with AR(1) on M5, 10 to 27%. There 0 is better with the covered week only, where the mean adds
  24% then 61% to the RMSE.
- **One step is a Monday on M5**, and an order covers a week. On VN2 both are a week, and (b) changes little.
- **50 weeks are few for 42,840 nodes.** On M5 the covered week makes the errors of its own year 0.09 to 0.55 of those that follow. The bounds come from that year,
  so they are too low. Shrinkage and condition are no rule: seasonal naive and trees on M5 are close on both.

[MinT](https://robjhyndman.com/papers/MinT.pdf) (working paper of 2017, I did not read that of 2019) does what calibre does: mean products of one-step errors, for
forecasts it assumes unbiased, and one matrix up to a scale for every horizon. It warns of "possibly adverse effects" of the latter.
[Schafer and Strimmer](https://strimmerlab.github.io/publications/journals/shrinkcov2005.pdf) take the covariance around the mean, as hierarchicalforecast does.

## Limits

The gaps that started this (18.20 to 16.91 on VN2, 63.56 against 64.20 on M5) come from origins inside the last 8 weeks, so they are not evidence. Only the blocks
show the luck of the weeks, and by luck 1 comparison in 5 has its sign in 5 of the 6. I did not try bounds from another year than the weights, which could mend them.

## Run it again

`./run.py` prints these tables, and `./run.py details` the rest: `Ols`, `WlsStruct`, the median order, the groups, the mean on the covered week, and the levels.
`./run.py check` runs the proofs, and `./run.py final` reads the last 8 orders. It needs `blood` 0.0.22, `uv`, the files in `~/data` and 3 GB in `dist/`. The first
run takes 10 to 30 minutes, at most 8 threads, and about 9 GB for the trees of M5.
