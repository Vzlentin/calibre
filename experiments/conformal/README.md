# Which conformal method is best, for the bounds and for the money

For the orders, add the margin of `Split` to the forecast: the margin that would have covered the sales in 83% of the last 52
weeks.
With the better of the two forecasts here, this costs 5% less on M5 (3,049 Walmart products in 10 stores) than to order the
forecast alone, but on VN2 (an ordering competition with 599 series) it saves nothing.
No other method is cheaper for sure, and three of them cost 8 to 21% more on M5: `Online risk`, `Bellman` and the quantile
tracker with large steps.
Without those three, a better forecast saves more than another method: 8% on M5, where the methods stay within 5% of `Split`.
When the margin must also hold just after a jump in sales, take `DtACI, capped`, which asks for more after each miss: on M5 it
holds in 81 to 85% of those weeks, against 68 to 77% for `Split`, at about the same cost.

## What the methods do

Every method looks at how far the sales went above the forecast in the past, and adds a margin to the next forecast. The
forecast plus the margin is the bound. A miss is a week where the sales go above it.

| Method | How it sets the margin |
|---|---|
| Split | the margin that would have covered the asked share of the last 52 weeks |
| NexCP | the same, but a recent week counts more than an old one. A smaller `rho` forgets faster |
| ACI | the same as `Split`, but it asks for a higher share after a miss and a lower one after a hit. `gamma` is the size of that step |
| DtACI | eight `ACI` with different steps, and their mean. Those that did well lately count more |
| PID | a margin that follows the misses, and also their sum so far |
| Quantile tracker | the margin goes up by a fixed step after a miss, and down by a smaller one after a hit. `lr` is the step in units |
| Risk control | the smallest margin of a fixed list with few enough misses in the whole past |
| KM split, KM ACI | `Split` and `ACI`, but they know that sales without stock can hide more demand |
| Online risk | the margin moves a little each week, by how much was missed |
| Bellman | the cheapest margins for the next three weeks together, when a miss has a price |
| EnbPI | the narrowest interval that would have held the asked share of the last 52 weeks |
| SPCI | the same, but 100 trees say which past weeks look like this one |

`ACI` and `DtACI` can ask for more than any past week can give, and then they have no bound. With `capped`, they take the
largest margin of the last 52 weeks instead.

## What ran

| | VN2 | M5 |
|---|---|---|
| Sales | 599 series, 165 weeks | 30,490 series, 1,939 days added up into 277 weeks |
| Nodes with the groups | 740 | 42,840 |
| Weeks that chose the settings | 26 | 52 |
| Weeks of the report, after those | 52 | 52 |

Every method gets the same two forecasts: an average of 13 weeks, and the boosted trees of `vn2/pipeline.blood`, fitted
again every 13 weeks. A group is the sum of the forecasts of its series.

An order arrives after two weeks and covers the third one, with `ProjectedOrderUpTo` as in VN2. A unit in stock costs 0.2 a
week and a lost sale costs 1.0, so the level for the orders is 1.0 / 1.2 = 83.3%. These are the costs of VN2. M5 has no
costs of its own, so its money is only good for comparing methods.

The first row of a method has the default settings of the Python calibre. The earlier weeks can add two more rows: the setting
with the lowest pinball loss, and the one that came closest to 83.3% in the weeks after a rise. For that second choice a week
without a bound is a miss, because the reader needs a number then. The cost tables show a setting when one of the two
forecasts chose it. No setting comes from the weeks of the report, only the comparison between methods does.
`methods.blood` has all of them. The window of `EnbPI` and `SPCI`, the lags of `SPCI`, the step of the quantile tracker
and the grid of `Risk control` have no default, so those are my choice.

## How to read the tables

- `held at 83%`: share of the weeks where the sales stayed at or below a bound that was asked for 83.3%
- `off at 83%`: share of the series that are more than 5 points away from it. A year is only 52 weeks, so even a perfect
  bound is off for a third of the series. The last row gives that share
- `no bound`: share of the weeks where the method gave an infinite bound. It counts as held, and the order then follows the
  forecast
- `no bound after a rise`: the same share, in the weeks of `after a rise`
- `height`: units between the forecast and the bound, at 83.3%. It leaves out the infinite bounds
- `loss`: pinball loss at 83.3%, in units. The forecast takes the place of an infinite bound, as in the orders
- `rare`: series without a sale in more than half of the weeks of the year before, counted from their first sale: 115 in
  VN2, 5,012 in M5
- `after a rise`, `after a fall`: the last 4 weeks sold at least twice, or at most half, of the 13 weeks before them, and one
  of the two averages is 5 units or more. The first 17 weeks of a product don't count, because a launch isn't a jump
- the range of a cost comes from drawing the series again 2,000 times and holds 95% of the draws. `against Split` uses the
  same draws for both
- bold in the table of the earlier weeks: the setting that won, for the loss or after a rise

A method with two ends (`EnbPI`, `SPCI`) is asked for the interval whose upper end would be the bound if both tails were
equal: 66.7% for 83.3%. That's why its intervals are at 60%, 67% and 80%.

### The earlier weeks, which chose the settings

| Method | VN2, average of 13 weeks, loss | held after a rise | VN2, boosted trees, loss | held after a rise | M5, average of 13 weeks, loss | held after a rise | M5, boosted trees, loss | held after a rise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Split | 0.921 | 87.3 | 0.834 | **83.3** | 1.609 | 69.3 | 1.476 | 79.4 |
| Split, 26 weeks | 0.959 | 88.6 | 0.860 | 85.9 | 1.694 | **74.1** | 1.525 | **80.4** |
| Split, all weeks | **0.920** | **87.0** | **0.834** | 83.3 | **1.593** | 67.2 | **1.469** | 79.0 |
| NexCP | 0.926 | 87.8 | 0.838 | 84.6 | **1.592** | 69.9 | **1.466** | 80.3 |
| NexCP, rho 0.97 | 0.944 | 89.7 | 0.849 | 88.3 | 1.603 | **76.2** | 1.474 | **83.6** |
| NexCP, rho 0.995 | **0.924** | **87.5** | **0.836** | **84.4** | 1.593 | 68.6 | 1.467 | 79.6 |
| ACI | 0.999 | 70.8 | 0.897 | 77.2 | 1.735 | 60.3 | 1.566 | 70.9 |
| ACI, capped | 1.039 | 89.9 | 0.926 | 89.1 | 1.791 | **81.9** | 1.622 | **86.3** |
| ACI, gamma 0.01 | **0.928** | **86.7** | **0.841** | **83.3** | **1.632** | 70.0 | **1.487** | 79.3 |
| DtACI | **0.961** | **83.6** | **0.872** | **85.7** | 1.652 | 71.9 | **1.518** | 79.1 |
| DtACI, capped | 0.968 | 91.0 | 0.877 | 89.9 | **1.639** | **82.0** | 1.522 | **86.7** |
| PID | **0.942** | 86.7 | **0.862** | 85.4 | **1.632** | **70.2** | **1.512** | **80.9** |
| PID, ki 0.1 | 0.950 | **85.7** | 0.868 | 84.9 | 1.637 | 69.3 | 1.519 | 80.6 |
| PID, ki 0 | 0.951 | 85.7 | 0.869 | **84.1** | 1.639 | 69.0 | 1.521 | 80.4 |
| Quantile tracker | **0.979** | **85.4** | **0.874** | **84.9** | **1.638** | 68.3 | **1.498** | **80.2** |
| Quantile tracker, lr 0.2 | 0.982 | 75.6 | 0.900 | 71.6 | 1.769 | 46.8 | 1.609 | 66.7 |
| Quantile tracker, lr 5 | 1.371 | 95.5 | 1.295 | 96.0 | 1.939 | **89.0** | 1.841 | 91.8 |
| KM split | **0.928** | 87.3 | 0.840 | **83.8** | **1.609** | **69.3** | **1.476** | **79.4** |
| KM split, pooled | 0.945 | **82.0** | **0.832** | 76.4 | 1.669 | 52.9 | 1.515 | 76.1 |
| KM ACI | 0.995 | 74.0 | 0.897 | 78.2 | 1.737 | 60.1 | 1.569 | 70.8 |
| KM ACI, gamma 0.01 | **0.931** | **88.6** | **0.842** | **84.1** | **1.633** | **70.5** | **1.489** | **79.6** |
| Online risk | 1.190 | 66.8 | 1.091 | 63.4 | 2.827 | 37.7 | 2.635 | 53.2 |
| Online risk, misses | 1.143 | 69.0 | **1.034** | 65.0 | 2.758 | 38.9 | 2.563 | 54.6 |
| Online risk, misses scaled | **1.143** | **72.7** | 1.048 | **69.2** | **2.230** | **44.9** | **2.050** | **61.8** |
| Bellman | **1.180** | **61.5** | **1.140** | **55.4** | **2.185** | **30.5** | **1.970** | **52.0** |
| Bellman, gamma 0.1 | 1.180 | 61.5 | 1.144 | 55.2 | 2.195 | 29.9 | 2.001 | 51.5 |
| EnbPI | **0.985** | **75.3** | 0.906 | **66.8** | 1.683 | 52.3 | 1.540 | 67.1 |
| EnbPI, 26 weeks | 1.022 | 75.3 | 0.933 | 66.6 | 1.814 | 48.5 | 1.601 | 62.9 |
| EnbPI, all weeks | 0.985 | 75.3 | **0.906** | 66.6 | **1.659** | **53.9** | **1.526** | **69.0** |

On M5 the choice after a rise is `ACI, capped` and `DtACI, capped` with both forecasts. On VN2 it is a setting without a cap.

## The money

### Cost of a year of orders on VN2, in thousands

| Method | average of 13 weeks, cost | against Split | boosted trees, cost | against Split |
|---|---:|---:|---:|---:|
| Forecast alone | 43.2 (35.7 to 51.5) | -3.9% (-5.0 to -2.9) | 38.4 (32.0 to 45.3) | -2.2% (-4.9 to +0.2) |
| Split | 45.0 (37.3 to 53.5) |  | 39.3 (33.4 to 45.6) |  |
| Split, all weeks | 44.8 (37.2 to 53.3) | -0.4% (-0.7 to -0.1) | 39.1 (33.3 to 45.4) | -0.5% (-0.9 to -0.0) |
| NexCP | 45.0 (37.4 to 53.5) | +0.1% (-0.1 to +0.4) | 39.2 (33.4 to 45.5) | -0.3% (-0.6 to +0.1) |
| NexCP, rho 0.995 | 44.9 (37.3 to 53.4) | -0.2% (-0.5 to +0.1) | 39.1 (33.3 to 45.4) | -0.4% (-0.8 to -0.0) |
| ACI | 47.4 (39.4 to 56.5) | +5.5% (+4.5 to +6.5) | 40.1 (34.0 to 46.8) | +2.1% (+1.2 to +3.0) |
| ACI, gamma 0.01 | 45.0 (37.2 to 53.5) | -0.0% (-0.5 to +0.5) | 39.0 (33.0 to 45.5) | -0.7% (-1.3 to -0.1) |
| DtACI | 46.1 (38.2 to 55.1) | +2.5% (+1.7 to +3.4) | 39.7 (33.7 to 46.3) | +1.1% (+0.6 to +1.7) |
| PID | 46.0 (38.1 to 54.7) | +2.3% (+1.4 to +3.3) | 39.8 (33.8 to 46.3) | +1.3% (+0.4 to +2.4) |
| PID, ki 0.1 | 46.0 (38.1 to 54.6) | +2.2% (+1.3 to +3.3) | 39.9 (33.9 to 46.3) | +1.5% (+0.5 to +2.7) |
| PID, ki 0 | 46.0 (38.2 to 54.7) | +2.3% (+1.3 to +3.4) | 40.0 (34.0 to 46.4) | +1.7% (+0.7 to +3.0) |
| Quantile tracker | 46.0 (38.6 to 54.1) | +2.2% (+1.0 to +3.6) | 39.9 (34.0 to 46.3) | +1.6% (+0.7 to +2.4) |
| Risk control | 45.1 (37.5 to 53.6) | +0.3% (-0.1 to +0.6) | 39.5 (33.6 to 45.8) | +0.4% (-0.0 to +0.9) |
| KM split | 45.0 (37.4 to 53.5) | +0.1% (+0.0 to +0.1) | 39.3 (33.4 to 45.6) | +0.1% (+0.0 to +0.1) |
| KM split, pooled | 44.2 (36.8 to 52.3) | -1.8% (-2.6 to -1.0) | 39.3 (33.2 to 45.8) | -0.1% (-1.5 to +1.2) |
| KM ACI | 47.4 (39.4 to 56.5) | +5.5% (+3.5 to +7.7) | 40.1 (33.9 to 46.8) | +2.0% (+0.7 to +3.7) |
| KM ACI, gamma 0.01 | 45.2 (37.4 to 53.8) | +0.5% (-0.1 to +1.0) | 39.2 (33.1 to 45.6) | -0.3% (-0.9 to +0.3) |
| Online risk | 45.9 (38.1 to 54.5) | +2.1% (-0.1 to +4.6) | 40.7 (34.5 to 47.5) | +3.5% (+0.7 to +7.1) |
| Online risk, misses | 45.5 (37.7 to 54.0) | +1.2% (-0.9 to +3.7) | 40.5 (34.2 to 47.3) | +3.0% (+0.2 to +6.5) |
| Online risk, misses scaled | 47.7 (38.9 to 57.8) | +6.2% (+0.2 to +17.2) | 42.2 (35.3 to 50.2) | +7.3% (+1.1 to +19.0) |
| Bellman | 44.1 (36.5 to 52.7) | -1.9% (-3.3 to -0.4) | 39.1 (32.6 to 46.0) | -0.5% (-3.1 to +1.9) |
| EnbPI | 43.3 (35.7 to 51.6) | -3.8% (-4.8 to -2.9) | 37.5 (31.6 to 43.9) | -4.6% (-5.9 to -3.3) |
| EnbPI, all weeks | 43.2 (35.8 to 51.5) | -3.9% (-4.7 to -3.3) | 37.5 (31.6 to 43.9) | -4.5% (-5.8 to -3.3) |
| SPCI | 44.2 (36.8 to 52.5) | -1.7% (-2.6 to -0.7) | 38.3 (32.2 to 44.9) | -2.5% (-4.1 to -1.0) |

average of 13 weeks: the lowest cost is that of EnbPI, all weeks. The ranges that do not overlap with its range: none.
boosted trees: the lowest cost is that of EnbPI. The ranges that do not overlap with its range: none.

### Cost of the six orders of the competition on VN2, in thousands

| Method | average of 13 weeks, cost | against Split | boosted trees, cost | against Split |
|---|---:|---:|---:|---:|
| Forecast alone | 4.220 (3.594 to 4.956) | +5.3% (-0.6 to +11.2) | 3.820 (3.362 to 4.318) | -4.1% (-8.7 to +0.9) |
| Split | 4.008 (3.435 to 4.641) |  | 3.982 (3.488 to 4.499) |  |
| Split, all weeks | 3.972 (3.421 to 4.589) | -0.9% (-2.6 to +0.6) | 3.943 (3.500 to 4.416) | -1.0% (-3.1 to +1.0) |
| NexCP | 4.002 (3.438 to 4.626) | -0.1% (-1.4 to +1.0) | 3.957 (3.501 to 4.439) | -0.6% (-2.3 to +0.9) |
| NexCP, rho 0.995 | 3.985 (3.434 to 4.600) | -0.6% (-2.1 to +0.7) | 3.949 (3.497 to 4.421) | -0.8% (-2.8 to +0.9) |
| ACI | 4.228 (3.589 to 4.964) | +5.5% (+2.4 to +8.9) | 4.075 (3.475 to 4.712) | +2.3% (-1.7 to +7.0) |
| ACI, gamma 0.01 | 4.046 (3.453 to 4.707) | +1.0% (-0.1 to +1.9) | 4.007 (3.441 to 4.612) | +0.6% (-1.9 to +3.6) |
| DtACI | 4.111 (3.505 to 4.786) | +2.6% (+0.5 to +4.8) | 3.979 (3.465 to 4.515) | -0.1% (-1.4 to +1.3) |
| PID | 4.063 (3.456 to 4.753) | +1.4% (-2.1 to +5.4) | 4.008 (3.519 to 4.550) | +0.7% (-1.3 to +2.9) |
| PID, ki 0.1 | 4.077 (3.471 to 4.770) | +1.7% (-1.8 to +5.6) | 3.953 (3.482 to 4.458) | -0.7% (-2.6 to +1.3) |
| PID, ki 0 | 4.065 (3.471 to 4.744) | +1.4% (-2.0 to +5.1) | 3.974 (3.497 to 4.487) | -0.2% (-2.1 to +1.8) |
| Quantile tracker | 4.126 (3.568 to 4.770) | +2.9% (-1.0 to +6.3) | 3.898 (3.496 to 4.337) | -2.1% (-5.4 to +1.1) |
| Risk control | 3.990 (3.430 to 4.607) | -0.5% (-2.0 to +0.9) | 3.979 (3.529 to 4.457) | -0.1% (-2.0 to +1.7) |
| KM split | 4.006 (3.434 to 4.641) | -0.0% (-0.1 to +0.0) | 3.980 (3.483 to 4.497) | -0.1% (-0.2 to +0.1) |
| KM split, pooled | 3.928 (3.366 to 4.570) | -2.0% (-6.8 to +2.3) | 3.843 (3.440 to 4.296) | -3.5% (-7.0 to -0.0) |
| KM ACI | 4.294 (3.610 to 5.078) | +7.1% (+2.9 to +11.8) | 4.082 (3.479 to 4.747) | +2.5% (-1.8 to +7.6) |
| KM ACI, gamma 0.01 | 4.054 (3.456 to 4.717) | +1.2% (+0.1 to +2.1) | 4.034 (3.472 to 4.649) | +1.3% (-1.4 to +4.4) |
| Online risk | 4.066 (3.509 to 4.695) | +1.4% (-3.3 to +6.8) | 4.078 (3.568 to 4.622) | +2.4% (-3.3 to +8.8) |
| Online risk, misses | 4.017 (3.462 to 4.643) | +0.2% (-4.2 to +5.2) | 4.060 (3.555 to 4.601) | +1.9% (-3.8 to +8.3) |
| Online risk, misses scaled | 4.176 (3.503 to 4.971) | +4.2% (-2.8 to +16.1) | 4.247 (3.608 to 5.028) | +6.7% (-2.3 to +21.4) |
| Bellman | 4.571 (3.798 to 5.434) | +14.1% (+6.9 to +22.6) | 3.820 (3.388 to 4.277) | -4.1% (-8.4 to +0.8) |
| EnbPI | 3.993 (3.411 to 4.659) | -0.4% (-3.7 to +3.1) | 3.701 (3.283 to 4.165) | -7.1% (-10.1 to -4.1) |
| EnbPI, all weeks | 3.959 (3.398 to 4.589) | -1.2% (-4.5 to +2.0) | 3.707 (3.291 to 4.161) | -6.9% (-9.9 to -4.0) |
| SPCI | 4.198 (3.556 to 4.952) | +4.7% (+0.5 to +9.3) | 3.758 (3.330 to 4.233) | -5.6% (-9.4 to -2.0) |

average of 13 weeks: the lowest cost is that of KM split, pooled. The ranges that do not overlap with its range: none.
boosted trees: the lowest cost is that of EnbPI. The ranges that do not overlap with its range: none.

These are the six orders of VN2 from its own stock, with the costs from the third week on.

### Cost of a year of orders on M5, in thousands

| Method | average of 13 weeks, cost | against Split | boosted trees, cost | against Split |
|---|---:|---:|---:|---:|
| Forecast alone | 4,935.6 (4,830.0 to 5,042.5) | +3.5% (+3.2 to +3.8) | 4,628.8 (4,533.1 to 4,723.4) | +5.6% (+5.2 to +6.0) |
| Split | 4,770.1 (4,667.9 to 4,872.1) |  | 4,383.9 (4,295.6 to 4,471.1) |  |
| Split, 26 weeks | 4,842.5 (4,736.4 to 4,949.0) | +1.5% (+1.4 to +1.7) | 4,434.3 (4,343.5 to 4,523.5) | +1.1% (+1.0 to +1.3) |
| Split, all weeks | 4,715.3 (4,613.8 to 4,816.5) | -1.1% (-1.3 to -1.0) | 4,390.5 (4,301.2 to 4,477.8) | +0.2% (+0.0 to +0.3) |
| NexCP | 4,723.1 (4,621.3 to 4,824.6) | -1.0% (-1.1 to -0.9) | 4,377.5 (4,289.0 to 4,464.4) | -0.1% (-0.2 to -0.1) |
| NexCP, rho 0.97 | 4,750.7 (4,647.8 to 4,853.4) | -0.4% (-0.5 to -0.3) | 4,390.3 (4,301.9 to 4,478.3) | +0.1% (+0.1 to +0.2) |
| ACI | 4,935.6 (4,826.9 to 5,044.2) | +3.5% (+3.3 to +3.7) | 4,526.9 (4,433.9 to 4,620.3) | +3.3% (+3.0 to +3.5) |
| ACI, capped | 4,934.3 (4,826.4 to 5,040.5) | +3.4% (+3.2 to +3.7) | 4,566.5 (4,471.2 to 4,659.3) | +4.2% (+3.9 to +4.5) |
| ACI, gamma 0.01 | 4,790.1 (4,686.3 to 4,894.0) | +0.4% (+0.4 to +0.5) | 4,388.6 (4,299.5 to 4,476.6) | +0.1% (+0.0 to +0.2) |
| DtACI | 4,821.4 (4,716.5 to 4,925.9) | +1.1% (+0.9 to +1.2) | 4,459.1 (4,369.9 to 4,548.7) | +1.7% (+1.6 to +1.9) |
| DtACI, capped | 4,770.4 (4,667.6 to 4,873.4) | +0.0% (-0.2 to +0.2) | 4,453.2 (4,364.3 to 4,542.0) | +1.6% (+1.4 to +1.8) |
| PID | 4,754.4 (4,652.6 to 4,856.6) | -0.3% (-0.5 to -0.1) | 4,410.9 (4,322.7 to 4,500.9) | +0.6% (+0.4 to +0.9) |
| Quantile tracker | 4,726.7 (4,626.4 to 4,829.3) | -0.9% (-1.1 to -0.7) | 4,401.6 (4,314.4 to 4,490.5) | +0.4% (+0.2 to +0.7) |
| Quantile tracker, lr 5 | 5,187.7 (5,087.9 to 5,288.9) | +8.8% (+8.4 to +9.1) | 4,979.3 (4,893.3 to 5,065.1) | +13.6% (+13.2 to +14.0) |
| Risk control | 4,727.0 (4,625.3 to 4,827.9) | -0.9% (-1.0 to -0.8) | 4,399.8 (4,310.6 to 4,487.3) | +0.4% (+0.2 to +0.5) |
| KM split | 4,770.1 (4,667.9 to 4,872.1) | +0.0% (+0.0 to +0.0) | 4,383.9 (4,295.6 to 4,471.1) | +0.0% (+0.0 to +0.0) |
| KM ACI | 4,940.0 (4,830.9 to 5,049.0) | +3.6% (+3.3 to +3.8) | 4,525.6 (4,434.3 to 4,618.8) | +3.2% (+3.0 to +3.5) |
| KM ACI, gamma 0.01 | 4,793.1 (4,689.3 to 4,896.6) | +0.5% (+0.4 to +0.5) | 4,391.3 (4,302.7 to 4,479.7) | +0.2% (+0.1 to +0.2) |
| Online risk | 5,615.2 (5,484.9 to 5,746.5) | +17.7% (+16.7 to +18.9) | 5,297.3 (5,182.6 to 5,415.4) | +20.8% (+19.7 to +22.0) |
| Online risk, misses scaled | 5,195.9 (5,068.2 to 5,322.0) | +8.9% (+7.9 to +10.0) | 4,764.8 (4,653.4 to 4,872.7) | +8.7% (+7.7 to +9.7) |
| Bellman | 5,175.9 (5,065.3 to 5,287.6) | +8.5% (+8.1 to +8.9) | 4,791.1 (4,690.7 to 4,891.8) | +9.3% (+8.9 to +9.7) |
| EnbPI | 4,741.6 (4,640.3 to 4,843.8) | -0.6% (-0.7 to -0.4) | 4,382.6 (4,294.7 to 4,470.4) | -0.0% (-0.2 to +0.1) |
| EnbPI, all weeks | 4,711.8 (4,610.7 to 4,813.9) | -1.2% (-1.4 to -1.1) | 4,387.2 (4,298.5 to 4,475.5) | +0.1% (-0.1 to +0.3) |
| SPCI | 4,794.4 (4,693.8 to 4,897.5) | +0.5% (+0.3 to +0.7) | 4,453.5 (4,362.5 to 4,542.5) | +1.6% (+1.4 to +1.8) |

average of 13 weeks: the lowest cost is that of EnbPI, all weeks. The ranges that do not overlap with its range: Forecast alone; ACI; ACI, capped; Quantile tracker, lr 5; KM ACI; Online risk; Online risk, misses scaled; Bellman.
boosted trees: the lowest cost is that of NexCP. The ranges that do not overlap with its range: Forecast alone; ACI, capped; Quantile tracker, lr 5; Online risk; Online risk, misses scaled; Bellman.

The second kind of range is much narrower, because a series that is expensive with one method is expensive with all of them.
It shows a difference that holds across the series, but I don't call a winner from it. All the ranges are for one year, and
another year could move them more than another draw of the series.

On M5 the orders of `DtACI, capped` cost as much as those of `Split` with the average, and 1.6% more with the trees. The ranges
overlap in both cases. The orders of `ACI, capped` cost 3 to 4% more. With the trees, the range of `Split` ends at 4,471.1 and
that of `ACI, capped` starts at 4,471.2, which is too close to call.

`EnbPI` looks 4 to 5% cheaper on VN2, but it aims too low: it holds 73 to 77% of the weeks instead of 83%. `Split` at 70%
costs the same:

### Cost of a year with Split at other levels, in thousands

| Sales and forecast | Level | Cost | against 83% |
|---|---:|---:|---:|
| VN2, average of 13 weeks | 60% | 43.4 (35.9 to 51.5) | -3.5% (-4.3 to -2.6) |
| VN2, average of 13 weeks | 70% | 43.0 (35.6 to 51.3) | -4.3% (-4.9 to -3.6) |
| VN2, average of 13 weeks | 80% | 44.0 (36.5 to 52.4) | -2.1% (-2.4 to -1.7) |
| VN2, average of 13 weeks | 83% | 45.0 (37.3 to 53.5) |  |
| VN2, average of 13 weeks | 90% | 48.4 (40.2 to 57.6) | +7.6% (+6.9 to +8.5) |
| VN2, boosted trees | 60% | 38.1 (31.8 to 44.8) | -3.1% (-5.3 to -1.0) |
| VN2, boosted trees | 70% | 37.5 (31.6 to 43.9) | -4.5% (-5.9 to -3.2) |
| VN2, boosted trees | 80% | 38.4 (32.6 to 44.8) | -2.2% (-2.8 to -1.7) |
| VN2, boosted trees | 83% | 39.3 (33.4 to 45.6) |  |
| VN2, boosted trees | 90% | 42.3 (36.1 to 49.0) | +7.6% (+6.7 to +8.8) |
| M5, average of 13 weeks | 60% | 4,836.8 (4,735.8 to 4,939.2) | +1.4% (+1.2 to +1.6) |
| M5, average of 13 weeks | 70% | 4,717.2 (4,615.0 to 4,818.5) | -1.1% (-1.3 to -1.0) |
| M5, average of 13 weeks | 80% | 4,725.6 (4,624.1 to 4,826.6) | -0.9% (-1.0 to -0.9) |
| M5, average of 13 weeks | 83% | 4,770.1 (4,667.9 to 4,872.1) |  |
| M5, average of 13 weeks | 90% | 4,927.7 (4,822.6 to 5,033.0) | +3.3% (+3.2 to +3.4) |
| M5, boosted trees | 60% | 4,523.9 (4,434.7 to 4,613.8) | +3.2% (+2.9 to +3.5) |
| M5, boosted trees | 70% | 4,378.4 (4,291.5 to 4,465.5) | -0.1% (-0.3 to +0.0) |
| M5, boosted trees | 80% | 4,352.3 (4,264.8 to 4,438.2) | -0.7% (-0.8 to -0.7) |
| M5, boosted trees | 83% | 4,383.9 (4,295.6 to 4,471.1) |  |
| M5, boosted trees | 90% | 4,535.3 (4,444.3 to 4,626.8) | +3.5% (+3.3 to +3.6) |

So that gain comes from the level, not from the method. The ratio of the two costs looks like too high a level here, probably
because a unit that doesn't sell stays in stock and sells later. I saw this on the weeks of the report, and every range
of this table overlaps with that of its 83%, so try a lower level on earlier weeks before you use it.

## The bounds

### Bounds on VN2, average of 13 weeks

| Method | held at 80% | held at 83% | held at 90% | off at 80% | off at 83% | off at 90% | no bound | height | loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast alone | 60.0 | 60.0 | 60.0 | 97.3 | 99.7 | 99.8 | 0.0 | 0.00 | 0.998 |
| Split | 82.5 | 86.4 | 91.7 | 35.4 | 41.1 | 23.4 | 0.0 | 2.48 | 0.813 |
| Split, all weeks | 82.5 | 85.7 | 91.9 | 41.2 | 43.6 | 27.9 | 0.0 | 2.34 | 0.813 |
| NexCP | 82.7 | 86.0 | 92.2 | 38.2 | 40.9 | 25.9 | 0.0 | 2.41 | 0.816 |
| NexCP, rho 0.995 | 82.7 | 85.8 | 92.0 | 40.1 | 41.6 | 27.0 | 0.0 | 2.38 | 0.814 |
| ACI | 79.7 | 83.2 | 90.0 | 25.2 | 19.2 | 10.7 | 1.2 | 2.58 | 0.889 |
| ACI, gamma 0.01 | 80.5 | 83.9 | 90.7 | 32.9 | 32.1 | 17.9 | 0.0 | 2.26 | 0.824 |
| DtACI | 81.9 | 85.4 | 91.8 | 28.0 | 32.6 | 19.9 | 0.1 | 2.58 | 0.845 |
| PID | 81.3 | 85.0 | 91.3 | 28.7 | 33.4 | 27.0 | 0.0 | 2.57 | 0.847 |
| PID, ki 0.1 | 81.6 | 85.2 | 91.4 | 29.9 | 34.9 | 28.0 | 0.0 | 2.57 | 0.846 |
| Quantile tracker | 80.1 | 83.3 | 90.0 | 8.2 | 9.2 | 8.7 | 0.0 | 2.24 | 0.867 |
| Risk control | 83.6 | 86.5 | 92.4 | 44.7 | 49.2 | 31.2 | 0.0 | 2.48 | 0.817 |
| KM split | 83.0 | 86.5 | 92.0 | 37.2 | 42.2 | 23.7 | 0.0 | 2.50 | 0.813 |
| KM split, pooled | 81.9 | 85.3 | 91.2 | 41.6 | 45.7 | 32.4 | 0.0 | 1.84 | 0.829 |
| KM ACI | 80.0 | 83.3 | 90.1 | 25.2 | 20.0 | 12.0 | 0.9 | 2.63 | 0.886 |
| KM ACI, gamma 0.01 | 81.2 | 84.5 | 91.1 | 33.2 | 31.1 | 17.7 | 0.0 | 2.33 | 0.827 |
| Online risk | 65.6 | 67.5 | 71.1 | 86.5 | 85.6 | 81.1 | 0.0 | 1.34 | 1.016 |
| Online risk, misses scaled | 76.2 | 77.9 | 80.8 | 74.6 | 74.0 | 73.0 | 0.0 | 2.39 | 0.958 |
| Bellman | 58.2 | 58.4 | 59.9 | 98.8 | 99.7 | 99.8 | 0.0 | -0.06 | 1.037 |
| EnbPI | 69.0 | 73.5 | 82.8 | 84.1 | 78.1 | 70.8 | 0.0 | 1.24 | 0.844 |
| SPCI | 66.9 | 71.8 | 80.9 | 93.2 | 87.3 | 81.0 | 0.1 | 1.14 | 0.906 |
| *right by chance* | 80.0 | 83.3 | 90.0 | 38.5 | 36.1 | 24.1 |  |  |  |

### Bounds on VN2, boosted trees

| Method | held at 80% | held at 83% | held at 90% | off at 80% | off at 83% | off at 90% | no bound | height | loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast alone | 60.2 | 60.2 | 60.2 | 94.8 | 96.3 | 99.7 | 0.0 | 0.00 | 0.900 |
| Split | 83.0 | 86.7 | 92.0 | 46.7 | 49.6 | 27.7 | 0.0 | 2.33 | 0.719 |
| Split, all weeks | 83.6 | 86.5 | 92.5 | 56.3 | 55.1 | 38.9 | 0.0 | 2.21 | 0.720 |
| NexCP | 83.7 | 86.7 | 92.9 | 51.8 | 54.1 | 36.7 | 0.0 | 2.26 | 0.717 |
| NexCP, rho 0.995 | 83.7 | 86.7 | 92.8 | 54.8 | 55.3 | 37.7 | 0.0 | 2.24 | 0.718 |
| ACI | 80.1 | 83.4 | 90.0 | 32.4 | 26.9 | 13.2 | 0.9 | 2.25 | 0.764 |
| ACI, gamma 0.01 | 80.7 | 84.1 | 90.9 | 41.4 | 37.1 | 22.2 | 0.0 | 2.16 | 0.723 |
| DtACI | 82.3 | 85.8 | 92.2 | 37.2 | 38.7 | 23.2 | 0.1 | 2.41 | 0.734 |
| PID | 82.8 | 86.3 | 92.3 | 39.6 | 47.7 | 38.1 | 0.0 | 2.42 | 0.739 |
| PID, ki 0 | 83.2 | 86.5 | 92.4 | 43.7 | 49.1 | 40.7 | 0.0 | 2.44 | 0.742 |
| Quantile tracker | 80.1 | 83.8 | 90.3 | 12.0 | 14.9 | 9.5 | 0.0 | 1.95 | 0.768 |
| Risk control | 85.5 | 88.3 | 93.5 | 63.9 | 66.9 | 47.2 | 0.0 | 2.36 | 0.727 |
| KM split | 83.4 | 86.8 | 92.3 | 47.6 | 51.3 | 29.7 | 0.0 | 2.35 | 0.719 |
| KM split, pooled | 83.1 | 86.1 | 92.0 | 57.8 | 60.4 | 48.6 | 0.0 | 1.66 | 0.744 |
| KM ACI | 80.3 | 83.6 | 90.2 | 29.7 | 25.5 | 12.0 | 0.7 | 2.24 | 0.757 |
| KM ACI, gamma 0.01 | 81.4 | 84.6 | 91.2 | 40.9 | 37.1 | 22.2 | 0.0 | 2.22 | 0.725 |
| Online risk | 67.1 | 69.0 | 72.9 | 84.5 | 84.1 | 80.1 | 0.0 | 1.51 | 0.892 |
| Online risk, misses | 76.8 | 78.3 | 80.9 | 69.6 | 66.4 | 72.1 | 0.0 | 1.84 | 0.843 |
| Online risk, misses scaled | 78.8 | 80.5 | 83.3 | 66.6 | 64.3 | 68.3 | 0.0 | 2.44 | 0.844 |
| Bellman | 58.2 | 58.7 | 61.9 | 96.8 | 98.3 | 99.8 | 0.0 | 0.00 | 0.940 |
| EnbPI | 70.9 | 75.7 | 84.7 | 76.1 | 65.8 | 52.4 | 0.0 | 1.12 | 0.740 |
| EnbPI, all weeks | 72.4 | 77.2 | 86.4 | 68.1 | 57.6 | 44.7 | 0.0 | 1.15 | 0.745 |
| SPCI | 68.4 | 73.2 | 82.6 | 86.0 | 77.5 | 69.3 | 0.1 | 1.02 | 0.781 |
| *right by chance* | 80.0 | 83.3 | 90.0 | 38.5 | 36.1 | 24.1 |  |  |  |

### Bounds on M5, average of 13 weeks

| Method | held at 80% | held at 83% | held at 90% | off at 80% | off at 83% | off at 90% | no bound | height | loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast alone | 55.9 | 55.9 | 55.9 | 97.4 | 97.8 | 99.0 | 0.0 | 0.00 | 2.178 |
| Split | 80.6 | 84.3 | 89.8 | 42.3 | 42.8 | 31.0 | 0.0 | 5.59 | 1.582 |
| Split, 26 weeks | 80.1 | 83.8 | 91.1 | 35.4 | 34.9 | 23.9 | 0.0 | 5.79 | 1.656 |
| Split, all weeks | 79.5 | 83.0 | 89.9 | 50.6 | 49.3 | 39.5 | 0.0 | 5.12 | 1.551 |
| NexCP | 80.2 | 83.7 | 90.5 | 44.9 | 44.6 | 33.6 | 0.0 | 5.27 | 1.548 |
| NexCP, rho 0.97 | 81.6 | 84.9 | 91.6 | 36.9 | 39.5 | 26.3 | 0.0 | 5.69 | 1.560 |
| ACI | 79.5 | 82.9 | 89.6 | 32.0 | 27.5 | 18.8 | 2.4 | 5.57 | 1.722 |
| ACI, capped | 79.7 | 83.2 | 90.3 | 32.1 | 28.3 | 22.7 | 0.0 | 6.20 | 1.729 |
| ACI, gamma 0.01 | 79.4 | 82.7 | 89.4 | 43.5 | 40.0 | 31.3 | 0.0 | 5.38 | 1.611 |
| DtACI | 80.7 | 83.9 | 90.5 | 32.5 | 32.6 | 22.3 | 0.8 | 5.46 | 1.639 |
| DtACI, capped | 80.7 | 83.9 | 90.4 | 32.6 | 32.7 | 22.6 | 0.0 | 5.62 | 1.615 |
| PID | 79.3 | 82.7 | 89.7 | 38.6 | 38.1 | 37.8 | 0.0 | 5.32 | 1.581 |
| Quantile tracker | 79.1 | 82.3 | 88.7 | 25.5 | 23.6 | 23.3 | 0.0 | 4.55 | 1.600 |
| Quantile tracker, lr 5 | 79.9 | 83.2 | 89.9 | 8.6 | 7.9 | 7.0 | 0.0 | 7.15 | 1.920 |
| Risk control | 80.5 | 83.8 | 90.5 | 50.9 | 50.5 | 39.6 | 0.0 | 5.34 | 1.555 |
| KM split | 80.6 | 84.3 | 89.8 | 42.3 | 42.8 | 31.0 | 0.0 | 5.59 | 1.582 |
| KM ACI | 79.6 | 82.9 | 89.6 | 31.9 | 27.5 | 18.7 | 2.5 | 5.57 | 1.724 |
| KM ACI, gamma 0.01 | 79.6 | 82.9 | 89.5 | 43.1 | 40.0 | 31.0 | 0.0 | 5.41 | 1.611 |
| Online risk | 57.2 | 59.2 | 62.8 | 90.4 | 90.1 | 90.0 | 0.0 | 1.30 | 2.681 |
| Online risk, misses scaled | 72.6 | 74.5 | 78.1 | 76.1 | 74.8 | 80.7 | 0.0 | 4.24 | 2.041 |
| Bellman | 61.5 | 67.1 | 78.5 | 92.0 | 81.1 | 58.9 | 0.0 | 4.15 | 2.152 |
| EnbPI | 69.9 | 73.9 | 82.4 | 79.3 | 74.2 | 70.1 | 0.0 | 3.65 | 1.672 |
| EnbPI, all weeks | 71.4 | 75.5 | 84.3 | 75.5 | 68.8 | 60.5 | 0.0 | 3.91 | 1.620 |
| SPCI | 68.3 | 72.2 | 80.5 | 85.9 | 80.7 | 80.6 | 0.4 | 3.32 | 1.719 |
| *right by chance* | 80.0 | 83.3 | 90.0 | 38.5 | 36.1 | 24.1 |  |  |  |

### Bounds on M5, boosted trees

| Method | held at 80% | held at 83% | held at 90% | off at 80% | off at 83% | off at 90% | no bound | height | loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast alone | 57.3 | 57.3 | 57.3 | 94.3 | 95.3 | 98.1 | 0.0 | 0.00 | 1.988 |
| Split | 79.0 | 83.1 | 89.1 | 46.3 | 44.1 | 32.2 | 0.0 | 4.77 | 1.435 |
| Split, 26 weeks | 79.5 | 83.3 | 91.0 | 35.4 | 35.2 | 23.3 | 0.0 | 5.08 | 1.477 |
| Split, all weeks | 77.7 | 81.5 | 89.0 | 58.0 | 54.9 | 42.9 | 0.0 | 4.44 | 1.436 |
| NexCP | 78.6 | 82.4 | 89.8 | 51.9 | 48.6 | 36.1 | 0.0 | 4.56 | 1.420 |
| NexCP, rho 0.97 | 80.3 | 84.0 | 91.2 | 40.2 | 39.9 | 25.8 | 0.0 | 4.94 | 1.420 |
| ACI | 79.8 | 83.1 | 89.8 | 30.3 | 26.5 | 16.6 | 2.7 | 5.05 | 1.543 |
| ACI, capped | 80.0 | 83.4 | 90.4 | 31.0 | 28.4 | 21.9 | 0.0 | 5.56 | 1.557 |
| ACI, gamma 0.01 | 78.8 | 82.3 | 89.1 | 46.7 | 42.7 | 32.0 | 0.0 | 4.67 | 1.453 |
| DtACI | 80.6 | 84.0 | 90.7 | 34.9 | 34.5 | 21.6 | 1.0 | 5.01 | 1.480 |
| DtACI, capped | 80.6 | 83.9 | 90.5 | 34.9 | 34.6 | 21.8 | 0.0 | 5.12 | 1.472 |
| PID | 78.9 | 82.5 | 89.7 | 42.3 | 40.8 | 40.0 | 0.0 | 4.69 | 1.443 |
| Quantile tracker | 79.0 | 82.3 | 88.7 | 24.1 | 21.7 | 22.4 | 0.0 | 4.03 | 1.456 |
| Risk control | 79.6 | 83.0 | 90.0 | 56.5 | 55.0 | 42.5 | 0.0 | 4.66 | 1.436 |
| KM split | 79.0 | 83.1 | 89.1 | 46.3 | 44.1 | 32.2 | 0.0 | 4.77 | 1.435 |
| KM ACI | 79.8 | 83.1 | 89.8 | 30.0 | 26.3 | 16.8 | 2.7 | 5.04 | 1.542 |
| KM ACI, gamma 0.01 | 79.0 | 82.4 | 89.2 | 46.3 | 42.6 | 31.7 | 0.0 | 4.71 | 1.453 |
| Online risk | 53.6 | 55.5 | 59.1 | 91.2 | 90.8 | 90.5 | 0.0 | 1.19 | 2.477 |
| Online risk, misses scaled | 71.2 | 73.3 | 77.2 | 76.4 | 74.8 | 79.3 | 0.0 | 3.56 | 1.818 |
| Bellman | 62.5 | 66.7 | 76.2 | 87.0 | 78.9 | 65.6 | 0.0 | 3.65 | 1.972 |
| EnbPI | 68.2 | 72.4 | 81.6 | 80.8 | 75.6 | 70.6 | 0.0 | 3.02 | 1.532 |
| EnbPI, all weeks | 68.7 | 73.3 | 83.0 | 78.7 | 73.2 | 63.9 | 0.0 | 3.20 | 1.509 |
| SPCI | 66.9 | 70.9 | 79.5 | 86.9 | 82.7 | 82.2 | 0.4 | 2.84 | 1.602 |
| *right by chance* | 80.0 | 83.3 | 90.0 | 38.5 | 36.1 | 24.1 |  |  |  |

- `Split`, `NexCP` and `Risk control` have the lowest loss of the bounds with one end, or are close to it, and hold their
  level within 6 points
- `ACI` and the quantile tracker have fewer series that are off, because each miss pushes the next bound up. That movement
  costs stock, and their loss is higher
- the step of the quantile tracker is in units of sales, so one step can't fit a product and a whole country: on M5 it holds
  37 to 44% for the total
- `Bellman` pays nothing for a bound at or below the forecast, so on VN2 it stays there and holds 58 to 59%
- `Online risk` with its default loss doesn't aim at a share of the weeks. With misses as the loss, it moves by
  less than 0.05 units a week, which is too slow for a product that sells a lot

## Where a bound fails

### Coverage at 83.3% on VN2 by group, average of 13 weeks

| Method | series | Store | ProductGroup | Division | Department | DepartmentGroup | total | rare | after a rise | after a fall | no bound after a rise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast alone | 60.0 | 58.2 | 61.2 | 62.4 | 66.5 | 64.2 | 67.3 | 59.2 | 69.1 | 69.5 | 0.0 |
| Split | 86.4 | 86.1 | 86.1 | 86.2 | 85.5 | 86.2 | 86.5 | 85.7 | 87.6 | 90.6 | 0.0 |
| Split, all weeks | 85.7 | 84.5 | 85.4 | 85.3 | 85.0 | 85.4 | 86.5 | 84.0 | 87.6 | 90.4 | 0.0 |
| NexCP | 86.0 | 84.7 | 85.5 | 85.4 | 85.5 | 85.8 | 86.5 | 84.5 | 88.1 | 91.2 | 0.0 |
| NexCP, rho 0.995 | 85.8 | 84.8 | 85.6 | 85.3 | 85.3 | 85.4 | 86.5 | 84.2 | 88.1 | 90.9 | 0.0 |
| ACI | 83.2 | 83.9 | 83.8 | 84.2 | 84.6 | 83.5 | 84.6 | 83.5 | 92.6 | 88.0 | 12.6 |
| ACI, gamma 0.01 | 83.9 | 84.8 | 84.1 | 84.2 | 84.8 | 83.1 | 84.6 | 83.7 | 87.7 | 88.0 | 0.0 |
| DtACI | 85.4 | 85.9 | 84.8 | 84.5 | 83.5 | 84.2 | 82.7 | 85.3 | 91.3 | 88.2 | 1.5 |
| PID | 85.0 | 83.4 | 85.3 | 85.1 | 83.8 | 84.6 | 86.5 | 83.9 | 89.6 | 87.7 | 0.0 |
| PID, ki 0.1 | 85.2 | 83.4 | 85.5 | 84.9 | 83.8 | 84.6 | 86.5 | 83.8 | 89.7 | 86.4 | 0.0 |
| Quantile tracker | 83.3 | 80.7 | 82.9 | 82.6 | 80.3 | 73.8 | 69.2 | 83.1 | 90.3 | 84.5 | 0.0 |
| Risk control | 86.5 | 85.0 | 85.7 | 85.5 | 85.0 | 85.8 | 86.5 | 84.9 | 87.6 | 91.4 | 0.0 |
| KM split | 86.5 | 88.3 | 88.4 | 90.3 | 91.9 | 99.2 | 100.0 | 86.0 | 87.6 | 90.9 | 0.0 |
| KM split, pooled | 85.3 | 87.8 | 87.3 | 90.1 | 94.0 | 100.0 | 100.0 | 86.8 | 85.0 | 82.1 | 0.0 |
| KM ACI | 83.3 | 85.2 | 85.1 | 86.4 | 90.0 | 93.1 | 88.5 | 83.5 | 92.4 | 89.0 | 13.1 |
| KM ACI, gamma 0.01 | 84.5 | 87.0 | 86.5 | 89.1 | 90.6 | 97.3 | 100.0 | 84.4 | 88.1 | 88.5 | 0.0 |
| Online risk | 67.5 | 66.7 | 74.1 | 74.0 | 80.8 | 85.4 | 88.5 | 65.3 | 75.1 | 75.7 | 0.0 |
| Online risk, misses scaled | 77.9 | 75.9 | 81.6 | 81.8 | 85.5 | 89.6 | 90.4 | 76.9 | 81.7 | 83.2 | 0.0 |
| Bellman | 58.4 | 56.9 | 59.8 | 60.3 | 63.5 | 62.3 | 63.5 | 57.3 | 67.7 | 68.2 | 0.0 |
| EnbPI | 73.5 | 74.9 | 76.9 | 79.2 | 80.8 | 80.8 | 80.8 | 71.8 | 80.7 | 82.4 | 0.0 |
| SPCI | 71.8 | 72.5 | 74.3 | 75.6 | 75.4 | 75.8 | 75.0 | 70.5 | 80.5 | 73.3 | 0.0 |

### Coverage at 83.3% on VN2 by group, boosted trees

| Method | series | Store | ProductGroup | Division | Department | DepartmentGroup | total | rare | after a rise | after a fall | no bound after a rise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast alone | 60.2 | 57.6 | 65.2 | 68.4 | 73.5 | 69.6 | 69.2 | 57.4 | 62.4 | 57.5 | 0.0 |
| Split | 86.7 | 87.5 | 88.0 | 89.3 | 90.0 | 88.8 | 88.5 | 85.7 | 87.4 | 85.6 | 0.0 |
| Split, all weeks | 86.5 | 86.3 | 87.4 | 88.3 | 88.9 | 88.1 | 86.5 | 84.2 | 86.9 | 84.2 | 0.0 |
| NexCP | 86.7 | 86.9 | 87.6 | 88.7 | 89.1 | 88.8 | 88.5 | 85.1 | 87.6 | 85.3 | 0.0 |
| NexCP, rho 0.995 | 86.7 | 86.7 | 87.6 | 88.3 | 88.9 | 88.8 | 88.5 | 84.7 | 87.1 | 84.8 | 0.0 |
| ACI | 83.4 | 85.2 | 84.4 | 85.1 | 86.1 | 85.4 | 88.5 | 83.8 | 91.1 | 85.8 | 8.9 |
| ACI, gamma 0.01 | 84.1 | 85.7 | 85.6 | 86.5 | 88.2 | 86.2 | 86.5 | 83.7 | 86.2 | 84.2 | 0.0 |
| DtACI | 85.8 | 87.5 | 86.3 | 86.9 | 87.6 | 85.8 | 88.5 | 85.6 | 89.6 | 85.3 | 1.0 |
| PID | 86.3 | 85.6 | 87.2 | 87.9 | 87.2 | 90.0 | 88.5 | 84.5 | 88.9 | 84.5 | 0.0 |
| PID, ki 0 | 86.5 | 85.4 | 87.5 | 87.9 | 87.2 | 89.6 | 90.4 | 84.7 | 88.6 | 84.0 | 0.0 |
| Quantile tracker | 83.8 | 82.6 | 84.6 | 85.2 | 82.3 | 76.2 | 71.2 | 83.6 | 88.7 | 80.5 | 0.0 |
| Risk control | 88.3 | 87.2 | 88.0 | 88.9 | 89.1 | 88.8 | 88.5 | 85.8 | 88.1 | 84.5 | 0.0 |
| KM split | 86.8 | 89.4 | 89.8 | 91.9 | 93.4 | 100.0 | 100.0 | 85.9 | 87.4 | 85.6 | 0.0 |
| KM split, pooled | 86.1 | 89.6 | 89.2 | 92.6 | 95.9 | 100.0 | 100.0 | 86.6 | 82.5 | 71.9 | 0.0 |
| KM ACI | 83.6 | 86.4 | 86.3 | 88.1 | 90.8 | 92.3 | 92.3 | 83.8 | 90.8 | 86.9 | 8.6 |
| KM ACI, gamma 0.01 | 84.6 | 88.1 | 88.1 | 90.5 | 92.5 | 98.8 | 100.0 | 84.1 | 86.6 | 85.0 | 0.0 |
| Online risk | 69.0 | 71.6 | 77.1 | 77.1 | 87.0 | 90.0 | 96.2 | 61.8 | 73.6 | 75.4 | 0.0 |
| Online risk, misses | 78.3 | 72.9 | 79.3 | 78.2 | 87.0 | 90.0 | 96.2 | 76.1 | 76.3 | 78.1 | 0.0 |
| Online risk, misses scaled | 80.5 | 80.8 | 85.3 | 86.4 | 91.0 | 95.0 | 100.0 | 77.0 | 80.7 | 79.7 | 0.0 |
| Bellman | 58.7 | 57.8 | 63.8 | 66.6 | 71.8 | 68.5 | 67.3 | 54.9 | 60.3 | 57.5 | 0.0 |
| EnbPI | 75.7 | 77.8 | 79.0 | 81.6 | 84.2 | 83.1 | 78.8 | 75.1 | 77.0 | 74.6 | 0.0 |
| EnbPI, all weeks | 77.2 | 79.1 | 80.2 | 82.7 | 84.6 | 85.0 | 78.8 | 74.8 | 78.5 | 73.0 | 0.0 |
| SPCI | 73.2 | 77.7 | 76.7 | 78.4 | 81.0 | 80.8 | 82.7 | 71.8 | 73.9 | 73.0 | 0.0 |

### Coverage at 83.3% on M5 by group, average of 13 weeks

| Method | series | state | store | cat | dept | state x cat | state x dept | store x cat | store x dept | item | item x state | total | rare | after a rise | after a fall | no bound after a rise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast alone | 55.9 | 37.8 | 40.2 | 39.7 | 42.3 | 40.0 | 43.5 | 42.6 | 44.5 | 49.3 | 52.0 | 36.5 | 60.5 | 28.7 | 70.8 | 0.0 |
| Split | 84.3 | 76.9 | 77.9 | 83.3 | 82.4 | 83.3 | 82.3 | 83.4 | 82.7 | 84.1 | 84.2 | 71.2 | 82.9 | 67.7 | 88.6 | 0.0 |
| Split, 26 weeks | 83.8 | 80.1 | 78.3 | 85.9 | 83.0 | 83.3 | 82.1 | 83.3 | 81.6 | 82.5 | 83.2 | 75.0 | 83.9 | 73.9 | 87.2 | 0.0 |
| Split, all weeks | 83.0 | 70.5 | 72.3 | 80.1 | 77.2 | 78.6 | 78.6 | 77.8 | 77.9 | 83.1 | 83.0 | 67.3 | 79.1 | 63.7 | 87.6 | 0.0 |
| NexCP | 83.7 | 72.4 | 74.8 | 82.1 | 78.6 | 81.4 | 80.4 | 80.4 | 79.9 | 83.7 | 83.6 | 67.3 | 80.8 | 66.5 | 87.8 | 0.0 |
| NexCP, rho 0.97 | 84.9 | 75.0 | 78.8 | 84.0 | 82.4 | 83.8 | 82.8 | 83.6 | 82.8 | 84.8 | 84.8 | 75.0 | 83.8 | 74.0 | 88.1 | 0.0 |
| ACI | 82.9 | 82.1 | 82.3 | 84.6 | 82.4 | 85.0 | 83.5 | 85.0 | 83.8 | 83.1 | 83.0 | 82.7 | 82.1 | 78.9 | 85.6 | 19.3 |
| ACI, capped | 83.2 | 81.4 | 81.7 | 84.6 | 83.5 | 85.3 | 84.2 | 84.9 | 84.1 | 83.3 | 83.3 | 82.7 | 82.6 | 79.1 | 85.9 | 0.0 |
| ACI, gamma 0.01 | 82.7 | 73.1 | 77.1 | 83.3 | 82.1 | 82.9 | 82.3 | 82.6 | 83.0 | 82.8 | 82.8 | 73.1 | 81.5 | 67.9 | 87.5 | 0.0 |
| DtACI | 83.9 | 81.4 | 81.3 | 83.3 | 80.5 | 83.3 | 81.4 | 83.4 | 82.4 | 83.1 | 83.5 | 78.8 | 83.5 | 81.2 | 83.8 | 10.1 |
| DtACI, capped | 83.9 | 81.4 | 80.6 | 83.3 | 80.5 | 83.3 | 81.2 | 83.3 | 82.3 | 83.0 | 83.5 | 78.8 | 83.4 | 80.7 | 83.8 | 0.0 |
| PID | 82.7 | 75.6 | 76.5 | 82.1 | 79.1 | 82.3 | 80.8 | 81.4 | 80.8 | 83.2 | 82.9 | 75.0 | 80.3 | 68.5 | 86.7 | 0.0 |
| Quantile tracker | 82.3 | 37.8 | 41.0 | 40.4 | 43.7 | 40.6 | 46.3 | 46.6 | 51.3 | 77.0 | 80.7 | 36.5 | 81.8 | 69.6 | 85.8 | 0.0 |
| Quantile tracker, lr 5 | 83.2 | 38.5 | 42.7 | 40.4 | 46.2 | 47.6 | 54.0 | 57.2 | 63.8 | 82.2 | 82.9 | 36.5 | 83.1 | 89.0 | 77.8 | 0.0 |
| Risk control | 83.8 | 71.8 | 73.5 | 80.8 | 77.7 | 79.9 | 79.7 | 79.2 | 78.7 | 83.8 | 83.7 | 71.2 | 80.2 | 64.7 | 88.0 | 0.0 |
| KM split | 84.3 | 76.9 | 77.9 | 83.3 | 82.4 | 83.3 | 82.3 | 83.4 | 82.7 | 84.1 | 84.2 | 71.2 | 82.9 | 67.7 | 88.6 | 0.0 |
| KM ACI | 82.9 | 82.1 | 81.9 | 85.9 | 83.2 | 85.3 | 83.4 | 84.9 | 83.8 | 83.1 | 83.1 | 82.7 | 82.0 | 78.9 | 85.6 | 19.4 |
| KM ACI, gamma 0.01 | 82.9 | 73.7 | 77.7 | 83.3 | 81.9 | 83.5 | 83.0 | 82.7 | 83.2 | 82.9 | 82.9 | 71.2 | 81.7 | 68.1 | 87.6 | 0.0 |
| Online risk | 59.2 | 36.5 | 41.0 | 47.4 | 47.3 | 43.8 | 42.1 | 45.8 | 43.4 | 55.6 | 57.5 | 36.5 | 54.5 | 38.7 | 69.3 | 0.0 |
| Online risk, misses scaled | 74.5 | 38.5 | 44.4 | 51.3 | 50.0 | 48.9 | 49.6 | 53.0 | 53.4 | 71.5 | 73.2 | 38.5 | 72.8 | 48.6 | 79.9 | 0.0 |
| Bellman | 67.1 | 81.4 | 74.8 | 75.6 | 72.5 | 74.6 | 74.3 | 74.0 | 73.9 | 70.7 | 69.2 | 69.2 | 61.2 | 52.5 | 74.0 | 0.0 |
| EnbPI | 73.9 | 71.8 | 72.1 | 82.1 | 74.7 | 80.6 | 75.4 | 77.4 | 76.2 | 77.1 | 75.9 | 75.0 | 69.0 | 50.9 | 83.4 | 0.0 |
| EnbPI, all weeks | 75.5 | 74.4 | 70.6 | 76.3 | 72.0 | 74.8 | 72.1 | 75.1 | 73.3 | 78.8 | 77.5 | 73.1 | 68.4 | 53.1 | 84.3 | 0.0 |
| SPCI | 72.2 | 69.9 | 69.4 | 70.5 | 71.2 | 72.4 | 70.7 | 73.6 | 72.8 | 73.8 | 73.4 | 67.3 | 69.8 | 62.4 | 71.0 | 0.5 |

### Coverage at 83.3% on M5 by group, boosted trees

| Method | series | state | store | cat | dept | state x cat | state x dept | store x cat | store x dept | item | item x state | total | rare | after a rise | after a fall | no bound after a rise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast alone | 57.3 | 46.8 | 48.1 | 48.1 | 49.5 | 47.6 | 50.6 | 48.0 | 50.2 | 53.3 | 55.1 | 44.2 | 61.3 | 50.4 | 65.6 | 0.0 |
| Split | 83.1 | 73.1 | 74.4 | 74.4 | 78.0 | 75.0 | 78.7 | 77.1 | 79.3 | 82.7 | 83.0 | 69.2 | 78.6 | 76.9 | 84.9 | 0.0 |
| Split, 26 weeks | 83.3 | 77.6 | 78.7 | 84.6 | 82.1 | 81.6 | 81.4 | 80.5 | 81.4 | 82.9 | 83.2 | 75.0 | 80.8 | 79.3 | 85.2 | 0.0 |
| Split, all weeks | 81.5 | 65.4 | 69.6 | 66.7 | 70.1 | 69.7 | 72.3 | 70.3 | 72.8 | 80.7 | 81.3 | 65.4 | 74.8 | 76.2 | 83.6 | 0.0 |
| NexCP | 82.4 | 67.9 | 71.5 | 71.2 | 73.9 | 72.4 | 74.1 | 73.0 | 75.7 | 81.7 | 82.2 | 65.4 | 76.8 | 77.2 | 84.1 | 0.0 |
| NexCP, rho 0.97 | 84.0 | 73.1 | 76.2 | 78.2 | 80.2 | 76.5 | 79.7 | 77.7 | 79.9 | 83.6 | 83.9 | 69.2 | 80.3 | 81.1 | 84.9 | 0.0 |
| ACI | 83.1 | 82.1 | 80.8 | 83.3 | 83.0 | 83.3 | 82.7 | 83.6 | 82.6 | 83.0 | 83.1 | 78.8 | 83.3 | 85.3 | 83.0 | 15.9 |
| ACI, capped | 83.4 | 82.1 | 80.8 | 83.3 | 83.0 | 83.3 | 82.8 | 83.3 | 82.6 | 83.2 | 83.3 | 78.8 | 83.8 | 85.1 | 83.4 | 0.0 |
| ACI, gamma 0.01 | 82.3 | 72.4 | 73.7 | 75.6 | 77.5 | 77.1 | 79.5 | 78.1 | 79.8 | 81.7 | 82.1 | 63.5 | 80.5 | 77.4 | 83.9 | 0.2 |
| DtACI | 84.0 | 75.6 | 79.0 | 83.3 | 83.5 | 82.5 | 81.8 | 81.7 | 82.4 | 83.3 | 83.6 | 76.9 | 83.6 | 85.8 | 82.8 | 7.8 |
| DtACI, capped | 83.9 | 75.6 | 79.0 | 83.3 | 83.2 | 82.5 | 81.7 | 81.7 | 82.4 | 83.2 | 83.6 | 76.9 | 83.2 | 85.4 | 82.8 | 0.0 |
| PID | 82.5 | 71.2 | 73.5 | 76.3 | 77.2 | 76.7 | 78.4 | 77.4 | 78.7 | 82.4 | 82.4 | 67.3 | 79.1 | 78.1 | 83.4 | 0.0 |
| Quantile tracker | 82.3 | 47.4 | 49.0 | 48.1 | 50.0 | 48.5 | 51.8 | 50.4 | 53.9 | 76.6 | 80.5 | 44.2 | 81.0 | 79.5 | 82.7 | 0.0 |
| Risk control | 83.0 | 66.7 | 70.6 | 66.7 | 71.4 | 70.3 | 73.3 | 70.8 | 73.8 | 81.5 | 82.2 | 67.3 | 78.2 | 77.1 | 84.2 | 0.0 |
| KM split | 83.1 | 73.1 | 74.4 | 74.4 | 78.0 | 75.0 | 78.7 | 77.1 | 79.3 | 82.7 | 83.0 | 69.2 | 78.6 | 76.9 | 84.9 | 0.0 |
| KM ACI | 83.1 | 81.4 | 81.0 | 81.4 | 81.6 | 82.7 | 82.6 | 83.7 | 82.5 | 83.0 | 83.1 | 76.9 | 83.3 | 85.4 | 83.0 | 16.0 |
| KM ACI, gamma 0.01 | 82.4 | 73.1 | 73.7 | 76.3 | 78.0 | 77.4 | 79.7 | 78.1 | 80.1 | 81.8 | 82.2 | 65.4 | 80.6 | 77.5 | 84.0 | 0.3 |
| Online risk | 55.5 | 55.8 | 54.2 | 42.9 | 46.2 | 44.7 | 45.7 | 46.2 | 47.0 | 54.4 | 55.1 | 53.8 | 47.1 | 53.5 | 64.2 | 0.0 |
| Online risk, misses scaled | 73.3 | 57.7 | 56.3 | 44.2 | 50.5 | 48.9 | 53.0 | 53.4 | 55.3 | 70.8 | 72.1 | 55.8 | 69.3 | 66.2 | 75.5 | 0.0 |
| Bellman | 66.7 | 59.0 | 60.2 | 49.4 | 55.2 | 52.4 | 57.3 | 58.7 | 59.6 | 67.3 | 66.9 | 42.3 | 59.9 | 59.6 | 69.9 | 0.0 |
| EnbPI | 72.4 | 59.6 | 65.6 | 65.4 | 68.7 | 68.4 | 70.0 | 69.4 | 71.1 | 75.6 | 74.5 | 51.9 | 64.3 | 64.0 | 78.5 | 0.0 |
| EnbPI, all weeks | 73.3 | 64.7 | 63.3 | 59.0 | 60.7 | 63.9 | 63.4 | 64.0 | 66.5 | 76.2 | 75.3 | 59.6 | 63.7 | 67.4 | 79.3 | 0.0 |
| SPCI | 70.9 | 63.5 | 66.3 | 69.2 | 69.8 | 67.3 | 71.0 | 69.8 | 70.3 | 73.3 | 72.5 | 65.4 | 65.8 | 65.9 | 74.9 | 0.5 |

After a rise on M5, `Split` holds 77% with the trees and 68% with the average, and `DtACI, capped` 85% and 81%. `ACI, capped`
holds about the same, but its orders cost more. `NexCP, rho 0.97` holds 81% with the trees and 74% with the average, and its
orders cost the same as those of `Split`. On VN2 `Split` holds 87 to 88% after a rise, so there it is enough.

`ACI` holds about as much as `ACI, capped`, but after a rise it gives no bound in 16 to 19% of the weeks on M5 and 9 to 13% on
VN2. In the weeks where it does give one, it holds 82.5% on M5 with the trees and 73.9% with the average.

On M5 with the trees, `Split` holds 74% for a store, 78% for a department and 69% for the total, and `DtACI, capped` 79%, 83%
and 77%. With the average, `DtACI, capped` is better for a store and the total, but not for a department. On VN2 `Split` holds
85 to 90% for the groups, which is above the level.

A group counts as out of stock when one of its series is, so the Kaplan-Meier methods (`KM`) hold up to 100% for the groups
of VN2. M5 doesn't say when a product was out of stock, so there `KM split` is `Split`.

## Intervals

### Intervals of the methods with two ends

| Sales and forecast | Method | held at 60% | width | held at 67% | width | held at 80% | width |
|---|---:|---:|---:|---:|---:|---:|---:|
| VN2, average of 13 weeks | Split interval | 66.5 | 4.24 | 73.8 | 5.04 | 84.0 | 6.86 |
| VN2, average of 13 weeks | EnbPI | 56.5 | 3.31 | 63.3 | 3.90 | 76.3 | 5.35 |
| VN2, average of 13 weeks | SPCI | 50.1 | 2.96 | 57.6 | 3.52 | 71.1 | 4.98 |
| VN2, boosted trees | Split interval | 63.9 | 3.86 | 71.3 | 4.54 | 82.0 | 6.04 |
| VN2, boosted trees | EnbPI | 56.6 | 2.95 | 63.4 | 3.46 | 76.1 | 4.77 |
| VN2, boosted trees | EnbPI, all weeks | 58.1 | 3.01 | 65.2 | 3.55 | 78.3 | 5.00 |
| VN2, boosted trees | SPCI | 51.0 | 2.67 | 57.9 | 3.18 | 71.7 | 4.50 |
| M5, average of 13 weeks | Split interval | 62.4 | 9.28 | 69.4 | 11.05 | 79.9 | 14.43 |
| M5, average of 13 weeks | EnbPI | 52.2 | 7.32 | 59.0 | 8.68 | 72.2 | 11.88 |
| M5, average of 13 weeks | EnbPI, all weeks | 56.0 | 7.90 | 62.8 | 9.35 | 76.4 | 13.08 |
| M5, average of 13 weeks | SPCI | 46.2 | 6.18 | 53.0 | 7.35 | 66.8 | 10.30 |
| M5, boosted trees | Split interval | 61.5 | 8.13 | 69.0 | 9.71 | 80.1 | 12.91 |
| M5, boosted trees | EnbPI | 51.5 | 6.49 | 58.5 | 7.68 | 72.3 | 10.62 |
| M5, boosted trees | EnbPI, all weeks | 54.9 | 7.01 | 61.9 | 8.28 | 76.0 | 11.65 |
| M5, boosted trees | SPCI | 45.9 | 5.82 | 52.8 | 6.93 | 67.1 | 9.72 |

`Split interval` is `Split` with a lower end. The intervals of `EnbPI` and `SPCI` are narrower, but they hold too little.

## Time

### Milliseconds of `replay`, median of 5 rounds in turns

| Method | VN2 | M5 |
|---|---:|---:|
| Split | 0.8 | 23.6 |
| NexCP | 1.1 | 61.6 |
| ACI | 0.8 | 27.5 |
| DtACI | 1.4 | 103.5 |
| PID | 0.8 | 35.6 |
| Quantile tracker | 0.5 | 8.6 |
| Risk control | 4.5 | 295.4 |
| KM split | 2.3 | 157.0 |
| KM ACI | 2.4 | 182.3 |
| Online risk | 2.6 | 161.2 |
| Bellman | 12.8 | 748.4 |
| EnbPI | 0.9 | 56.3 |
| SPCI | 2,546.9 | 230,039.2 |

18 cores, load average 28 to 99 during the rounds.

M5 is 42,840 nodes and 158 weeks. A round runs every method once, one after the other, on the average of 13 weeks. The Mac was
shared, so take these as a rough order.

## What was hard to write

1. **A method can't be chosen at run time**. `replay` is generic over the method, and each method has its own type of state. To loop over
   the 11 methods, [`methods.blood`](methods.blood) lists them in an `enum`, and [`bounds.blood`](bounds.blood) has a `match` with 11
   arms that all make the same call.
2. **Orders for some of the series need a copy of the forecasts, the bounds and the sales**. `PolicyStepper.new` gives the first nodes to the
   series of the stock, and the rollout refuses the order of a series without a forecast. None of `Forecasts`, `Bounds` and
   `Panel` can keep only some nodes, so I cut the blocks out of each and fill a new `Bounds` by hand, with all its fields.
3. **`rollout` has no cost per series**. `cost_from` leaves out the weeks before the first arrival, but it adds up all the series. The
   ranges draw the series again, so I add up the weeks of each one myself.
4. **No method gives the forecast as the bound**. `Forecast alone` is a `QuantileTracker` with a step of 1e-60, because it refuses 0.

None of these changes a number.

## Limits

- The sales of VN2 are 0 in a week without stock. The coverage of a series leaves those weeks out, but the cost counts them
  as no demand, like the competition does
- 640 series of M5 that started less than 13 weeks before the report, or in it, have no row in the tables. They do count in
  their groups
- The orders don't change the sales that the next forecast reads
- The scores on quantile forecasts aren't here

## Run it again

```sh
export CALIBRE_PYTHON=~/Dev/calibre-python-fixed
uv run --project $CALIBRE_PYTHON --frozen python experiments/conformal/run.py
```

It takes about 50 minutes the first time, almost all of it for `SPCI`, and 4 minutes after that. A step stops after 10
minutes, which can happen on a busy Mac. Run it again then, the forecasts, the finished `SPCI` bounds and the finished rounds
stay. To take the times again, delete `build/*/round-*`.

It needs `~/data/vn2`, `~/data/m5` and up to 1.5 GB in `build/`. It prints every table of this page, and it stops when a
bound of VN2 reads a later sale or when the Python calibre gives another number.

### The same numbers from the Python calibre

| Table | Number | Blood | Python |
|---|---:|---:|---:|
| Bounds on VN2, average of 13 weeks | PID, held at 90% | 91.3 | 91.3 |
| Groups of VN2, average of 13 weeks | PID, after a rise | 89.6 | 89.6 |
| Cost on VN2, average of 13 weeks | PID | 46.0 | 46.0 |
| Competition on VN2, average of 13 weeks | PID | 4.063 | 4.063 |
| Earlier weeks of VN2, average of 13 weeks | PID, held after a rise | 86.7 | 86.7 |
| Milliseconds on VN2 | PID | 0.8 | 17.6 |
| Bounds on VN2, boosted trees | PID, held at 90% | 92.3 | 92.3 |
| Groups of VN2, boosted trees | PID, after a rise | 88.9 | 88.9 |
| Cost on VN2, boosted trees | PID | 39.8 | 39.8 |
| Competition on VN2, boosted trees | PID | 4.008 | 4.008 |
| Bounds on M5, average of 13 weeks | ACI, held at 90% | 89.6 | 89.6 |
| Groups of M5, average of 13 weeks | ACI, after a rise | 78.9 | 78.9 |
| Cost on M5, average of 13 weeks | ACI | 4,935.6 | 4,935.6 |
| Earlier weeks of M5, average of 13 weeks | ACI, held after a rise | 60.3 | 60.3 |
| Milliseconds on M5 | ACI | 27.5 | 2,720.4 |
| Bounds on M5, boosted trees | ACI, held at 90% | 89.8 | 89.8 |
| Groups of M5, boosted trees | ACI, after a rise | 85.3 | 85.3 |
| Cost on M5, boosted trees | ACI | 4,526.9 | 4,526.9 |
| Other levels on VN2, average of 13 weeks | Split at 70% | 43.0 | 43.0 |
| Intervals on VN2, average of 13 weeks | EnbPI, width at 67% | 3.90 | 3.90 |
