# `Booster` against silvi

[silvi](https://github.com/liamnz/silvi) is another library of boosted trees in pure Blood. This compares it with
`calibre.Booster`, on the same rows with the same settings, and with LightGBM 4.7 as the reference.

- With the same settings, the three make almost the same error. Against LightGBM, silvi is 0.14% worse on the housing data
  over 100 draws. On M5, from 100,000 rows to all 23.7 million, there is no difference beyond the noise.
- `Booster` fits faster than silvi: 1.3 to 3.1 times with one thread, and 1.4 to 7.7 times with all.
- With one thread, silvi predicts the housing data in 16% less time than `Booster`. On M5 the spreads overlap. It has no threads
  there, so `Booster` wins with all of them.
- silvi has one idea that would lower the error of `Booster` a little: splits on names. See [below](#what-each-can-learn).

silvi is at commit `80ae138` and pre-alpha, and the times of `Booster` are those of calibre at `6c41a71`, so this is a snapshot.
Run it from the commit `1352260`: `calibre-columns` replaces two loops in the trees of that day.

## Run it

```sh
./run.py              # build, make the data, run every case, print the tables below
./run.py --busy 40    # repeat the rounds with a run that lost more than 40% of the machine to other programs
./run.py --table      # print the tables again
```

It needs Blood 0.0.22, `uv`, the M5 files in `~/data/m5`, and a checkout of silvi (`--silvi`). It copies silvi and `core/`
to `/tmp/calibre-silvi`, and builds them there with [`main.blood`](main.blood). The root workspace does not know this folder.

A run goes on from the rounds of the same code. Each round holds a digest of the Blood sources, the patches, the settings of its case,
the code that makes the data and the fits, and the housing file when it has one. After a change in one of them, the old rounds don't
count and the case runs again.

## Cases

| | rows of the fit | test rows | trees | leaves | step size | smallest leaf |
|---|---:|---:|---:|---:|---:|---:|
| `housing`, 9 features | 16,512 | 4,128 | 300 | 31 | 0.1 | 20 |
| `m5-100k`, 20 features | 100,000 | 200,000 | 100 | 63 | 0.1 | 100 |
| `m5-1m`, 20 features | 1,000,000 | 200,000 | 100 | 63 | 0.1 | 100 |
| `m5-10m`, 20 features | 10,000,000 | 200,000 | 50 | 63 | 0.1 | 100 |
| `m5-all`, 20 features | 23,729,619 | 200,000 | 10 | 63 | 0.1 | 100 |

The loss is squared, each fit uses every row and column, and there is no L2 penalty.

- The rows of M5 are those that `GlobalForecaster` gives to a regressor: lags, rolling means, dates, price, events and the
  attributes as codes. The fit draws from the 800 days up to day 1941, 23.7 million rows. The test draws from the
  one-day-ahead rows of the 28 days after it. The rows stay in the order of `GlobalForecaster`, series by series.
  The library has no function that only makes these tables, so [`features.blood`](features.blood) passes a fit and a prediction to
  `forecast_with` that only write them down.
- Each draw has its own seed for the fit. In `Booster` and LightGBM it picks the 200,000 rows that place the bins, so it changes
  nothing on smaller data. It also picks what `calibre-drawn` draws and what `silvi-stopped` holds out.
- `m5-all` takes every row, so its draws change the test rows and that seed, and not the training rows.
- `m5-all` has no run with one thread. It is there to see if silvi can hold all the rows, and `m5-10m` already gives the speed
  with one thread on large data.
- The housing file of silvi has one draw of 80% and 20% for each seed. `ocean_proximity` is a code, so that all three get
  the same numbers. The error is in 100,000 dollars.
- `housing` has 10 draws and M5 has 5. For each draw and number of threads, a round runs every library of the case once, in
  turns. That includes the changed copies of the libraries further down. A round with a gap doesn't count.
- The speed of a loop depends on its address in the program. So each of 5 draws has its own build, and the builds differ only in
  code that never runs.

Some settings can't be the same:

- All have up to 255 bins, but they place them differently. `Booster` and LightGBM want 3 rows in a bin and look at 200,000
  rows. silvi looks at all the rows, and has no smallest bin.
- silvi keeps its table in `f64`, and the other two got `f32`. See [below](#the-numbers-of-the-table).
- `Table.fit` of silvi also computes the loss after each tree and a digest of the data, on one thread. That is 1% of its time on
  `m5-1m` with one thread. With all threads it is 3% there, 6% on `m5-10m` and 12% on `m5-all`.

## Result

An M5 Pro with 6 fast and 12 slower cores. Each cell is the median, with the smallest and the largest value. The machine is
shared: the other programs took 16% of it during the median run, and 39% at most.

"against LightGBM" is the mean difference on the same draws, with its standard error. With 5 draws, a difference is beyond the noise
from about 2.8 standard errors on. The number of threads changes no error.

| | | RMSE | against LightGBM |
|---|---|---:|---:|
| housing | calibre | 0.4549 (0.4420 to 0.4757) | +0.10% ± 0.12 |
| housing | silvi | 0.4552 (0.4415 to 0.4742) | +0.24% ± 0.12 |
| housing | lightgbm | 0.4524 (0.4429 to 0.4736) |  |
| m5-100k | calibre | 2.1550 (2.1357 to 2.1640) | -0.03% ± 0.06 |
| m5-100k | silvi | 2.1529 (2.1381 to 2.1662) | -0.02% ± 0.05 |
| m5-100k | lightgbm | 2.1523 (2.1405 to 2.1661) |  |
| m5-1m | calibre | 2.0680 (2.0087 to 2.0825) | -0.08% ± 0.06 |
| m5-1m | silvi | 2.0724 (2.0071 to 2.0849) | +0.05% ± 0.11 |
| m5-1m | lightgbm | 2.0666 (2.0109 to 2.0880) |  |
| m5-10m | calibre | 2.0443 (2.0065 to 2.0777) | +0.07% ± 0.04 |
| m5-10m | silvi | 2.0481 (2.0034 to 2.0802) | +0.10% ± 0.05 |
| m5-10m | lightgbm | 2.0434 (2.0025 to 2.0785) |  |
| m5-all | calibre | 2.4316 (2.3818 to 2.4600) | -0.09% ± 0.05 |
| m5-all | silvi | 2.4333 (2.3804 to 2.4584) | -0.11% ± 0.05 |
| m5-all | lightgbm | 2.4330 (2.3810 to 2.4644) |  |

Time of the fit without reading files, and of the prediction of the test rows. `lightgbm-6` has 6 threads, because
LightGBM is slow on small data when it also uses the slower cores.

| | | fit, 1 thread, s | fit, all threads, s | predict, 1 thread, s | predict, all threads, s | peak, all threads, MB | the fit adds, 1 thread, MB | the fit adds, all threads, MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| housing | calibre | 0.154 (0.149 to 0.163) | 0.153 (0.149 to 0.157) | 0.0357 (0.0351 to 0.0381) | 0.00893 (0.00847 to 0.00952) | 8 (8 to 8) | 4 (4 to 4) | 5 (5 to 6) |
| housing | silvi | 0.207 (0.204 to 0.215) | 0.209 (0.204 to 0.24) | 0.03 (0.028 to 0.0339) | 0.0303 (0.0282 to 0.0315) | 16 (15 to 17) | 6 (5 to 6) | 12 (11 to 12) |
| housing | lightgbm | 0.146 (0.141 to 0.221) | 2.36 (2.2 to 2.89) | 0.0337 (0.0332 to 0.0358) | 0.00481 (0.00446 to 0.00541) | 81 (81 to 81) | 12 (12 to 15) | 14 (14 to 14) |
| housing | lightgbm-6 |  | 0.85 (0.718 to 1.12) |  | 0.0083 (0.00792 to 0.00961) | 80 (80 to 81) |  | 13 (13 to 13) |
| m5-100k | calibre | 0.464 (0.438 to 0.486) | 0.272 (0.265 to 0.292) | 2.93 (2.82 to 3.03) | 0.192 (0.191 to 0.203) | 71 (70 to 72) | 10 (10 to 10) | 19 (18 to 20) |
| m5-100k | silvi | 0.931 (0.858 to 1.05) | 0.681 (0.652 to 0.725) | 2.89 (2.81 to 2.93) | 2.89 (2.84 to 2.97) | 169 (168 to 172) | 14 (13 to 16) | 68 (66 to 70) |
| m5-100k | lightgbm | 0.753 (0.723 to 0.954) | 1.96 (1.78 to 2.23) | 2.52 (2.3 to 2.86) | 0.193 (0.186 to 0.199) | 132 (130 to 133) | 36 (35 to 37) | 41 (39 to 42) |
| m5-100k | lightgbm-6 |  | 0.84 (0.789 to 1.04) |  | 0.441 (0.429 to 0.448) | 127 (127 to 129) |  | 36 (36 to 38) |
| m5-1m | calibre | 3.27 (3.06 to 3.37) | 0.685 (0.66 to 0.728) | 1.63 (1.56 to 1.88) | 0.117 (0.114 to 0.131) | 277 (273 to 279) | 55 (54 to 60) | 74 (71 to 76) |
| m5-1m | silvi | 7.69 (7.52 to 8.64) | 2.94 (2.8 to 3) | 1.75 (1.59 to 2.4) | 1.86 (1.67 to 1.88) | 983 (905 to 993) | 521 (521 to 521) | 580 (502 to 590) |
| m5-1m | lightgbm | 4.88 (4.82 to 5.14) | 2.47 (2.35 to 2.62) | 1.48 (1.42 to 1.53) | 0.125 (0.12 to 0.159) | 332 (330 to 333) | 175 (174 to 177) | 165 (163 to 167) |
| m5-1m | lightgbm-6 |  | 1.79 (1.72 to 1.83) |  | 0.283 (0.274 to 0.308) | 342 (340 to 343) |  | 175 (174 to 177) |
| m5-10m | calibre | 14.8 (13.7 to 15.7) | 1.7 (1.67 to 2.04) | 0.279 (0.257 to 0.297) | 0.0203 (0.0189 to 0.021) | 2194 (2193 to 2196) | 459 (458 to 462) | 479 (478 to 480) |
| m5-10m | silvi | 46.2 (44.4 to 46.9) | 11 (10.4 to 11.5) | 0.248 (0.236 to 0.269) | 0.267 (0.252 to 0.323) | 9533 (8068 to 9729) | 5112 (4933 to 5218) | 6102 (4637 to 6299) |
| m5-10m | lightgbm | 17.8 (17 to 18.2) | 3.5 (3.38 to 3.66) | 0.205 (0.193 to 0.374) | 0.0266 (0.0261 to 0.0333) | 2283 (2280 to 2284) | 1355 (1355 to 1359) | 1360 (1357 to 1361) |
| m5-10m | lightgbm-6 |  | 4.42 (4.32 to 4.62) |  | 0.0522 (0.0505 to 0.0592) | 2245 (2242 to 2257) |  | 1322 (1319 to 1334) |
| m5-all | calibre |  | 0.858 (0.843 to 1.21) |  | 0.00499 (0.00447 to 0.00511) | 5067 (5061 to 5070) |  | 1044 (1038 to 1047) |
| m5-all | silvi |  | 6.59 (6.48 to 7.27) |  | 0.056 (0.0544 to 0.111) | 18555 (18285 to 18919) |  | 10523 (10239 to 10874) |
| m5-all | lightgbm |  | 2.33 (2.14 to 2.81) |  | 0.00766 (0.00634 to 0.00972) | 5199 (5188 to 5200) |  | 3122 (3111 to 3123) |

The peak holds the tables too, the memory that reading them left behind, and Python for LightGBM. What the fit adds is the
fairer number. silvi can hold all 23.7 million rows: it peaks at 18.6 GB, and `Booster` at 5.1 GB.

### Settings that only one of them has

`drawn` takes 70% of the rows and columns for each tree. `tweedie` is the Tweedie loss with power 1.1. `text` gives silvi the
names as text, so that it splits on sets of them. `stopped` holds out 20% of the rows, and stops after 20 trees without gain.
"against the plain one" is the same library without that setting. `m5-100k-long` has 200 trees.

| | | RMSE | against the plain one | fit, all threads, s |
|---|---|---:|---:|---:|
| housing | calibre-drawn | 0.4545 (0.4359 to 0.4740) | -0.05% ± 0.28 | 0.138 (0.135 to 0.146) |
| housing | silvi-text | 0.4518 (0.4398 to 0.4713) | -0.42% ± 0.20 | 0.212 (0.204 to 0.442) |
| housing | silvi-stopped | 0.4607 (0.4458 to 0.4771) | +1.17% ± 0.28 | 0.194 (0.169 to 0.206) |
| m5-100k | calibre-drawn | 2.1556 (2.1382 to 2.1759) | +0.14% ± 0.10 | 0.237 (0.219 to 0.243) |
| m5-100k | calibre-tweedie | 2.1155 (2.0810 to 2.1255) | -2.19% ± 0.50 | 0.31 (0.291 to 0.315) |
| m5-100k | silvi-text | 2.1543 (2.1355 to 2.1667) | -0.03% ± 0.07 | 0.699 (0.663 to 0.744) |
| m5-100k | silvi-stopped | 2.1760 (2.1512 to 2.1834) | +0.74% ± 0.13 | 0.586 (0.403 to 0.644) |
| m5-1m | calibre-drawn | 2.0665 (2.0146 to 2.0843) | +0.15% ± 0.07 | 0.555 (0.543 to 0.573) |
| m5-1m | calibre-tweedie | 2.0577 (1.9877 to 2.0826) | -0.53% ± 0.17 | 1.02 (0.986 to 1.06) |
| m5-1m | silvi-text | 2.0689 (2.0063 to 2.0826) | -0.13% ± 0.03 | 2.96 (2.85 to 3.05) |
| m5-1m | silvi-stopped | 2.0657 (2.0103 to 2.0935) | +0.07% ± 0.13 | 2.32 (2.22 to 2.85) |
| m5-100k-long | calibre | 2.1680 (2.1456 to 2.1850) |  | 0.563 (0.536 to 0.567) |
| m5-100k-long | silvi | 2.1667 (2.1483 to 2.1826) |  | 1.34 (1.26 to 1.35) |
| m5-100k-long | silvi-stopped | 2.1706 (2.1512 to 2.2007) | +0.22% ± 0.27 | 0.687 (0.401 to 1.24) |

The loss matters more than the library: Tweedie lowers the RMSE of M5 by 0.5% to 2.2%, and silvi doesn't have it.

### The numbers of the table

`silvi-singles` is silvi with a table in `f32`. It still computes in `f64`.

| | | RMSE | against silvi | fit, 1 thread, s | fit, all threads, s | the data before the fit, MB | the fit adds, 1 thread, MB | the fit adds, all threads, MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| m5-1m | silvi | 2.0724 (2.0071 to 2.0849) |  | 7.69 (7.52 to 8.64) | 2.94 (2.8 to 3) | 403 (403 to 403) | 521 (521 to 521) | 580 (502 to 590) |
| m5-1m | silvi-singles | 2.0724 (2.0071 to 2.0849) | +0.00% ± 0.00 | 7.59 (7.48 to 7.83) | 2.92 (2.82 to 5.27) | 303 (303 to 303) | 67 (66 to 68) | 329 (324 to 335) |
| m5-10m | silvi | 2.0481 (2.0034 to 2.0802) |  | 46.2 (44.4 to 46.9) | 11 (10.4 to 11.5) | 3430 (3430 to 3430) | 5112 (4933 to 5218) | 6102 (4637 to 6299) |
| m5-10m | silvi-singles | 2.0481 (2.0034 to 2.0802) | +0.00% ± 0.00 |  | 10.5 (10.1 to 10.9) | 2575 (2550 to 2575) |  | 3127 (1697 to 3220) |
| m5-all | silvi | 2.4333 (2.3804 to 2.4584) |  |  | 6.59 (6.48 to 7.27) | 8046 (8031 to 8046) |  | 10523 (10239 to 10874) |
| m5-all | silvi-singles | 2.4333 (2.3804 to 2.4584) | +0.00% ± 0.00 |  | 6.23 (6 to 7.07) | 6037 (6036 to 7095) |  | 6407 (3910 to 7576) |

- The error is the same to the last bit. The features are `f32` before silvi gets them, so `f64` adds nothing.
- The time doesn't change beyond the spread. The trees grow on codes of one byte in both.
- The memory does: `f32` takes 25% off the data before the fit, and 39% to 49% off what the fit adds with all threads. With
  one thread on `m5-1m` the fit adds 67 MB instead of 521. That is more than smaller numbers alone can save, and I didn't look
  for the rest.

## Why

### The error

The two libraries [place their bins differently](#cases), and even 100 draws of the housing data hardly show a difference between
their errors:

| | | difference of the RMSE |
|---|---|---:|
| housing-100 | silvi against calibre | +0.08% ± 0.05 |
| housing-100 | silvi against lightgbm-6 | +0.14% ± 0.05 |
| housing-100 | silvi-text against silvi | -0.26% ± 0.06 |

On `m5-all` silvi is 0.11% ± 0.05 better than LightGBM and `Booster` is 0.09% ± 0.05 better, both inside the noise.

### The speed with one thread

It's the order of the loops that count the histograms. `Booster` goes row by row, and adds a row to its 20 histograms. silvi
goes feature by feature, and adds all the rows of a leaf to one histogram. `calibre-columns` is `Booster` with these two loops
swapped, on the same codes in memory. It makes the same trees, and takes 2.5 times as long on `m5-1m`.

A part of that comes from codes that repeat. Feature by feature, when a row has the code of the row before, it adds to the bin
that the last one has just changed, and probably has to wait for that sum. Row by row, 19 other histograms come in between.
M5 has two kinds of repeats:

- The rows are sorted by series. So item, department, category, shop, state and price have the code of the row before in 95% to
  100% of the rows.
- 6 of the 20 columns have one value in more than half of the rows. These are the event, the SNAP day and the four lags of the
  sales, which are mostly 0. The row before has the same code in 50% to 84% of the rows.

Two cases take them away. `m5-1m-shuffled` has the same rows in a random order, so that only the second kind stays.
`m5-1m-distinct` keeps the order, and adds noise so that almost no code repeats. A little noise is enough for most columns, because
the bins then cut a value that many rows have into many bins. The price and the item have more values than bins, so they get a wide
noise, of up to 5 dollars and of up to 600 of the 3,049 items. That also blurs what these two tell the trees, for all the libraries
alike.

The repeats are counted on the codes, with the bins of silvi from the training rows. In `m5-1m-distinct` no column has more than 9%,
and the largest shares come from missing values.

| | | rows with the code of the row before, mean of the columns | columns where 90% of the rows have it |
|---|---|---:|---:|
| m5-1m |  | 55% | 6 |
| m5-1m-shuffled |  | 23% | 0 |
| m5-1m-distinct |  | 2% | 0 |

| | | m5-1m, fit, 1 thread, s | m5-1m-shuffled, fit, 1 thread, s | m5-1m-distinct, fit, 1 thread, s | m5-1m, fit, all threads, s |
|---|---|---:|---:|---:|---:|
|  | calibre | 3.27 (3.06 to 3.37) | 3.61 (3.28 to 4.04) | 2.79 (2.61 to 2.82) | 0.685 (0.66 to 0.728) |
|  | silvi | 7.69 (7.52 to 8.64) | 6.53 (6.16 to 6.59) | 3.64 (3.52 to 3.7) | 2.94 (2.8 to 3) |
|  | lightgbm | 4.88 (4.82 to 5.14) | 5.67 (5.42 to 6.22) | 2.56 (2.44 to 2.61) | 2.47 (2.35 to 2.62) |
|  | calibre-columns | 8.28 (7.99 to 8.65) | 6.58 (6.45 to 6.97) | 3.69 (3.62 to 4.15) | 1.08 (1.03 to 1.12) |
|  | silvi-shares |  |  |  | 2.59 (2.42 to 3.09) |

| | | m5-1m | m5-1m-shuffled | m5-1m-distinct |
|---|---|---:|---:|---:|
| silvi | times the median of `calibre` | 2.4 | 1.8 | 1.3 |
| calibre-columns | times the median of `calibre` | 2.5 | 1.8 | 1.3 |

Each of these gaps comes from runs in the same rounds. The three cases ran one after another, so a time of one case against that of
another is less sure. Shuffled, silvi takes 15% less time, `calibre-columns` 21% less and `Booster` 10% more, for a reason that I
didn't look for. With distinct codes all three take less time, silvi 53% and `Booster` 15%.

So most of the gap comes from the repeats: it falls from 2.4 to 1.8 times without the order of the rows, and to 1.3 times when
almost no repeats are left. `calibre-columns` keeps that 1.3 too, so it also comes from the order of the loops, but I didn't look
for the reason.

### The speed with all threads

silvi uses its threads for the bins and to count the histograms, and one thread for the rest. These are the steps of its fit,
from a copy of silvi with timers around two parts of `grow`, which ran in the same rounds:

| | | 1 thread, s | all threads, s |
|---|---|---:|---:|
| m5-1m | bins | 0.284 (0.283 to 0.308) | 0.0487 (0.0483 to 0.0565) |
| m5-1m | grow | 7.07 (6.93 to 7.33) | 2.58 (2.53 to 2.65) |
| m5-1m | grow: histograms | 6.03 (5.96 to 6.22) | 1.49 (1.46 to 1.53) |
| m5-1m | grow: moving the rows | 0.78 (0.709 to 0.823) | 0.768 (0.741 to 0.787) |
| m5-1m | learn | 0.213 (0.209 to 0.22) | 0.204 (0.202 to 0.21) |
| m5-1m | loss | 0.0694 (0.0681 to 0.0712) | 0.0691 (0.0676 to 0.0711) |
| m5-1m | digest | 0.0247 (0.0246 to 0.0255) | 0.0256 (0.0249 to 0.0268) |
| m5-10m | bins |  | 0.556 (0.539 to 0.624) |
| m5-10m | grow |  | 8.14 (7.95 to 8.49) |
| m5-10m | grow: histograms |  | 5.48 (5.33 to 5.61) |
| m5-10m | grow: moving the rows |  | 1.55 (1.49 to 1.64) |
| m5-10m | learn |  | 1.22 (1.16 to 1.3) |
| m5-10m | loss |  | 0.349 (0.334 to 0.366) |
| m5-10m | digest |  | 0.256 (0.246 to 0.276) |
| m5-all | bins |  | 1.27 (1.22 to 1.36) |
| m5-all | grow |  | 3.81 (3.61 to 3.95) |
| m5-all | grow: histograms |  | 2.48 (2.45 to 2.6) |
| m5-all | grow: moving the rows |  | 0.765 (0.763 to 0.787) |
| m5-all | learn |  | 0.66 (0.637 to 0.687) |
| m5-all | loss |  | 0.167 (0.162 to 0.168) |
| m5-all | digest |  | 0.61 (0.602 to 0.633) |

With all threads the steps add up to 2.9 s on `m5-1m`, 10.5 s on `m5-10m` and 6.5 s on `m5-all`. The whole fits above took 2.9 s,
11.0 s and 6.6 s.

The histograms stay the largest step with all threads. On `m5-1m` they go from 6.0 s to 1.5 s, twice the time of moving the rows of
a leaf to its two children. That stays near 0.77 s, because one thread does it.

On `m5-10m` silvi takes 11.0 s and `Booster` 1.70 s. The histograms take 5.5 s there, which is 3.2 times the whole fit of
`Booster`. Moving the rows takes 1.6 s. Everything that one thread does, so all but the bins and the histograms, adds up to
4.5 s, or 2.6 times the whole fit of `Booster`. So silvi would need both faster histograms and threads for the rest.

The largest gap is on `m5-all`: 6.59 s against 0.858 s, or 7.7 times. No single step makes it:

- The histograms take 2.5 s, 2.9 times the whole fit of `Booster`.
- What one thread does takes 2.8 s, 3.2 times the whole fit. That is 0.77 s for moving the rows, 0.66 s for learn, 0.61 s for the
  digest, 0.17 s for the loss, and the rest of `grow`.
- The bins take 1.3 s, 1.5 times the whole fit. silvi sorts all the values of a column for them, and `Booster` only 200,000.

The gap is larger than the 6.5 times of `m5-10m` because of the bins and the digest. silvi makes them once for each fit, and `m5-all`
has only 10 trees to share them. They are 29% of the steps there, and 8% on `m5-10m`. Without them the other steps are 5.4 times the
whole fit of `Booster` on `m5-all`, and 5.7 times on `m5-10m`.

`Booster` keeps the rows in blocks of 32,768, and each task moves and counts its own blocks.

silvi also counts a leaf of up to 65,536 rows with one thread. `silvi-shares` lowers that to 4,096: 12% less time.

### The memory

On `m5-1m` the fit of silvi adds 521 MB with one thread and 580 MB with all. On `m5-10m` it adds 4,933 to 5,218 MB with one
thread, and 4,637 to 6,299 MB with all. The largest value with all threads there is 1.3 times the smallest with one, so the
threads aren't the main cause.

The `f64` table is: with `f32` the fit adds 49% less on `m5-10m`, 3,127 MB. That is still 6.5 times what `Booster` adds, and I didn't
look for the rest.

## What each can learn

`Booster` from silvi:

- **Splits on names.** silvi orders the names of a column by their mean residual, and cuts that order in two. Measured in
  silvi, it lowers the RMSE by 0.26% ± 0.06 on the housing data and by 0.13% ± 0.03 on `m5-1m`, and does nothing on
  `m5-100k`. I expect the same for `Booster`, but didn't build it. silvi takes at most 255 names, so it leaves out the
  3,049 items of M5 when they are text. In these runs they stay a number.
- **Early stopping isn't worth it here.** It costs up to 1.2% of error, because the fit loses the rows that it holds out.
  With twice the trees on `m5-100k` it saves half of the time and the error doesn't move beyond the noise.
- silvi can save a model to a file and read it again, and has a yes or no outcome. `Booster` has neither. These add uses, not
  accuracy.

silvi from `Booster`:

- Count the histograms row by row. On `m5-1m` the order is worth a factor of 2.5 in `Booster`, with one thread.
  The histograms are its largest step with all threads too: 1.5 s of the 2.9 s of `m5-1m`, 5.5 s of the 10.5 s of `m5-10m`, and
  2.5 s of the 6.5 s of `m5-all`.
- Move the rows of a leaf with all threads: 0.77 s of the 2.9 s of `m5-1m`, and 1.6 s of the 10.5 s of `m5-10m`.
- Place the bins from a sample of the rows: they take 1.3 s of the 6.5 s of `m5-all`.
- Predict with all threads: 11 to 16 times faster in `Booster` on M5.
- Hold the table in `f32`. Measured in silvi, the fit adds 39% to 49% less memory, with the same error.
- Draw rows and columns, and have a Tweedie loss.
