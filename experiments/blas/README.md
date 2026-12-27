# BLAS against our own MinT solver

Do `pkg/blas`, in pure Blood, or `pkg/blas/cblas`, on Apple Accelerate, make the reconcilers faster? The test is all of M5:
42,840 nodes, 12,350 of them aggregates, and 1,792 forecasts of each node.

No. Accelerate saves about a quarter of 3 seconds, and leaving the zeros out of our own solver saves more than 80%, in pure Blood. The matrix that `ols` and
`wls_*` factor is 99.6% zeros, and the order of the aggregates decides if they stay. `mint_shrink` only adds 64 columns to that matrix.
Next to that, Accelerate has 0.15 s left to save.

"The core" below is the core at `6c41a71`, which held the zeros. "Without the zeros" is a trial of the idea. `core/reconcile` works this way now,
with its own code, and is a little faster than the trial.

| `mint_shrink` | 18 threads | gain | 1 thread | gain | what it costs |
| --- | ---: | ---: | ---: | ---: | --- |
| core | 2.88 s | | 29.9 s | | |
| `blas` | 32.5 s | none, 11 times slower | 346 s | none, 12 times slower | a dependency |
| `blas.cblas` | 2.10 s | 0.78 s, 27% | 4.2 s | 25.7 s, 86% | FFI in the core, OpenBLAS on Linux, bits that depend on the library |
| core without the zeros | 0.37 s | 2.51 s, 87% | 1.5 s | 28.4 s, 95% | more code, and a fallback for `mint_shrink` |
| `blas.cblas` without the zeros | 0.22 s | 2.66 s, 92% | 0.7 s | 29.2 s, 98% | all of the above |

The gain is in seconds and in percent of `fit` and `reconcile` together. For `ols`, `wls_struct` and `wls_var` with 18 threads, it's 0.8 s and
27% with `blas.cblas`, 2.6 s and 90% without the zeros, and 2.7 s and 94% with both.

## Recommendation

- `blas`: no. It is 11 times slower than our product. Its `dgemm` is a reference, three plain loops without SIMD.
- `blas.cblas`: no. With one thread it's 7 times faster, but we run with all of them, and there the gain is a quarter. One thread already
  gets 484 GFlop/s from Accelerate and 18 get 684, probably because the cores share the matrix units of the chip. It costs `ffi`
  in a package that calls no C today, `blas.cblas.Sys` in the `needs` of `fit`, `reconcile` and all that calls them, and
  OpenBLAS on Linux. The bits then depend on the library of each machine.
- Our own order: yes. Part 5 describes it.
- `blas.cblas` on top of our own order: no. 0.15 s doesn't pay for the C dependency.

## 1. Where the time goes

| 1 thread, seconds | total | products of the factorization | products of the solves | products inside a tile | build the matrix | factor the diagonal tiles | rest of the triangular solves | weights and sums | gather and scatter | share of products | total with 18 threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ols` | 27.49 | 14.46 | 11.98 | 0.25 | 0.04 | 0.01 | 0.09 | 0.08 | 0.58 | 97.0% (97.0% to 97.1%) | 3.13 (2.80 to 3.17) |
| `wls_struct` | 27.67 | 14.45 | 12.14 | 0.25 | 0.05 | 0.01 | 0.09 | 0.08 | 0.60 | 97.1% (97.0% to 97.1%) | 3.14 (2.87 to 3.31) |
| `wls_var` | 27.91 | 14.87 | 11.96 | 0.27 | 0.05 | 0.01 | 0.09 | 0.08 | 0.59 | 97.0% (97.0% to 97.1%) | 3.15 (2.94 to 3.22) |
| `mint_shrink` | 28.09 | 14.66 | 12.37 | 0.24 | 0.04 | 0.01 | 0.09 | 0.11 | 0.57 | 97.1% (96.9% to 97.1%) | 3.19 (3.03 to 3.28) |

Products are 97% of the time, so a faster product does help. Building the matrix takes 0.05 s. The steps are from the run with the
median total, on a copy of the solver with timers.

Two things about this measurement:

- `ols` and `wls_*` take as long as `mint_shrink` here, about 3 s and not more than 4.
- `m5.reconcile` forecasts every node with one linear model. These forecasts already add up, so each reconciler returns its
  input, and a wrong solver would give the right answer. Its times are fine. Here the series have a seasonal naive forecast and the
  aggregates a window average, so the methods give different answers.

## 2. The products alone

| rows x columns x inner, in GFlop/s | core, 18 threads | `blas`, 18 threads | `blas.cblas`, 18 threads | core, 1 thread | `blas`, 1 thread | `blas.cblas`, 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 x 96 x 48 | 345 (296 to 478) | 32 (31 to 37) | 336 (326 to 342) | 29 (28 to 48) | 3 (3 to 4) | 117 (117 to 118) |
| 96 x 64 x 96 | 473 (409 to 517) | 37 (28 to 38) | 657 (624 to 722) | 49 (45 to 49) | 3 (3 to 3) | 455 (445 to 455) |
| 96 x 96 x 96 | 444 (354 to 461) | 36 (27 to 39) | 684 (666 to 726) | 49 (38 to 49) | 3 (3 to 3) | 484 (412 to 484) |
| 192 x 192 x 192 | 455 (389 to 482) | 24 (21 to 26) | 683 (641 to 710) | 50 (44 to 50) | 3 (3 to 3) | 511 (473 to 511) |
| 384 x 384 x 384 | 349 (249 to 366) | 19 (16 to 21) | 641 (613 to 671) | 43 (43 to 45) | 2 (2 to 2) | 527 (527 to 528) |
| 768 x 768 x 768 | 123 (121 to 128) | 8 (8 to 9) | 482 (472 to 489) | 36 (34 to 36) | 1 (1 to 1) | 455 (454 to 468) |

The solver multiplies 96 x 96 x 96 in the factorization, 96 x 64 x 96 in the solves, and 4 rows at a time inside a tile. With 18
threads, each one works on its own tiles.

## 3. The whole solver

| 18 threads, seconds | `ols` | `wls_struct` | `wls_var` | `mint_shrink` |
| --- | ---: | ---: | ---: | ---: |
| core | 2.80 (2.71 to 3.00) | 2.83 (2.67 to 3.02) | 2.91 (2.81 to 3.58) | 2.88 (2.78 to 3.01) |
| `blas` | 31.37 (29.63 to 32.26) | 31.54 (29.67 to 35.47) | 31.05 (29.98 to 34.30) | 32.45 (30.45 to 33.65) |
| `blas.cblas` | 2.06 (2.03 to 2.06) | 2.06 (2.04 to 2.56) | 2.07 (2.05 to 2.07) | 2.10 (2.08 to 2.13) |
| core without the zeros | 0.27 (0.26 to 0.27) | 0.28 (0.26 to 0.31) | 0.27 (0.26 to 0.28) | 0.37 (0.36 to 0.38) |
| `blas.cblas` without the zeros | 0.16 (0.16 to 0.18) | 0.16 (0.16 to 0.22) | 0.16 (0.16 to 0.17) | 0.22 (0.22 to 0.23) |

| 1 thread, seconds | `ols` | `wls_struct` | `wls_var` | `mint_shrink` |
| --- | ---: | ---: | ---: | ---: |
| core | 27.66 (27.06 to 30.62) | 29.98 (28.02 to 31.51) | 29.44 (27.42 to 31.22) | 29.89 (28.58 to 31.61) |
| `blas.cblas` | 4.03 (3.92 to 4.29) | 4.24 (3.92 to 4.44) | 4.13 (3.94 to 4.39) | 4.18 (4.10 to 4.59) |
| core without the zeros | 0.88 (0.87 to 0.96) | 0.93 (0.88 to 0.95) | 0.92 (0.87 to 0.94) | 1.51 (1.48 to 1.54) |
| `blas.cblas` without the zeros | 0.55 (0.54 to 0.59) | 0.55 (0.54 to 0.58) | 0.56 (0.54 to 0.62) | 0.68 (0.67 to 0.69) |

| against the core | largest difference | values that differ, of 76,769,280 | same bits for 1 thread and 18 threads, in every run |
| --- | ---: | ---: | ---: |
| core | 0.0e+00 | 0 | yes |
| `blas` | 1.2e-07 | 304 | yes |
| `blas.cblas` | 7.5e-09 | 36 | yes |
| core without the zeros | 2.0e-07 | 412 | yes |
| `blas.cblas` without the zeros | 2.0e-07 | 412 | yes |

| peak memory of `mint_shrink` | GB |
| --- | ---: |
| core | 3.1 |
| `blas.cblas` | 3.3 |
| core without the zeros | 2.7 |

Seconds are the median, with the fastest and slowest run. Those of one thread are CPU time. With one thread, `blas` only
runs on `mint_shrink`, in the table below, because a run takes 6 minutes.

The core has tiles of 96, Accelerate too, and `blas` has 48. Without the zeros, smaller tiles hold fewer of them, so these versions
have tiles of 32 with our product and 48 with Accelerate:

| `mint_shrink`, seconds | tile | block | columns of a task | holds the zeros | 18 threads | 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| core | 96 | 96 | 64 | yes | 2.83 (2.81 to 2.95) | 27.97 (27.76 to 31.04) |
| core | 32 | 32 | 64 | yes | 3.25 (3.17 to 3.35) | 30.99 (29.91 to 33.08) |
| core | 48 | 48 | 64 | yes | 3.04 (2.95 to 3.17) | 28.19 (27.64 to 30.59) |
| core | 192 | 96 | 64 | yes | 3.57 (3.43 to 3.68) | 31.76 (29.99 to 35.90) |
| `blas.cblas` | 48 | 48 | 128 | yes | 2.35 (2.31 to 2.36) | 4.48 (4.36 to 4.88) |
| `blas.cblas` | 96 | 48 | 128 | yes | 2.14 (2.11 to 2.18) | 4.31 (4.16 to 5.03) |
| `blas.cblas` | 192 | 48 | 128 | yes | 2.33 (2.30 to 2.59) | 4.61 (4.24 to 4.69) |
| `blas.cblas` | 384 | 48 | 128 | yes | 2.31 (2.29 to 2.33) | 5.06 (4.61 to 6.59) |
| `blas.cblas` | 768 | 96 | 128 | yes | 3.28 (3.06 to 3.51) | 5.79 (5.08 to 6.38) |
| core | 16 | 16 | 64 | no | 0.37 (0.33 to 0.44) | 1.48 (1.43 to 1.83) |
| core | 32 | 32 | 64 | no | 0.27 (0.27 to 0.30) | 1.55 (1.46 to 1.88) |
| core | 48 | 48 | 64 | no | 0.31 (0.30 to 0.37) | 1.73 (1.56 to 2.08) |
| core | 96 | 96 | 64 | no | 0.35 (0.35 to 0.36) | 2.03 (1.90 to 2.15) |
| `blas.cblas` | 24 | 24 | 128 | no | 0.23 (0.23 to 0.24) | 0.66 (0.62 to 0.70) |
| `blas.cblas` | 48 | 48 | 128 | no | 0.22 (0.22 to 0.23) | 0.70 (0.65 to 0.72) |
| `blas.cblas` | 96 | 48 | 128 | no | 0.25 (0.25 to 0.26) | 0.75 (0.72 to 0.80) |
| `blas` | 24 | 24 | 64 | yes | 33.64 (33.24 to 34.11) | 341.05 (337.84 to 368.47) |
| `blas` | 48 | 48 | 64 | yes | 34.18 (32.68 to 36.89) | 346.32 (343.28 to 355.58) |
| `blas` | 96 | 96 | 64 | yes | 32.50 (32.08 to 35.12) | 365.74 (361.09 to 387.75) |
| `blas` | 192 | 48 | 64 | yes | 47.06 (46.09 to 51.37) | 413.25 (408.63 to 435.79) |

Accelerate gets blocks of 48 rows inside a tile, and the 4 rows inside a block stay with our product, which is faster there with 18 threads. Its
solves take 128 columns at a time.

### Same forecasts

A forecast is a float32 that comes from a float64 solve, so two correct solvers give the same float32, or its neighbour when the
float64 is next to the middle. A difference is a share of the forecast, or in units when the forecast is below 1.
412 of 76.8 million values differ at most, by 2e-7 at most. One step of float32 is up to 1.2e-7, and an aggregate adds the steps
of its series.

Every version gives the same bits with 1 and with 18 threads, in every run, because a thread takes whole tiles. For the core that's a property
of the code. For Accelerate it's what we saw on one machine and one macOS, Apple doesn't promise it.

## 4. The Python calibre

| series | nodes | threads | seconds | `ols` | `wls_struct` | `wls_var` | `mint_shrink` | largest difference with the core | peak GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 in 8 | 4,729 | 18 threads | Python calibre | 5.714 (5.476 to 5.983) | 5.639 (5.515 to 5.834) | 5.592 (5.447 to 6.161) | 1.682 (1.677 to 2.386) | 2.3e-07 | 3.9 |
| 1 in 8 | 4,729 | 18 threads | core | 0.019 (0.018 to 0.022) | 0.018 (0.017 to 0.020) | 0.018 (0.018 to 0.020) | 0.027 (0.025 to 0.029) | 0.0e+00 |  |
| 1 in 8 | 4,729 | 1 thread | Python calibre | 5.466 (5.414 to 5.835) | 5.541 (5.334 to 5.608) | 5.596 (5.463 to 6.047) | 1.946 (1.648 to 2.149) | 2.3e-07 | 3.9 |
| 1 in 8 | 4,729 | 1 thread | core | 0.124 (0.116 to 0.127) | 0.126 (0.119 to 0.129) | 0.126 (0.119 to 0.129) | 0.155 (0.150 to 0.167) | 0.0e+00 |  |
| 1 in 4 | 10,826 | 18 threads | Python calibre | 26.735 (25.992 to 29.864) | 26.797 (26.274 to 35.314) | 27.427 (25.881 to 29.266) | 13.022 (12.642 to 15.918) | 2.3e-07 | 11.7 |
| 1 in 4 | 10,826 | 18 threads | core | 0.147 (0.137 to 0.165) | 0.146 (0.136 to 0.148) | 0.145 (0.137 to 0.169) | 0.168 (0.157 to 0.169) | 0.0e+00 |  |
| 1 in 4 | 10,826 | 1 thread | Python calibre | 26.777 (26.149 to 28.791) | 26.497 (25.514 to 28.394) | 26.134 (25.794 to 28.164) | 13.488 (12.686 to 15.814) | 2.3e-07 | 11.7 |
| 1 in 4 | 10,826 | 1 thread | core | 1.304 (1.280 to 1.489) | 1.306 (1.224 to 1.484) | 1.276 (1.233 to 1.411) | 1.443 (1.401 to 1.642) | 0.0e+00 |  |

We didn't run all of M5. `mint_shrink` holds about 9 matrices of all the nodes, and one of them takes 14.7 GB there, so it needs about 130 GB. The others
build a sparse matrix of the series that the total fills, 11 GB before its factors, on a shared Mac of 48 GB. The peak includes the M5 data.

The Python calibre uses one thread in both cases. Its numpy and scipy call Accelerate, which stayed on one core with and without
`VECLIB_MAXIMUM_THREADS=1` when we timed products, Cholesky factorizations and solves of 5,000 rows. So compare it with the core on 1 thread.

## 5. The zeros

A row of the matrix `C W C'` is an aggregate, and two aggregates only meet when they share a series. The 9,147 item and
state pairs share none, and neither do the 3,049 items. With the large aggregates first, as in the hierarchy of M5, the
factorization starts with the states. They meet almost all the others, and in the end every tile is full. With the small ones first,
2,611 of the 74,691 tiles of 32 rows are left, 3.5%.

`mint_shrink` adds the common errors `G G'` to the matrix, 64 columns that fill every tile. The formula
`(M + G G')^-1 = M^-1 - M^-1 G (I + G' M^-1 G)^-1 G' M^-1` keeps them out. It is wrong when the covariance is close to singular,
because it then subtracts two large numbers. The largest value on the diagonal of `I + G' M^-1 G` shows it: 21 on M5, and 1.7e9 for a
covariance close to singular. So `mint_shrink` needs the whole matrix as a fallback.

## How it was measured

On an Apple M5 Pro, with Blood 0.0.22. Versions ran in turns, 5 times. A round waited for a quiet machine, and started again when other programs
used 3 cores or more during it. When a step had spent half an hour on this, the next rounds counted anyway, and `busy_cores` in
[`results/`](results) says so.
