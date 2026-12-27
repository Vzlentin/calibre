| 1 thread, seconds | total | products of the factorization | products of the solves | products inside a tile | build the matrix | factor the diagonal tiles | rest of the triangular solves | weights and sums | gather and scatter | share of products | total with 18 threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ols` | 27.49 | 14.46 | 11.98 | 0.25 | 0.04 | 0.01 | 0.09 | 0.08 | 0.58 | 97.0% (97.0% to 97.1%) | 3.13 (2.80 to 3.17) |
| `wls_struct` | 27.67 | 14.45 | 12.14 | 0.25 | 0.05 | 0.01 | 0.09 | 0.08 | 0.60 | 97.1% (97.0% to 97.1%) | 3.14 (2.87 to 3.31) |
| `wls_var` | 27.91 | 14.87 | 11.96 | 0.27 | 0.05 | 0.01 | 0.09 | 0.08 | 0.59 | 97.0% (97.0% to 97.1%) | 3.15 (2.94 to 3.22) |
| `mint_shrink` | 28.09 | 14.66 | 12.37 | 0.24 | 0.04 | 0.01 | 0.09 | 0.11 | 0.57 | 97.1% (96.9% to 97.1%) | 3.19 (3.03 to 3.28) |
