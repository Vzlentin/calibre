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
