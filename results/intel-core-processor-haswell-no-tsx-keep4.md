M5, 1 in 4 series, 10,826 nodes. Intel Core Processor (Haswell, no TSX), 4 cores. Median of 5 alternating runs, in seconds.

| Seasonal naive, bottom-up, 2 split calibrations | python | blood | blood, 1 thread | speed-up |
|---|---:|---:|---:|---:|
| panel | 0.154 | 0.006 | 0.008 | 26x |
| hierarchy | 0.109 | 0.004 | 0.004 | 27x |
| aggregate | 0.817 | 0.048 | 0.114 | 17x |
| forecast | 0.227 | 0.012 | 0.019 | 19x |
| reconcile | 0.415 | 0.054 | 0.108 | 8x |
| split_steps | 5.958 | 0.323 | 0.982 | 18x |
| split_span | 1.427 | 0.020 | 0.056 | 71x |
| **total** | 9.517 (8.72 to 9.58) | 0.468 (0.42 to 0.62) | 1.291 (1.20 to 1.55) | 20x |

| 2 models, ExpWeights, bottom-up, ACI | python | blood | blood, 1 thread | speed-up |
|---|---:|---:|---:|---:|
| forecast | 0.361 | 0.024 | 0.056 | 15x |
| combine | 5.426 | 0.092 | 0.297 | 59x |
| reconcile | 0.403 | 0.055 | 0.104 | 7x |
| aci_span | 1.734 | 0.029 | 0.072 | 60x |
| **total** | 7.837 (7.36 to 9.24) | 0.200 (0.18 to 0.30) | 0.530 (0.50 to 0.57) | 39x |
