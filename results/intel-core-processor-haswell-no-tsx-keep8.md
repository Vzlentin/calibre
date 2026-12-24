M5, 1 in 8 series, 4,729 nodes. Intel Core Processor (Haswell, no TSX), 4 cores. Median of 5 alternating runs, in seconds.

| Seasonal naive, bottom-up, 2 split calibrations | python | blood | blood, 1 thread | speed-up |
|---|---:|---:|---:|---:|
| panel | 0.080 | 0.004 | 0.004 | 20x |
| hierarchy | 0.060 | 0.002 | 0.002 | 30x |
| aggregate | 0.280 | 0.027 | 0.054 | 10x |
| forecast | 0.064 | 0.009 | 0.013 | 7x |
| reconcile | 0.169 | 0.024 | 0.050 | 7x |
| split_steps | 2.776 | 0.136 | 0.414 | 20x |
| split_span | 0.442 | 0.010 | 0.026 | 44x |
| **total** | 3.861 (3.41 to 4.41) | 0.218 (0.19 to 0.24) | 0.552 (0.52 to 0.61) | 18x |

| 2 models, ExpWeights, bottom-up, ACI | python | blood | blood, 1 thread | speed-up |
|---|---:|---:|---:|---:|
| forecast | 0.173 | 0.014 | 0.028 | 12x |
| combine | 1.346 | 0.048 | 0.179 | 28x |
| reconcile | 0.170 | 0.024 | 0.049 | 7x |
| aci_span | 0.390 | 0.012 | 0.042 | 32x |
| **total** | 2.104 (2.04 to 2.44) | 0.100 (0.09 to 0.10) | 0.291 (0.23 to 0.32) | 21x |
