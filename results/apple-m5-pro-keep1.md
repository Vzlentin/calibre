M5, all series, 42,840 nodes. Apple M5 Pro, 18 cores. Median of 5 alternating runs, in seconds.

| Seasonal naive, bottom-up, 2 split calibrations | python | blood | blood, 1 thread | speed-up |
|---|---:|---:|---:|---:|
| panel | 0.059 | 0.004 | 0.004 | 15x |
| hierarchy | 0.076 | 0.005 | 0.005 | 15x |
| aggregate | 0.569 | 0.078 | 0.091 | 7x |
| forecast | 0.085 | 0.044 | 0.017 | 2x |
| reconcile | 0.134 | 0.075 | 0.083 | 2x |
| split_steps | 5.031 | 0.134 | 1.266 | 38x |
| split_span | 0.644 | 0.044 | 0.077 | 15x |
| **total** | 6.600 (6.57 to 6.63) | 0.384 (0.38 to 0.39) | 1.543 (1.53 to 1.61) | 17x |

| 2 models, ExpWeights, bottom-up, ACI | python | blood | blood, 1 thread | speed-up |
|---|---:|---:|---:|---:|
| forecast | 0.110 | 0.008 | 0.030 | 14x |
| combine | 0.984 | 0.068 | 0.445 | 14x |
| reconcile | 0.106 | 0.023 | 0.072 | 5x |
| aci_span | 0.680 | 0.010 | 0.097 | 68x |
| **total** | 1.881 (1.88 to 1.96) | 0.109 (0.11 to 0.11) | 0.645 (0.64 to 0.65) | 17x |
