# Does the live model's chance match recent sales, and can a small last step put it right?

The deployed model, scored on the tenth of homes never used to fit it, against the sales completing six to eighteen months later. Its overall
level is judged on its own; the groups below are read with the level set to each day's own. Ratio is sold / said: below 1 we promised too much.

| Scored on | Homes | Said | Sold | Sold / said |
|---|---|---|---|---|
| 2022-10-01 | 1,479,714 | 3.87% | 2.89% | 0.746 |
| 2023-10-01 | 1,509,017 | 3.48% | 3.65% | 1.050 |
| 2024-10-01 | 1,535,501 | 3.30% | 3.29% | 0.996 |

## By value, every home: ratio as now, by day

| | 2022-10-01 | 2023-10-01 | 2024-10-01 |
|---|---|---|---|
| cheapest tenth | 1.186 ±0.029 | 1.017 ±0.028 | 1.135 ±0.028 |
| 10 to 25% | 1.066 ±0.023 | 1.038 ±0.021 | 1.126 ±0.021 |
| 25 to 50% | 0.969 ±0.018 | 0.996 ±0.016 | 1.037 ±0.016 |
| 50 to 75% | 0.935 ±0.019 | 0.997 ±0.016 | 0.949 ±0.018 |
| 75 to 90% | 0.969 ±0.026 | 0.986 ±0.023 | 0.897 ±0.024 |
| 90 to 97% | 1.001 ±0.040 | 0.967 ±0.035 | 0.877 ±0.037 |
| 97 to 99% | 1.064 ±0.076 | 0.931 ±0.069 | 0.800 ±0.075 |
| dearest 1% | 1.052 ±0.112 | 0.919 ±0.100 | 0.759 ±0.111 |

## By value, the top quarter: ratio as now, by day

| | 2022-10-01 | 2023-10-01 | 2024-10-01 |
|---|---|---|---|
| cheapest tenth | 1.188 ±0.052 | 1.028 ±0.051 | 1.072 ±0.059 |
| 10 to 25% | 1.025 ±0.034 | 1.004 ±0.032 | 1.116 ±0.033 |
| 25 to 50% | 0.951 ±0.027 | 1.008 ±0.023 | 1.035 ±0.024 |
| 50 to 75% | 0.935 ±0.031 | 1.008 ±0.026 | 0.958 ±0.027 |
| 75 to 90% | 0.984 ±0.051 | 1.027 ±0.041 | 0.899 ±0.042 |
| 90 to 97% | 0.998 ±0.092 | 1.074 ±0.069 | 0.916 ±0.070 |
| 97 to 99% | 1.026 ±0.202 | 1.053 ±0.147 | 0.786 ±0.154 |
| dearest 1% | 0.954 ±0.364 | 0.930 ±0.253 | 0.777 ±0.239 |

## By kind of home: ratio as now, by day

| | 2022-10-01 | 2023-10-01 | 2024-10-01 |
|---|---|---|---|
| Detached | 0.890 ±0.020 | 0.913 ±0.017 | 0.916 ±0.018 |
| Flat | 1.118 ±0.021 | 1.054 ±0.019 | 0.983 ±0.021 |
| Semi | 0.976 ±0.018 | 1.006 ±0.016 | 1.026 ±0.016 |
| Terraced | 1.043 ±0.017 | 1.038 ±0.015 | 1.061 ±0.016 |

## London and elsewhere: ratio as now, by day

| | 2022-10-01 | 2023-10-01 | 2024-10-01 |
|---|---|---|---|
| Elsewhere | 0.992 ±0.010 | 0.990 ±0.009 | 1.011 ±0.009 |
| London | 1.122 ±0.037 | 1.143 ±0.031 | 0.851 ±0.037 |

## Along the chance itself: ratio as now, by day

| | 2022-10-01 | 2023-10-01 | 2024-10-01 |
|---|---|---|---|
| (0.0, 0.02] | 1.034 ±0.027 | 0.869 ±0.049 | 0.924 ±0.038 |
| (0.02, 0.03] | 1.019 ±0.016 | 0.986 ±0.019 | 0.993 ±0.017 |
| (0.03, 0.04] | 0.984 ±0.018 | 1.006 ±0.015 | 1.015 ±0.016 |
| (0.04, 0.05] | 0.980 ±0.024 | 0.999 ±0.018 | 1.011 ±0.020 |
| (0.05, 0.06] | 0.988 ±0.037 | 1.016 ±0.023 | 1.015 ±0.029 |
| (0.06, 0.08] | 0.958 ±0.055 | 1.030 ±0.027 | 0.987 ±0.038 |
| (0.08, 0.1] | 0.979 ±0.159 | 1.025 ±0.063 | 0.992 ±0.090 |
| (0.1, 0.15] | 1.088 ±0.173 | 1.097 ±0.097 | 0.988 ±0.105 |
| (0.15, 1.0] | 0.738 ±0.269 | 0.847 ±0.155 | 0.721 ±0.149 |

## A last step, learned on earlier days and used on a later one

Each step is learned on the days before and used on the day after. It passes if, on both later days, it lowers the log loss, at least halves the miss by value among all homes and brings it down in the top quarter, and costs no ranking (the range does not lie below zero, and the loss is under 0.01). Of those that pass, the one with the lowest log loss is used.

| Used on | Step | Log loss | Miss by value, all | Miss by value, top quarter | Ranking, times random (was) | Difference (95% range) | Passes |
|---|---|---|---|---|---|---|---|
| 2023-10-01 | as now | 0.153629 | 1.6% | 1.4% |  | | |
| 2023-10-01 | value | 0.153691 | 5.0% | 6.4% | 1.7725 (1.7963) | -0.024 (-0.041 to -0.006) | no |
| 2023-10-01 | value and kind | 0.153511 | 4.7% | 6.2% | 1.7907 (1.7963) | -0.006 (-0.025 to +0.017) | no |
| 2023-10-01 | and London | 0.153498 | 4.7% | 6.1% | 1.7927 (1.7963) | -0.004 (-0.021 to +0.016) | no |
| 2024-10-01 | as now | 0.142044 | 8.5% | 6.5% |  | | |
| 2024-10-01 | value | 0.141952 | 5.9% | 5.5% | 1.7556 (1.736) | +0.020 (+0.005 to +0.035) | no |
| 2024-10-01 | value and kind | 0.141737 | 5.9% | 5.6% | 1.7881 (1.736) | +0.052 (+0.032 to +0.073) | no |
| 2024-10-01 | and London | 0.141747 | 5.9% | 5.7% | 1.7922 (1.736) | +0.056 (+0.036 to +0.076) | no |

Used in the live score: none.

