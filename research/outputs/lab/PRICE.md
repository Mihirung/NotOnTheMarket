# What each home would sell for

Prices predicted as of October 2024 for the 506,172 homes that then sold between April 2025 and March 2026, against what they fetched. The model was fitted on three
earlier cut-offs (October 2020, 2021 and 2022) and saw none of these sales. No market growth is assumed: prices moved +0.9% between the cut-off and the sales.

| Prediction | Typical miss | Within 10% | Within 20% | Lean |
|---|---|---|---|---|
| Last price moved with the outcode's median (used until December 2026) | 11.8% | 43.9% | 71.0% | -1.8% |
| Last price moved with a repeat-sales index | 10.8% | 47.3% | 74.2% | -7.3% |
| Model without floor areas | 7.9% | 59.6% | 84.5% | -1.1% |
| **Model (deployed)** | 7.7% | 60.8% | 85.4% | -1.5% |

The likely range holds 80.0% of the sales, after widening the fitted range 1.064 times (it held 77.5% before). It runs from -14% to +18% around the prediction for the middle home.

| Type | Homes | Rough figure's typical miss | Model's typical miss | Within 10% | Within 20% | In the likely range |
|---|---|---|---|---|---|---|
| Detached | 118,566 | 11.3% | 8.1% | 58.5% | 83.9% | 80.3% |
| Semi-detached | 148,215 | 11.0% | 7.4% | 62.2% | 86.9% | 80.5% |
| Terraced | 149,754 | 11.1% | 7.4% | 62.1% | 86.4% | 79.5% |
| Flat | 89,637 | 16.0% | 7.9% | 59.0% | 83.4% | 79.4% |

| Owned for | Homes | Rough figure's typical miss | Model's typical miss | Within 10% | Within 20% | In the likely range |
|---|---|---|---|---|---|---|
| Under 5 years | 138,520 | 9.1% | 5.9% | 71.5% | 91.5% | 80.6% |
| 5 to 9 | 137,272 | 10.3% | 7.0% | 65.1% | 89.0% | 81.2% |
| 10 to 19 | 140,228 | 14.2% | 9.1% | 53.8% | 81.5% | 78.9% |
| 20 or more | 90,152 | 17.1% | 10.4% | 48.4% | 76.6% | 78.8% |

| Predicted price | Homes | Rough figure's typical miss | Model's typical miss | Within 10% | Within 20% | In the likely range |
|---|---|---|---|---|---|---|
| Under £200k | 133,123 | 14.9% | 9.0% | 54.2% | 80.9% | 78.7% |
| £200k to £500k | 288,929 | 10.5% | 6.9% | 65.0% | 88.3% | 80.5% |
| £500k to £1m | 70,193 | 11.6% | 8.1% | 58.3% | 84.4% | 80.4% |
| Over £1m | 13,927 | 15.6% | 11.0% | 46.1% | 74.8% | 78.8% |

What the model leans on most: pct_mean 23.1%, pct_age 13.4%, pc_mean 8.6%, pc_step 5.3%, earlier 5.3%, sect_mean 4.8%, sec_step 3.5%, months 3.4%, pct_m2 3.1%, log_paid 2.9%.

**Limits.** Only homes that sold can be tested, and those that sell soon after buying have often been improved. The model cannot see condition or most extensions. Sales of the last few
months are still being registered, so the newest prices rest on fewer sales.
