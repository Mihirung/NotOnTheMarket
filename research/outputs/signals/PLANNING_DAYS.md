# Planning history and owners of twenty years or more: the second look

The first (screen_planning.py, 2017 and 2018, 116 councils) found it does for them, +0.163 (+0.047 to +0.283) in sellers found
in the best tenth of each district, times random, and for nobody else. That was one strong result among twenty, so it might
have been luck. This is the one test that decides it, set down before it was run:

  Homes    the tenth never used to fit the live model, owned on 1 October of 2015 to 2019 (chance_days.py day), where the councils
           downloaded in full cover the home's area on that day
  Compare  a small second step on the live model's figure and the years owned, with and without the planning columns
           (planning_signals.py). Each is learned on the days at least two years before the one it is used on, so on nothing
           that would not have been known, and used on 1 October 2018 and 2019
  Passes   if, for owners of twenty years or more, the two days together gain with a 95% range wholly above zero, and both gain
           on their own. Other owners are reported, not decided on.

It was first set down for 2021 to 2024 and could not run: the applications downloaded are those of 2003 to 2019, so nothing
after can be read. No result was seen. For the same reason a pass alone does not put planning in the live score: that also
needs the applications of 2020 to today.

165 councils downloaded in full; they cover 61% to 62% of the homes, by day.

| Owners | Without | With | Gain, both days together | Nine months out or more | 2018-10-01 | 2019-10-01 |
|---|---|---|---|---|---|---|
| 20 years or more | 1.546 | 1.607 | +0.061 (-0.003 to +0.124) | +0.050 (-0.018 to +0.121) | +0.075 (-0.054 to +0.176) | +0.050 (-0.018 to +0.131) |
| 10 to 19 years | 1.556 | 1.605 | +0.049 (+0.025 to +0.074) | +0.054 (+0.027 to +0.083) | +0.049 (+0.015 to +0.091) | +0.049 (+0.009 to +0.086) |
| Under 10 years | 1.658 | 1.672 | +0.014 (-0.007 to +0.034) | +0.011 (-0.013 to +0.032) | +0.026 (-0.006 to +0.058) | +0.004 (-0.024 to +0.030) |
| All | 1.746 | 1.766 | +0.020 (+0.003 to +0.036) | +0.023 (+0.004 to +0.042) | +0.009 (-0.012 to +0.031) | +0.031 (+0.010 to +0.051) |

| Owners of 20 years or more | 2018-10-01 | 2019-10-01 |
|---|---|---|
| Homes | 99,525 | 124,210 |
| Sold | 2,533 | 3,224 |

Read most by the last step: {'o': 0.228, 'sec_new_3y': 0.22, 'pc_rate_2y': 0.154, 'tenure': 0.146, 'own_months': 0.135, 'last_approved': 0.022, 'before_n': 0.014, 'own_approved': 0.013, 'own_n': 0.011, 'last_big': 0.011, 'own_refused': 0.008, 'last_new_home': 0.007}

Passes: no.
