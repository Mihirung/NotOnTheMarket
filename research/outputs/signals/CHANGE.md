# CHANGE: what changed at each house between two laser surveys

Homes in dense 5 km squares flown twice (survey_change.py), scored by the live model (fitted on sales to 2018) on 1 January of every year after the second flight that they were still owned, and what happened next: sold within twelve months, or sold six to eighteen months later (not yet listed on the day). A small second model starts from the live model's figure and may use its two figures, the years owned and the years since the flight; the same again with the changes, split by who was the owner at the time. Fitted on four fifths of the 1 km squares and scored on the fifth left out, in turn; ranges resample the 1 km squares.

**Verdict:** not shown to help the ranking: the ranges on the gain include zero, with trees and with a plain additive step

499,874 homes in 44 squares, 2,564,832 home-years, 87,877 sold within the year, 85,719 sold 6 to 18 months on. First flights mostly 2008.5 to 2015.9, second 2018.1 to 2021.2.

| Sellers in the best tenth, times random | Live model | Second step | With the changes | Gain | Plain additive step |
|---|---|---|---|---|---|
| Sold within the year | 2.062 | 2.147 | 2.150 | +0.003 (-0.004 to +0.011) | -0.003 (-0.013 to +0.006) |
| Sold 6 to 18 months on | 1.718 | 1.769 | 1.766 | -0.003 (-0.011 to +0.005) | -0.013 (-0.025 to -0.001) |

## Each change on its own, on top of the live model

Odds of selling 6 to 18 months on, against homes without the change; the model's figure, years owned, the year and roof size held still.

| Change | Every home | Same owner through both flights | Bought since | Home-years with it |
|---|---|---|---|---|
| Extension built (8 m² or more) | -11.5% (-14.6 to -8.3) | -20.9% (-24.5 to -16.8) | -0.7% (-12.9 to +14.4) | 119,046 |
| Roof raised or loft built out | -2.0% (-8.4 to +4.8) | -10.4% (-17.2 to -2.7) | +10.7% (-6.3 to +30.5) | 92,411 |
| New outbuilding | -0.6% (-6.1 to +5.0) | -4.6% (-13.8 to +5.1) | -0.8% (-20.5 to +21.5) | 45,585 |
| Something knocked down | +1.7% (-5.7 to +9.6) | -11.3% (-22.8 to +1.1) | +22.4% (-6.4 to +69.8) | 22,935 |
| Tree felled on its own ground | -4.8% (-9.1 to -0.3) | -6.5% (-12.4 to +0.5) | +12.6% (-7.0 to +34.7) | 52,052 |
| Trees grown up on its own ground | +0.2% (-2.2 to +2.8) | +3.0% (-0.5 to +7.4) | -4.0% (-10.9 to +5.2) | 229,214 |
| Trees felled close by | +3.8% (-0.2 to +7.5) | +4.9% (-0.0 to +11.0) | -5.9% (-15.5 to +6.9) | 109,516 |
| Building work close by | -3.1% (-5.3 to -1.0) | -2.5% (-5.0 to +0.2) | -9.2% (-14.2 to -3.9) | 828,856 |
| A new tall building close by | +2.2% (-1.6 to +5.9) | +1.2% (-3.3 to +5.9) | +0.1% (-10.9 to +11.8) | 141,838 |
| Demolition close by | +3.5% (+0.0 to +6.7) | +4.7% (+0.0 to +9.6) | +0.5% (-8.0 to +11.6) | 157,318 |
| Neighbours extending | -5.5% (-9.2 to -2.4) | -7.8% (-12.0 to -3.4) | -2.8% (-13.3 to +10.5) | 134,508 |
| Neighbours building into the roof | +5.2% (-1.0 to +12.0) | -0.1% (-6.1 to +7.4) | +3.5% (-7.5 to +13.4) | 108,889 |
| View lost | +0.5% (-1.4 to +2.4) | -1.5% (-4.1 to +0.9) | -5.4% (-9.6 to -0.6) | 568,105 |
| View gained | +2.0% (-1.1 to +4.9) | +2.1% (-2.3 to +6.3) | +1.6% (-9.4 to +14.0) | 126,277 |
| An open direction closed off | -1.1% (-3.4 to +1.2) | -3.4% (-6.5 to -0.2) | +0.1% (-7.2 to +8.1) | 246,688 |
| A closed direction opened up | -3.7% (-8.9 to +1.5) | -2.9% (-10.2 to +4.4) | -10.7% (-24.1 to +5.8) | 41,566 |
| Any change of its own | -4.4% (-7.5 to -1.2) | -12.7% (-16.4 to -9.0) | +5.4% (-3.6 to +16.3) | 273,124 |

## How long after

Odds of selling within the year for owners who were there through both flights, by years since the second flight.

| Change | Under 2 years | 2 to 4 | Over 4 |
|---|---|---|---|
| Extension built (8 m² or more) | -23.6% (-28.3 to -18.6) | -18.3% (-24.2 to -12.1) | -9.6% (-18.0 to +0.5) |
| Roof raised or loft built out | -15.3% (-22.8 to -6.7) | -4.8% (-15.8 to +6.8) | -5.1% (-14.6 to +3.5) |
| Tree felled on its own ground | -14.4% (-22.8 to -5.4) | -6.4% (-15.4 to +5.0) | +1.5% (-13.2 to +19.2) |
| View lost | -1.8% (-5.1 to +1.4) | +2.0% (-2.2 to +5.8) | -0.7% (-5.3 to +4.5) |
| View gained | -8.5% (-14.1 to -3.3) | +6.1% (-1.7 to +15.0) | +7.1% (-2.3 to +18.0) |
| Any change of its own | -15.0% (-19.1 to -10.7) | -9.0% (-14.5 to -3.0) | -5.4% (-12.1 to +1.1) |
