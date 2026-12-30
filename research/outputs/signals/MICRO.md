# MICRO: small things the laser survey sees about a house

Homes in twelve 5 km squares owned on 1 January 2023, scored that day by the live model (fitted on sales to 2018), and their sales from then to June 2026. The surveys (micro_survey.py) were flown before 2023. A small second model starts from the live model's figure and may use its two figures and the years owned; the same again with the survey's columns. Fitted on four fifths of the 1 km squares and scored on the fifth left out, in turn; ranges resample the 1 km squares.

**Verdict:** not shown to help: the range on the gain includes zero, with trees and with a plain additive step

Homes: 171,145, of which 19,794 sold. Squares: NZ3555, SD6525, SE1530, SJ3590, SK3085, SP0085, ST6070, SU4010, SX4555, TA1030, TG2005, TL0520.

| Sellers in the best tenth, times random | Live model | Second step | With the survey | Gain |
|---|---|---|---|---|
| Sold by June 2026 | 1.591 | 1.583 | 1.601 | +0.018 (-0.011 to +0.043) |
| Sold July 2023 to June 2026 | 1.524 | 1.522 | 1.534 | +0.012 (-0.018 to +0.039) |

With a plain additive step in place of the trees: 1.582 without the survey, 1.562 with it, -0.019 (-0.049 to +0.007).

## Each on its own, on top of the live model

Change in the odds of selling per standard step up, the model's figure and years owned held still.

| What the survey sees | Odds of selling | Same direction |
|---|---|---|
| Roof area | -5.0% (-6.8 to -3.0) | 9 of 12 squares |
| Sloping garden | +3.6% (+1.8 to +5.6) | 9 of 12 squares |
| Height | +3.3% (+1.3 to +5.1) | 8 of 12 squares |
| Single-storey share: extensions, garages | -3.2% (-4.7 to -1.5) | 8 of 12 squares |
| Plain two-way roof | +3.1% (+1.2 to +5.2) | 10 of 12 squares |
| Ground of its own | -3.0% (-5.3 to -0.7) | 8 of 12 squares |
| Set back from the road | -2.9% (-5.2 to -0.8) | 7 of 12 squares |
| Steps, walls and terraces | +2.6% (+0.9 to +4.5) | 9 of 12 squares |
| Tree taller than the roof | -2.5% (-4.3 to -0.9) | 9 of 12 squares |
| Bushes, hedges and cars | +2.3% (+0.7 to +4.2) | 10 of 12 squares |
| Square-on roof | +2.2% (+0.8 to +3.9) | 9 of 12 squares |
| Sheds and outbuildings not on the map | -2.1% (-3.7 to -0.4) | 6 of 12 squares |
| Bigger than the neighbours | -2.0% (-3.5 to -0.6) | 10 of 12 squares |
| Clear lawn or paving | -1.8% (-3.7 to +0.2) | 5 of 12 squares |
| Roof rises and falls | -1.7% (-3.3 to -0.2) | 8 of 12 squares |
| Tallest tree | -1.7% (-3.4 to +0.0) | 9 of 12 squares |
| More cluttered than the neighbours | +1.5% (+0.0 to +2.9) | 8 of 12 squares |
| Clutter on the ground | +1.3% (-0.5 to +3.3) | 7 of 12 squares |
| Cars in sight | -1.3% (-3.0 to +0.5) | 5 of 12 squares |
| Taller than the neighbours | +1.1% (-0.4 to +2.7) | 7 of 12 squares |
| Trees in the neighbourhood | -1.0% (-3.0 to +0.9) | 8 of 12 squares |
| More extended than the neighbours | -1.0% (-2.5 to +0.5) | 7 of 12 squares |
| More trees than the neighbours | +1.0% (-0.4 to +2.4) | 7 of 12 squares |
| More bushes than the neighbours | +1.0% (-0.5 to +2.6) | 7 of 12 squares |
| Tree cover | -0.9% (-2.5 to +0.7) | 8 of 12 squares |
| Clearer than the neighbours | -0.9% (-2.3 to +0.6) | 9 of 12 squares |
| Vans, caravans or boats | -0.8% (-2.4 to +0.6) | 6 of 12 squares |
| Flat-roof share | +0.7% (-0.9 to +2.4) | 5 of 12 squares |
| More ground than the neighbours | +0.5% (-1.1 to +1.9) | 8 of 12 squares |
| Height above the road | +0.4% (-1.4 to +2.0) | 5 of 12 squares |
| Roof clutter: chimneys, dormers | -0.3% (-2.0 to +1.3) | 8 of 12 squares |
| Barer than the neighbourhood | -0.3% (-1.6 to +1.3) | 6 of 12 squares |
| More sheds than the neighbours | +0.1% (-1.4 to +1.7) | 6 of 12 squares |
| Roof facing south | -0.0% (-1.7 to +1.8) | 7 of 12 squares |
