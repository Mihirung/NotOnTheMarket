# Do beauty and the feel of a view predict when a home sells, or its price?

Asked by the user on 1 January 2027, after the Fort House matches felt wrong. Measures: a beauty score learnt from people's ratings of photos, command, shape of the
view, and what fills it (`view_feel.py`, `feel_national.py`).

## When a home sells: no help
2,591,431 home-years, 2017 and 2018, each year scored by a model fitted on the other. Sellers are homes that sold 6 to 18 months after the scoring day (100,771).
The figure is how many times more sellers the top tenth of each local list holds than a random tenth.

| Added to the live model | Times average | Change | 95% range |
|---|---|---|---|
| Nothing | 1.702 | | |
| Beauty score | 1.697 | -0.005 | -0.026 to +0.016 |
| Command (high seat, clear ahead, backed behind) | 1.691 | -0.012 | -0.025 to +0.002 |
| Shape of the view | 1.683 | -0.019 | -0.043 to +0.005 |
| What fills the view | 1.695 | -0.007 | -0.020 to +0.005 |
| All of them, with crowding | 1.680 | -0.022 | -0.040 to -0.005 |

None helps. Adding everything makes the ranking slightly worse. No group of owners, by years owned, shows a gain either (`FEEL_LATE.json`). They stay out of the sale score.

This fits what the older view measures showed: a lovely view changes what a home is worth, not when its owner moves.

## Price
4,695,116 sales, 2015 to 2025, compared with others in the same postcode sector. Type, year, floor area, garden and storeys are held level. Each figure is the
difference in price for one typical step (one standard deviation) up in the measure.

| Measure | Size held | And crowding | And our older view measures (95% range) |
|---|---|---|---|
| Share of the view that is water | +2.9% | +2.6% | +1.7% (+1.5 to +1.9) |
| How far you look down on the land | +1.3% | +1.4% | +1.4% (+1.2 to +1.4) |
| Distance to land across the water | +2.7% | +2.4% | +1.2% (+1.0 to +1.4) |
| Ground built on within 250 m | -2.7% | -0.1% | +0.8% (+0.7 to +1.0) |
| Open sea in view | +2.0% | +1.7% | +0.8% (+0.6 to +0.9) |
| Width of view with land across the water, 0.8 to 8 km off | +2.1% | +1.8% | +0.8% (+0.6 to +0.9) |
| Buildings in view | -2.8% | -0.4% | +0.7% (+0.6 to +0.9) |
| Beauty score | +4.6% | +1.7% | -0.1% (-0.3 to +0.0) |

- **Beauty is worth money, but we already had it.** One step up in beauty goes with +4.6% on price. Almost all of that is fewer neighbours and the views we already measured: with both held, nothing is left.
- Only the top tenth for beauty within a sector stands out: +2.2% against the middle. Below that, beauty makes little difference.
- **On areas the model had not seen** (600,000 sales, whole 10 km squares held out), adding every measure cuts the average miss from 0.2205 to 0.2194 in log price, 0.5% smaller
  (95% range 0.3% to 0.8%). Beauty alone does not help.
- This model does not know a home's own last sale price. The live price model does, so the gain there should be smaller still. That has not been tested.

**What was done (Claude's call, open to change):** nothing here goes into the sale score or the live price. The measures taken from the survey and maps (command, water, shape, crowding) can be used as search filters. The
beauty score cannot until its licence is settled.
