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
Being rerun: the first run was stopped for lack of memory. Results will go here.

The ratings' licence is unsettled, so the beauty score is research only.
