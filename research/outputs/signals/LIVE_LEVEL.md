# The live score's level: why expected sellers rose 5.9% in a week, and the fix

The refresh of 30 November 2026 put expected sellers at 582,102, against 549,659 on 26 November. The model,
the code and the notices were unchanged. The cause was the Land Registry's backlog of new-build sales.

## What it was not

Scores below are the deployed late model's mean figure on a random 1.5 million owned homes (first step only).

| Test | Mean p |
|---|---|
| November file, scored on 1 November (as the 30 November refresh) | 0.03654 |
| November file cut to September, scored on 1 October | 0.03654 |
| November file, the newest months not counted up | 0.02743 |
| November file cut to September, thinned area by area to how registered it was a month before, scored on 1 October (last week rebuilt) | 0.03432 |

The rebuilt last week reproduces the drop (0.0343 against the real 0.0348). Moving the scoring day on the same
data changes nothing, and counting up the part-registered months matters a great deal (a quarter of the level).

## The cause: new builds

New-build sales reach the register up to a year late. In the November file new builds from December 2025 on
stand at 0 to 4% of the same months a year before (January 26%), while resales are near complete beyond six
months. Two features read new builds directly (a district's new-build share over two years, and its sales this
year against last), and as the gap grows by a month with each file the model's reading of them moves.

With new builds from October 2025 on dropped from both days, the two scoring days read alike:

| Scored on | As the site scored it | New builds from October 2025 dropped | The fix |
|---|---|---|---|
| 1 October 2026 (last week rebuilt) | 0.03432 | 0.03460 | 0.03641 |
| 1 November 2026 | 0.03654 | 0.03466 | 0.03636 |

## The fix, tested on a day whose outcome is known

1 October 2024, the held-out tenth of homes, the late model. Sales hidden as the November 2026 file hides its
own: resales at each postcode area's registered share for that age of month, new builds by their share by age
(about 98% hidden for ten months). Level is mean p against the share that sold six to eighteen months after;
ranking is sellers in the best tenth of each district, times random (95% range).

| Counting | Level | London | Elsewhere | Ranking |
|---|---|---|---|---|
| Every sale known | 1.004 | 1.179 | 0.993 | 1.736 (1.703 to 1.768) |
| Hidden, counted up by one national share per month (the site until now) | 0.891 | 1.084 | 0.879 | 1.693 (1.659 to 1.725) |
| Hidden, one share per postcode area and month | 0.891 | 1.088 | 0.879 | 1.694 (1.661 to 1.727) |
| Hidden, shares worked out on resales | 0.874 | 1.066 | 0.862 | 1.682 (1.648 to 1.714) |
| Hidden, shares on resales, newest year's new builds taken as the year before's (the fix) | 1.006 | 1.159 | 0.997 | 1.689 (1.661 to 1.719) |

With sales hidden at random rather than as they really go missing, the national counting-up was within 1.6% of
the truth, which is why the earlier check (LIVE_CHECK.md) did not catch this.

The fix restores the level and keeps the ranking. Area-by-area shares made no difference and are not used
(panel2 can still take them). The live run now works out the registered shares on resales from the sale table
itself, and while the newest year holds under half the year before's new builds nationally, the panel takes
each place's newest-year new builds as the year before's (panel2 `fill_new`).

Scripts: research/src/live_level_days.py (the two scoring days; --cut, --mimic, --drop-new-from, --resale,
--fill) and research/src/live_level_backtest.py (the backtest; --hide real --weights nat|area|resale --fill),
each run from the repository root, one at a time (about 9 GB each). The fix is in panel2.py, live_sales.py and
export_site_v5.py.
