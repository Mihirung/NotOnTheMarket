# Do our measures follow what people find beautiful?

User's question, 1 January 2027: homes that were "alike" on paper felt nothing like each other. Which measures describe what people feel?

**Ratings:** ScenicOrNot, scores from 1 to 10 by the public for one photo in most square kilometres of Great Britain. 53,487 photos in England and Wales have homes
within 150 m; each is set against the measures of its (up to five) nearest homes. Judged on 50 km squares the fit has not seen. `research/src/scenic_check.py`, `scenic_extra.py`.

**Licence, not settled:** the site's own page says Open Database Licence, a 2009 mySociety page says non-commercial. Research only until that is settled. Not used in the score or on the site.

## Result

| Measures used | Correlation with people's scores | Share of the most possible |
|---|---|---|
| How crowded: addresses within 300 m and 1 km | 0.349 | 41% |
| and the views we already hold | 0.427 | 50% |
| and setting: relief, hill behind, trees, roofs, ground built on | 0.443 | 51% |
| and shape: land beyond water, separate shores, framing, layers | 0.446 | 52% |
| and light: sun, cloud, open sky, water on how many sides | 0.446 | 52% |

People disagree with each other, so the most any measure could reach is 0.86. Shape adds +0.003 (+0.002 to +0.005) overall, and +0.009 (+0.001 to +0.016) on the 8,305 photos with
water in sight. Light adds +0.001 (-0.001 to +0.002): no sign of it. Places in our top tenth scored 4.46 on average, in our bottom tenth 2.38; 3.9% against 0.1% scored 7 or more.

## Which measures, among places equally crowded

Up: hilly ground (0.16), hill behind (0.14), trees at eye level (0.10), land rising beyond the water (0.10), water in view (0.09), land across the water 0.8 to 8 km off (0.07), separate stretches of far shore (0.07).
Nothing: standing above the ground in front (0.00), bare open sea (-0.01), share of water within 3 km (-0.01).
Down: roofs at eye level (-0.11), wide open skyline (-0.10), ground built on (-0.10), very long sight-lines (-0.05).

With water in sight: ground built on -0.30, land rising beyond the water +0.23, land across it +0.20, separate shores +0.19, relief +0.18, framing +0.16; bare open sea only +0.05.

## Light, with the view and setting held the same

| | On its own | View held the same (95% range) |
|---|---|---|
| Sun through the year | 0.03 | 0.00 (-0.02 to +0.02) |
| Cloud | 0.09 | 0.00 (-0.02 to +0.02) |
| Open sky | 0.00 | +0.02 (+0.01 to +0.03) |
| Water within 3 km | 0.01 | +0.01 (0.00 to +0.02) |
| Water on how many sides | 0.02 | +0.02 (0.00 to +0.03) |

These are averages for the place. They cannot see the light on the day of the photo, colour, or how clear the air was.

## Limits

The score is for a photo near the home, not the view from it, and the photo may face another way: links are weaker here than they would be from the window. Ratings date from 2015 or before.
"Commanding" is tested in SCENIC_CAMERA.md, from where the camera stood and which way it faced (this page first said, wrongly, that it could not be). Scenery is not price and not sale timing: both still to be tested.
