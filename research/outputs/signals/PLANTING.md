# Planting around a home, seen from space

Satellite pictures (ESA WorldCover 2021 Sentinel-2 composites, 10 m) give how green the ground near each home is in summer and winter, and how patchy.
They see greenness, not species. Script: `research/src/planting_test.py`. Results: `PLANTING_PRICE.json`, `PLANTING_LATE.json`. The earlier test against people's scores for photographs is in `FLORA.md`.

| Use | Without | With the home's own planting | With another home's planting, same postcode district |
|---|---|---|---|
| Match with how beautiful people found a place (107,913 rated photos) | 0.571 | 0.602 | no gain when measured 4 km away |
| Price: average miss, 400,000 sales in 10 km squares not seen before | 18.19% | 17.81% | 17.83% |
| Sale timing: best tenth against average, 2.6 million homes | 1.698 | 1.689 | 1.694 |

- **Price.** The gain of 0.37 points (range -0.02 to 0.98) is the area's, not the home's: a neighbour's planting does as well. So it is not in the price model.
- **Timing.** No gain (change -0.009, range -0.027 to 0.009). Not in the sale score.
- **Homes like these.** In the match already, where it helps a little (72.9% against 72.6%).
