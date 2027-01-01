# Planting seen from space, and how beautiful people find a place

The idea is the user's (1 January 2027): some places are loved for their woods and gardens, which the view measures could not see.

**Result: it helps, clearly.** On 107,913 rated photos whose camera position and direction are known, with whole 50 km squares held out:

| What the model knows | Match with people's scores (correlation) |
|---|---|
| Crowding, land, water, buildings, mapped woods | 0.571 |
| The same, plus planting from space | **0.602** |
| The same, plus planting measured 4 km away (a check on luck) | 0.571 |
| Plus planting around the camera only | 0.597 |
| Plus planting ahead of the camera only | 0.595 |
| Plus winter green only | 0.585 |
| Planting alone | 0.542 |

The gain is +0.031 (95% range 0.027 to 0.036, drawing whole 50 km squares).

## What it measures
For every 10 m of ground, how green it is at its greenest, typically, and at its barest in 2021, from a year of satellite pictures. Averages and variety within 60 m,
250 m and 1 km, and in three steps ahead of the camera (`research/src/flora.py`).

Among places equally crowded, people score higher where the ground close by gets very green in summer (+0.25 ahead of the camera, +0.23 around it) and stays green
in winter (+0.17), and lower where green and bare patches are mixed close by (-0.26), which is mostly hard surfaces, buildings and worked ground.

## Did it fix the places that prompted it?
Each place was scored looking in twelve directions, keeping its best, against 3,000 homes drawn at random from England and Wales.

| Place | Before planting | With planting |
|---|---|---|
| Trelissick | top 0.4% | top 0.1% |
| Cotehele | top 0.4% | top 0.7% |

Planting helps Trelissick and does not help Cotehele. At this level a place is only ten to twenty homes from the top of 3,000, so small moves mean little. The larger point:
measured from the right building, both were already in the top 1% for beauty. The Fort House search missed them because it asked for wide water and a high seat, not for beauty.

## Limits
- It sees greenness, not species: it cannot tell a camellia from a laurel, or good grass from good garden.
- Part of the gain is likely to be hard surfaces and bare ground that the maps miss, rather than planting as such.
- It is tested on how people rate photos. It has not yet been tested on prices or on when homes sell.
- The ratings' licence is unsettled (one page says Open Database Licence, another says non-commercial), so this stays research: not in the score, the site or a mailing.

Satellite set: (c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium, CC BY 4.0. Commercial use is allowed.
Numbers: `FLORA.json`. Code: `flora.py`, `flora_test.py`.
