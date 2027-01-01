# Homes like these: what makes two homes alike

The search takes one or more example homes and ranks homes by how much likelier each is to be the same kind of place than to be any home (probabilistic linear discriminant
analysis, `alike.py`, `alike_parts.py`, `alike_homes.py`). Nobody had labelled kinds of place, so the labels are street names: 1,444 names with at least 40 separate
places each (Marine Parade, Market Place, The Green), 138,180 streets. What homes on streets of one name share, wherever they are, is what counts as alike.

Left out on purpose: price and everything that stands in for it (price per square metre, council tax band, income, deprivation, tenure and cars), as the user asked; ethnicity and religion; the
beauty score, whose ratings have an unsettled licence.

Tested on names and 100 km squares it had not seen, postcode averages, real ones against homes at random:

| Examples given | Real one ranks above a random home | Real ones in the top 1% | In the top 10% |
|---|---|---|---|
| 1 | 68% | 3.5% | 25% |
| 3 | 73% | 4.9% | 31% |
| 6 | 75% | 5.9% | 35% |

With every fact weighing the same it is 66% at three examples, so the learning matters. Removing one family at a time (three examples, 72.9% with all): grain of streets and buildings 71.2%, scene 72.6%,
planting 72.6%, feel 72.8%.

## Kinds of place a person would pick by hand

Five sets of streets chosen by hand, none used to teach the model (`alike_human.py`). Given one or three of a set, how high do the others come among 49,000 homes drawn at random from the whole country?

| Set | One example: typical place comes in the top | In the top 1% | Three examples: in the top | In the top 1% |
|---|---|---|---|---|
| Canal and dockside flats (6 streets) | 0.5% | 79% | 0.1% | 99% |
| Fishing harbours (11) | 0.3% | 75% | 0.1% | 84% |
| Georgian terraces (16) | 0.8% | 61% | 0.5% | 68% |
| Stone villages (10) | 2.2% | 39% | 0.7% | 56% |
| Garden city and arts and crafts (11) | 32% | 10% | 12% | 20% |

Before building age, listing and conservation areas were made a part of their own, Georgian terraces were at 44% and stone villages at 26% in the top 1% from one example. The weight of that part (1.6) was chosen on these same sets,
so their figures flatter a little. Garden suburbs are the clear weakness: nothing we hold describes architectural style.

The page uses five parts a person can weigh (view, setting, period, house, climate), home by home, cut to 29 numbers of six bits. It looks through the closest groups of homes first: on 80 homes drawn at random it
found 99% of the true best twelve in the first pass and all of them by the end. Leave-one-out on the four places the user knows, among 197,055 homes at random: Fort House top 0.02%, a house in Restronguet 0.01%,
Trelissick 0.25%, Cotehele 1.05%. Three of the four are within ten miles of each other, so climate helps.
