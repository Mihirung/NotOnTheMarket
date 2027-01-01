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

The page uses four parts a person can weigh (view, setting, house, climate), home by home, cut to 25 numbers of six bits. Leave-one-out on the four places the user knows, among 197,055 homes at random:
Fort House top 0.02%, a house in Restronguet 0.01%, Trelissick 0.5%, Cotehele 1.6%. Three of the four are within ten miles of each other, so climate helps; without it they are 0.04%, 0.10%, 0.8% and 2.6%.
