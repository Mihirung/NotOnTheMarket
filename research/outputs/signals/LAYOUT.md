# The building itself: outline, age, rooms and layout

Question: can a home's layout, as a graph of rooms joined by doors and stairs, be worked out from outside facts, and does it help find homes like one you love?

## Training examples
- We hold no agents' floor plan pictures. They belong to the agents, so none were taken.
- **Swiss Dwellings v3** (CC BY 4.0): real plans with doors, 39,110 flats. Used to learn whether outside facts give away which rooms join. They get 64.5% of links right, against 58% by chance and 63% from the number of rooms alone.
- **Agents' own words** for 651 English houses, 147 read in full: which rooms there are and, for 360 homes, 954 links between rooms. Counts and rates only are kept here.
- **About 200 typical English homes with plans** (CABE Dwelling Size Study, Open Government Licence) are public but the archive holding them asks for a person, so the user has to download them.

## What outside facts say about the rooms (houses only, agents held out; 0.5 is a guess)
| | Map outline and laser survey | plus energy certificate | plus infrared and colour from space |
|---|---|---|---|
| En suite | .790 | .815 | .803 |
| Third floor | .652 | .699 | .650 |
| Separate WC | .700 | .721 | .734 |
| Utility room | .682 | .731 | .721 |
| Conservatory | .688 | .680 | .686 |
| Open kitchen | .638 | .659 | .635 |
| Two living rooms | .599 | .629 | .612 |
| Study | .535 | .562 | .587 |
| Dining room | .491 | .497 | .442 |

- **Infrared from space adds nothing dependable.** One dot covers 10 to 20 m, about a whole house.
- **Height** helps mainly with top floors (.518 without it, .652 with it). It was already measured for every home.
- **Windows** are not in any file we hold. Since 15 June 2025 assessors measure every window and which way it faces; whether the public service gives that out is not confirmed.

## Does it help "homes like these"?
A sixth part, "House": outline, height, type, age, floor area and the chance of each kind of room, five numbers, at half weight. On 959 street names never seen, three examples given:

| | Without | With |
|---|---|---|
| Real match beats a random home | 67.0% | 67.3% |
| Real match in the top 1% | 4.19% | 4.28% |

Small but steady (ten times its error). The guessed rooms give about a sixth of the gain. At full weight it starts to push out better matches, so the page starts it on "less". Hand-picked kinds of place: no meaningful change.

Scripts: `layout_words.py`, `layout_swiss.py`, `layout_english.py`, `building.py`, `alike_building.py`. Results: `LAYOUT_*.json`, `ALIKE_BUILDING_*.json`.
