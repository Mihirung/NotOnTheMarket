# Travel times

The search starts from the places someone has to reach. Until December 2026 the minutes came from a formula: straight-line
distance, a few assumed speeds, and one speed for every train. It put Bath Spa 2h 55m from Paddington and Gosport 7 minutes from
Portsmouth. The user asked whether the times were done properly. They were not. This is what replaced them.

## Driving

- **Roads:** OS Open Roads, every road in England, Wales and the Scottish border: 3.8 million links and 3.2 million junctions. The ten car ferries that
  matter are added by hand, with our own estimate of the crossing and the wait.
- **Speeds:** learnt, not assumed. The Department for Transport published the 2015 morning-peak time by car from each of 32,844
  neighbourhoods to 79 stations. Six rounds of finding the quickest routes and adjusting the speed of 21 kinds of road make our
  times match. The official times add 5 minutes for parking; ours leave it out, so they compare with a map app's drive time.
- **In the page:** the network is shrunk to 172,000 junctions with every journey time between them unchanged (checked against
  the full network: no difference), 1.3 MB. From any place, the page finds the time to every sector in about 30 milliseconds.

| 22,480 journeys to stations and from neighbourhoods kept out of the learning | Typical miss | Within 20% |
|---|---|---|
| The old formula | 8.9 min (13%) | 71% |
| Real roads, learnt speeds | 3.6 min (5%) | 98% |

## Public transport

- **Buses, trams, tube:** one Tuesday in term time from the Bus Open Data Service: 136,000 services and 4.7 million hops
  between stops. The planner finds the quickest journey arriving between 7 and 10 in the morning, by the government's own rules: 5 minutes to
  catch the first service and 5 for each change, walks up to 2 km.
- **Trains, for now:** worked out from the same official statistics. Taking the walk off the time from the homes near a station
  leaves the train time to each of 79 large stations, and those pin down the time between any two stations. On stations kept
  back the typical miss is 6 minutes, against 18 for the old rule (12 where a station has no official times, as in Wales).
  These are 2015 trains: Bath to Paddington comes out at 101 minutes, and today's are quicker.
- **Trains, next:** the national timetable, once we hold it. `transit_load.py rail` puts it in the same form as the buses.

| 1,329 journeys to 23 city centres, not used to make anything | Typical miss | Within 20% |
|---|---|---|
| The old formula | 6.6 min (20%) | 50% |
| Timetables | 5.1 min (15%) | 62% |

The gain is largest where it matters: at 10 to 15 km the formula missed by 20 minutes and the timetables miss by 9. The official
times are from 2015 and our timetables from 2027, so some of what is left is real change in the services.

## What to know when using them

- A time is the average of three points in a postcode sector, each standing for a third of its homes. It is not the home's own.
- Walking is the straight line plus 30%, at 4.8 km an hour: a river without a bridge can still fool it.
- Driving is the morning rush hour, so it is longer than a map app shows at a quiet time.

## The place names

"Bath" used to find Bathgate, in Scotland, and "Chester" found Chesterfield, because the list held stations and councils but not towns. It
now holds 37,000 cities, towns and villages from OS Open Names, in Welsh and English, the largest first.

Data: OS Open Roads and OS Open Names (Crown copyright and database right), Bus Open Data Service and Journey Time Statistics,
all under the Open Government Licence.
