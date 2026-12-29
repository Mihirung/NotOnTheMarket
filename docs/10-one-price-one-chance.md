# One price, one chance

A card names one price. The chance we show for a home has to be the chance that its owner sells at that price, in the
time the offer stays open, or the replies will never match the forecast. This is how the two are tied together, what is
tested, and what only real offers can settle. The formula is in `research/src/offer_curve.py`; the homes map and the main
site hold the same one.

## What is tested, and what is not

| Part | Where it comes from | Tested? |
|---|---|---|
| The chance at the predicted price, within a year | The live model: a sale completing 6 to 18 months after the scoring day, so agreed in roughly the first 12 | Yes, on past sales |
| The predicted price | `price_model.py` | Yes, on homes that went on to sell |
| The chance within one, three, six or eighteen months | Spread evenly from the yearly chance | An assumption |
| How much a higher price lifts it | LIFT = 6.5: each extra 5% raises the odds by about two fifths | No. A judgement, 4 to 10 plausible |

| Offer, against the predicted price | 0% | +5% | +10% | +20% |
|---|---|---|---|---|
| Average home, within a year | 3.6% | 5.0% | 6.7% | 12.2% |
| The same if LIFT were 4, or 10 | 3.6% | 4.4% to 5.9% | 5.3% to 9.3% | 7.8% to 21.8% |

**Why the records cannot settle it.** They hold the prices owners took and never the ones they refused. Across 1,968
postcode districts, sales did not rise where prices rose faster (1997 to 2025), but that says little about one owner
offered more than the going rate, whose next home costs no more than before. The only outside figure found is second hand:
owners who named a price on Zillow's old "Make Me Move" asked about 17% over its estimate.

## The national level moves with the market

The live model, scored on six past days it had never seen, against the sales that completed six to eighteen months later
(`chance_days.py`):

| Scored on | We said | Sold | Sold / said | What the market did next |
|---|---|---|---|---|
| 1 October 2019 | 3.62% | 3.80% | 1.05 | The first lockdown, then a rush |
| 1 October 2020 | 3.61% | 4.37% | 1.21 | The stamp duty holiday |
| 1 October 2021 | 4.18% | 3.71% | 0.89 | Cooling |
| 1 October 2022 | 3.87% | 2.89% | 0.75 | Mortgage rates jumped that week |
| 1 October 2023 | 3.48% | 3.65% | 1.05 | |
| 1 October 2024 | 3.30% | 3.29% | 1.00 | |

The model reads the sales already made, so it cannot see a turn coming. In a typical year the total is out by about a tenth;
at a turn, by a fifth to a quarter, everywhere alike. Who is likelier than whom holds up; how many in all is only as steady as
the market. A campaign forecast should be read with that in mind, and the first replies put it right.

## Is the chance right for each kind of home?

Checked on 2017 to 2024, with each year's overall level set aside (`CHANCE_CHECK.md`, `CHANCE_DAYS.md`):

- **By value and type of home:** in any one year a group can be 10 to 20% off, but the lean comes and goes with the market.
  Dear homes sold more than we said in 2019, less in 2017, 2018 and 2024. Corrections learned from earlier years made later
  years no better, so none is used.
- **The very highest chances:** homes given 20 to 30% sold 16.5% of the time. This one recurs, so chances above 10% are now
  eased (`CHANCE_TAIL.md`): 20% becomes about 15%, 30% about 20%. About 53,000 of 15.8 million homes are touched, a little at
  10%, more above.

## How real offers would settle it

Each card in a first mailing gets one of three prices at random: the predicted price, 10% over, 20% over. The replies
give LIFT, and also show whether the chance at the predicted price holds for cards at all. `offer_curve.py fit` does the
sum; on made-up replies it finds the slope it was given. To pin LIFT to within 2.5 either way:

| Homes mailed | Offer open | If 30% take the card in | If 10% do |
|---|---|---|---|
| 10% chance or more | 3 months | 7,250 cards | 21,250 cards |
| 6% chance or more | 3 months | 11,500 cards | 34,500 cards |
| 10% chance or more | 1 month | 20,750 cards | 61,750 cards |

Each needs 130 to 150 owners to say yes. No card has been sent, and none will be until that is decided separately.

**A yes says something about the price too.** Our estimate misses by about 11% either way, and owners know their homes. The
ones who accept are more often those we overvalued, by about 8% on average. So the price on a card is subject to a visit,
and a buyer should expect some to come down.

## Two guesses in the campaign forecast

Of the owners who would say yes in time, one in ten sees the card, believes it and answers; three talk to us for each one
who says yes. Both numbers are guesses, marked as such on the page, and the first mailing measures them.
