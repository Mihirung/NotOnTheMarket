# Planning applications: what they tell us

2,676,239 applications in 75 council areas fetched in full (2003 to 2019), 42% joined to a home with a sale record. Sale chances are like for like (kind of
home, years owned, price band, year); ranges are 95%.

## Ranking: not used

On homes not yet listed (screen_planning.py), the planning columns add +0.015 lift (-0.012 to +0.042). On all sellers over 2015 to 2019 a small model on top of the national
score loses -0.018 (-0.023 to -0.012). The model already reads most of what planning says.

## When owners sell

| After the latest application | Home-years | Chance of a sale |
|---|---|---|
| approved last year | 329,163 | 0.75x |
| approved two or three years ago | 620,074 | 0.81x |
| still undecided | 64,920 | 0.91x |
| refused last year | 48,333 | 1.09x |
| withdrawn last year | 21,938 | 1.24x |
| any application last year | 373,303 | 1.01x |

Years from the first approval (0 is the year it was lodged): -3: 1.23x, -2: 1.27x, -1: 1.96x, 0: 1.99x, 1: 0.80x, 2: 0.77x, 3: 0.84x, 4: 0.93x, 5: 0.96x, 6: 0.97x.
The peak around year 0 is new owners applying soon after buying, not a forecast. After approval owners
stay: the chance of a sale is about 20% lower for three years, then recovers.

## By job (three years after approval) and what it adds

| Job | Chance of a sale | Approved | Extra price growth against neighbours | Repeat sales | Typical first price |
|---|---|---|---|---|---|
| Two-storey extension | 0.75x | 83% of 368,537 | +18.1% (17.7 to 18.6) | 25,820 | £190,000 |
| Demolition | 1.26x | 80% of 22,582 | +16.0% (11.2 to 22.6) | 265 | £246,000 |
| Loft conversion | 0.89x | 84% of 189,002 | +15.6% (15.1 to 16.1) | 12,375 | £242,000 |
| Extension (unspecified) | 0.76x | 90% of 104,876 | +13.2% (12.2 to 14.2) | 3,557 | £195,000 |
| Basement | 0.75x | 84% of 23,172 | +11.6% (8.5 to 15.2) | 493 | £425,000 |
| Side extension | 0.74x | 92% of 70,945 | +10.9% (10.3 to 11.4) | 4,843 | £200,000 |
| Outbuilding | 0.79x | 86% of 190,766 | +9.0% (8.5 to 9.7) | 7,245 | £210,000 |
| Alterations | 0.97x | 91% of 38,179 | +8.8% (6.7 to 11.4) | 686 | £235,000 |
| Rear extension | 0.74x | 92% of 492,484 | +8.7% (8.5 to 9.0) | 38,700 | £185,000 |
| Listed building consent | 0.86x | 93% of 21,344 | +8.5% (6.2 to 12.4) | 265 | £217,000 |
| Front (porch, bay) | 0.77x | 92% of 62,167 | +8.2% (7.4 to 8.8) | 3,912 | £185,000 |
| New home on the plot | 1.33x | 68% of 127,835 | +8.2% (5.9 to 10.1) | 2,147 | £230,000 |
| Other | 0.91x | 87% of 303,876 | +7.8% (6.8 to 8.8) | 4,063 | £204,000 |
| Fences, walls, gates | 1.05x | 81% of 108,401 | +6.4% (5.6 to 7.3) | 3,437 | £195,000 |
| Windows and doors | 0.95x | 91% of 123,123 | +6.0% (5.1 to 7.0) | 2,624 | £215,000 |
| Change of use | 0.82x | 84% of 77,733 | +5.8% (3.8 to 7.6) | 981 | £145,000 |
| Commercial | 0.54x | 88% of 76,991 | +5.8% (0.1 to 10.2) | 273 | £130,000 |
| Garage | 0.92x | 90% of 24,489 | +3.3% (2.5 to 4.1) | 2,293 | £215,000 |
| Lawful development certificate | 0.95x | 83% of 34,707 | +3.2% (1.7 to 4.8) | 489 | £204,000 |
| Trees | 0.96x | 95% of 11,448 | +3.1% (1.8 to 4.9) | 286 | £302,000 |
| Conversion to flats | 0.78x | 74% of 15,440 | -1.5% (-7.0 to 3.5) | 277 | £150,000 |

Extra growth is the sale price after the job against the same years' growth at neighbouring homes
with no application; it is before building costs.

## Approval: 86.4% of 2,488,931 decided applications

A model of the job, where the home stands, its type and garden, the council and the year predicts approval with AUC 0.70.
By council the share approved runs from Southend 72%, Brighton 74%, Barnet 77% to Warrington 96%, Somerset 97%, North Yorkshire 99% (councils record outcomes differently, so the top of the range is partly bookkeeping).
