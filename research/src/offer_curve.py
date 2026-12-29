"""The chance that an owner sells at a given price: what goes on the card and what we expect back, from one formula.

    odds of selling within a year at price P  =  odds at the predicted price  x  exp(LIFT x (P / predicted - 1))
    chance within x months                    =  1 - (1 - chance within a year) ^ (x / 12)

The chance at the predicted price is the model's own and is tested (export_site_v5.py live). LIFT is not. The sale records
show the prices owners took, never the ones they refused, so nothing we hold can measure it. What we know:

  - Homes do not sell more often where prices rise faster than elsewhere: 1997 to 2025, a 1% faster rise over a year went
    with 0.3% fewer sales in that year. That is no guide to one owner offered more than the going rate, since after a
    general rise the next home costs more too. It does say that price alone moves few people.
  - Owners who named a price on Zillow's "Make Me Move" asked about 17% over its estimate on average (a company figure
    reported second hand, for owners keen enough to name one). LIFT = 6.5 puts one average owner in ten at or below +17%.

So 6.5 is a judgement, with 4 to 10 as plausible: see `table`. Cards settle it. Each card in the first mailing gets one of
several prices at random; `plan` says how many are needed, and `fit` turns the replies into LIFT and into a correction to
the starting chance, which also shows whether the model's chance at the predicted price holds for cards at all.

What a yes tells us about the price: our estimate misses by about 11% either way (one standard deviation), and owners know
their home. The ones who say yes are more often those we have overvalued, by about LIFT x 0.11^2, or 8%. So the price on a
card is subject to a visit, and the buyer should expect some of them to come down.

    python research/src/offer_curve.py table
    python research/src/offer_curve.py plan
    python research/src/offer_curve.py fit replies.csv     one row a card: chance (within a year at the predicted price, 0 to 1),
                                                           over (price / predicted - 1), months (the offer stood open), yes (0 or 1)

web/homes.html and web/template_v5.html hold the same formula and the same LIFT. The main site also turns the chance into replies:
of the owners who would say yes in time, one in ten sees the card, believes it and answers (ANSWER), and three talk to us for each
one who says yes (TALKS). Both are guesses. `fit` measures the first as its correction to the starting chance.
"""
import sys

import numpy as np

LIFT, LOW, HIGH = 6.5, 4.0, 10.0
MISS = .11


def chance(p, over, months=12, lift=LIFT, shift=0.):
    o = p / (1 - p) * np.exp(lift * np.asarray(over) + shift); return 1 - (1 - o / (1 + o)) ** (np.asarray(months) / 12)


def slope_error(n, p, prices, months, lift=LIFT):
    """The standard error of LIFT after n cards spread evenly over the prices, with the starting chance fitted too."""
    x = np.asarray(prices, float); e = 1e-4; q = chance(p, x, months, lift); d = np.column_stack([(chance(p, x, months, lift, e) - q) / e, (chance(p, x, months, lift + e) - q) / e])
    info = n / len(x) * (d / (q * (1 - q))[:, None]).T @ d; return float(np.sqrt(np.linalg.inv(info)[1, 1]))


def table():
    for name, p in (("average home", .0364), ("map's top quarter starts", .0437), ("a 10% home", .10)):
        for m in (1, 12):
            print(f"{name:26s} {m:2d} months ", "  ".join(f"+{o:.0%}: {chance(p, o, m):.1%} ({chance(p, o, m, LOW):.1%} to {chance(p, o, m, HIGH):.1%})" for o in (0, .05, .10, .20)))


def plan():
    prices = (0, .10, .20)
    for name, p in (("homes at 6% or more, average about 7%", .07), ("homes at 10% or more, average about 13%", .13)):
        for months in (1, 3):
            for heed in (.3, .1):                                                    # how many owners read the card and believe it
                n = next(n for n in range(500, 400_000, 250) if 1.96 * slope_error(n * heed, p, prices, months) <= 2.5)
                print(f"{name}; offer open {months} month(s); {heed:.0%} take it in: {n:,} cards for LIFT within 2.5 either way; yeses expected {n * heed * np.mean([chance(p, o, months) for o in prices]):.0f}")


def fit(path):
    import pandas as pd
    from scipy.optimize import minimize
    d = pd.read_csv(path); p, o, m, y = (d[c].to_numpy(float) for c in ("chance", "over", "months", "yes"))

    def loss(t):                                                                     # LIFT leans on the judgement above until there are enough replies to outweigh it
        q = np.clip(chance(p, o, m, t[0], t[1]), 1e-9, 1 - 1e-9); return -(y * np.log(q) + (1 - y) * np.log(1 - q)).sum() + .5 * ((t[0] - LIFT) / 1.5) ** 2 + .5 * (t[1] / 1.5) ** 2
    r = minimize(loss, [LIFT, 0.], method="BFGS"); s = np.sqrt(np.diag(r.hess_inv)); print(f"{len(d):,} cards, {int(y.sum())} yeses")
    print(f"LIFT {r.x[0]:.1f} ({r.x[0] - 1.96 * s[0]:.1f} to {r.x[0] + 1.96 * s[0]:.1f}); chance at the predicted price x{np.exp(r.x[1]):.2f} ({np.exp(r.x[1] - 1.96 * s[1]):.2f} to {np.exp(r.x[1] + 1.96 * s[1]):.2f})"); return r.x, s


if __name__ == "__main__":
    {"table": table, "plan": plan}.get(sys.argv[1], lambda: fit(sys.argv[2]))()
