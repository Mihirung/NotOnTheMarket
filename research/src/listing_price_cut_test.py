"""Do homes whose asking price was cut go on to sell more often, or less? And does it matter how far the asking price stood above what the home is worth?

Written before any page had been read, so that the results could not shape it. From facts.parquet (listing_archive_facts.py), homes for sale
on an agent's own page at least six months after the owner bought, auctions and lettings left out:

  1 cut        seen for sale with a price in two months or more, the last still for sale: last price at least 0.5% below the first, against unchanged
  2 fell       last seen under offer, and no sale completed in the six months after, against last seen for sale: what they did after those six months
  3 asked      the last asking price against the last price paid moved with the postcode district's yearly median (price_model.py, rough): the dearest third against the cheapest
  4 moved      seen for sale with one agent, then later with another only, against one agent throughout

A change of more than 30% is taken as a misread page and left out (added 1 January 2027, before any sale was looked at).

Each group is set against homes seen over the same time, with the last sighting in the same half-year: homes for sale longer sell at a
different rate anyway. The clock starts at the last sighting (at six months after it for 2). A result counts if its 95% range leaves out nought at 12 months.

    python listing_price_cut_test.py <folder>          outputs/signals/LISTING_PRICE_CUT.json
    python listing_price_cut_test.py try               the same on made-up homes with a known answer
"""
import json
import sys

import numpy as np
import pandas as pd

from failed_listing import OUT, sales

rng = np.random.default_rng(1); SPAN = [-1, 0, 2, 5, 11, 23, 200]


def spells(F):
    F = F[~F.auction & (F.kind != "let")].copy(); F.loc[(F.kind == "") & F.price.notna(), "kind"] = "sale"; F = F[F.kind.isin(["sale", "offer", "sold"])].sort_values(["key", "bought", "fetch_time"]); homes = F.groupby("agent").key.nunique(); F = F[F.agent.map(homes) >= 3]
    P = F[(F.kind == "sale") & F.price.notna()].groupby(["key", "bought"]).agg(p1=("price", "first"), p2=("price", "last"), m1=("at", "min"), m2=("at", "max")); g = F.groupby(["key", "bought"]); r = g.agg(first=("at", "min"), last=("at", "max"), sold=("sold", "first"), kind=("kind", "last"), months=("at", "nunique")).join(P)
    a = F.groupby(["key", "bought", "agent"])["at"].agg(["min", "max"]).reset_index().sort_values(["key", "bought", "min"]).groupby(["key", "bought"]).agg(agents=("min", "size"), a1=("max", "first"), a2=("min", "last")); r = r.join(a).reset_index(); r["span"] = r["last"] - r["first"]; r["wait"] = r.sold - r["last"]; r["change"] = np.where(r.m2 > r.m1, r.p2 / r.p1 - 1, np.nan); r.loc[r.change.abs() > .3, "change"] = np.nan; return r[r.wait >= 0]


def against(g, one, other, end, start=0):
    """Share sold within 6 and 12 months of the start, for group one and for group other weighted to the same spans and half-years."""
    out = {}; g = g.assign(cell=pd.cut(g.span, SPAN).astype(str) + " " + (g["last"] // 6).astype(str)); g = g[g.wait > start] if start else g
    for w in (6, 12):
        x = g[g["last"] + start + w <= end].assign(y=lambda d: d.wait <= start + w); a, b = x[one(x)], x[other(x)]; n = pd.DataFrame({"a": a.groupby("cell").size(), "b": b.groupby("cell").size(), "ya": a.groupby("cell").y.sum(), "yb": b.groupby("cell").y.sum()}).fillna(0); n = n[(n.a > 0) & (n.b >= 5)]
        if not len(n):
            continue
        f = lambda ya, yb, wa: float((ya - yb / n.b * n.a).sum() / wa); q = [f(rng.binomial(n.a.astype(int), n.ya / n.a), rng.binomial(n.b.astype(int), (n.yb + .5) / (n.b + 1)), n.a.sum()) for _ in range(2000)]; gap = f(n.ya, n.yb, n.a.sum()); s = np.std(q)
        out[f"{w} months"] = {"homes": int(n.a.sum()), "against": int(n.b.sum()), "sold": round(float(n.ya.sum() / n.a.sum()), 3), "like_homes": round(float((n.yb / n.b * n.a).sum() / n.a.sum()), 3), "gap": round(gap, 3), "range": [round(gap - 1.96 * s, 3), round(gap + 1.96 * s, 3)]}
    return out


def run(r, end, worth=None):
    rep = {}; s = r[r.kind == "sale"]; two = s[s.change.notna()]; same = lambda x: x.change.abs() < .005
    rep["price cut"] = against(two, lambda x: x.change <= -.005, same, end); rep["cut by 5% or more"] = against(two, lambda x: x.change <= -.05, same, end); rep["price raised"] = against(two, lambda x: x.change >= .005, same, end)
    rep["under offer, no sale in six months"] = against(r[r.kind.isin(["sale", "offer"])], lambda x: x.kind == "offer", lambda x: x.kind == "sale", end, 6); rep["moved to another agent"] = against(s, lambda x: (x.agents == 2) & (x.a2 > x.a1), lambda x: (x.agents == 1) & (x.months > 1), end)
    if worth is not None:
        s = s.assign(over=np.log(s.p2) - s.set_index(["key", "bought"]).index.map(worth).astype(float)); s = s[s.over.abs() < .7]; lo, hi = s.over.quantile([1 / 3, 2 / 3]); rep["asked for more than it was worth"] = {**against(s, lambda x: x.over >= hi, lambda x: x.over <= lo, end), "thirds": [round(float(np.exp(v) - 1), 3) for v in (lo, hi)]}
    for k, v in rep.items():
        print(k, json.dumps(v), flush=True)
    print({"homes": len(r), "last seen": r.kind.value_counts().to_dict(), "two prices": len(two), "cut": round(float((two.change <= -.005).mean()), 3) if len(two) else None}); return rep


def worth(r):
    """Log of the last price paid moved with its postcode district's yearly median to the month of the last sighting."""
    import price_model as PM
    S = PM.Sales(); out = {}; key = pd.Series(np.arange(len(S.key)), index=S.key); r = r[r.p2.notna()].assign(T=lambda d: (d["last"] - PM.Y0 * 12).astype(int), B=lambda d: (d.bought - PM.Y0 * 12).astype(int)); key = key[key.index.isin(r.key)]
    for T, g in r.groupby("T"):
        i = key[key.index.isin(g.key)]; t = pd.DataFrame({"key": i.index, "i": i.to_numpy(), "B": S.m[i.to_numpy()]}).drop_duplicates(["key", "B"], keep="last"); g = g.merge(t, on=["key", "B"]); q = PM.rough(S, T, g.i.to_numpy()); out.update(zip(zip(g.key, g.bought), q))
    return out


def made_up():
    n = 6000; first = rng.integers(24250, 24300, n); span = rng.choice([1, 2, 4, 8, 12], n); cut = rng.random(n) < .34; p = np.where(cut, .10, .20); wait = np.where(rng.random(n) < p, rng.integers(1, 13, n), 99); price = rng.integers(150, 900, n) * 1000
    rows = [dict(key=i, bought=24000, sold=first[i] + span[i] + wait[i], auction=False, kind="sale", price=price[i] * (1 - .05 * (j and cut[i])), at=first[i] + j * span[i], fetch_time=first[i] + j * span[i], agent=f"a{i % 50}") for i in range(n) for j in (0, 1)]; print("made up: homes with a cut sell 10% of the time within a year, the others 20%"); run(spells(pd.DataFrame(rows)), 24323)


def main(D):
    r = spells(pd.read_parquet(f"{D}/facts.parquet")); rep = run(r, int(sales()[1].max()), worth(r)); json.dump(rep, open(OUT / "LISTING_PRICE_CUT.json", "w"), indent=1)


if __name__ == "__main__":
    made_up() if sys.argv[1] == "try" else main(sys.argv[1])
