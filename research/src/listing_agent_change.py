"""Does a home that moved from one estate agent to another go on to sell more often? From the sightings of listing_archive.py alone.

A move: seen on one agent's site, then later on another's, and never again on the first. It is set against homes seen at least twice with
one agent only, over the same time since they were first seen and with the last sighting in the same half-year, because a home that has been
for sale longer, or was seen in a different market, sells at a different rate. Auction houses, lettings and sites that only copy others'
listings are left out. The clock starts at the last sighting. Counts and rates only.

    python listing_agent_change.py <folder of listing_archive.py>       outputs/signals/LISTING_AGENT_CHANGE.json
"""
import json
import sys

import numpy as np
import pandas as pd

from failed_listing import OUT, before, sales

AUCTION = r"auction|hammer|suttonkersh|strettons|sdlp|bidx|pattinson"


def spells(D):
    S = pd.read_parquet(f"{D}/seen.parquet"); S = S[~S["let"] & ~S.agent.str.contains(AUCTION)].reset_index(drop=True); k, ym, _ = sales(); S["bought"], S["sold"] = -1, 10 ** 6
    for a, g in S.groupby("at"):
        i, q, hi = before(g.key.to_numpy(), k, ym, a + 1); S.loc[g.index, "bought"] = np.where(q > 0, ym[np.maximum(i, 0)], -1); S.loc[g.index, "sold"] = np.where(i + 1 < hi, ym[np.minimum(i + 1, len(ym) - 1)], 10 ** 6)
    S = S[(S.bought > 0) & (S["at"] >= S.bought + 6)]; g = S.groupby(["key", "bought"]); n = g.agent.transform("nunique"); other = S[n > 1].groupby("agent").key.nunique(); homes = S.groupby("agent").key.nunique()
    copies = (other / homes).fillna(0); odd = set(homes[(homes < 3) | ((copies > .5) & (homes >= 6))].index); S = S[~S.agent.isin(odd)]; print(f"{len(odd):,} sites left out (fewer than three homes, or mostly homes that others show); {S.agent.nunique():,} agents, {S.groupby(['key', 'bought']).ngroups:,} homes")
    a = S.groupby(["key", "bought", "agent"])["at"].agg(["min", "max", "nunique"]).reset_index().sort_values(["key", "bought", "min"]); g = a.groupby(["key", "bought"]); r = g.agg(first=("min", "min"), last=("max", "max"), agents=("agent", "size"), end_one=("max", "first"), start_two=("min", "last")).reset_index()
    r["seen"] = S.groupby(["key", "bought"])["at"].nunique().to_numpy(); r["sold"] = S.groupby(["key", "bought"]).sold.first().to_numpy(); r["kind"] = np.select([(r.agents == 2) & (r.start_two > r.end_one), r.agents >= 2, r.seen > 1], ["moved to another agent", "with two at once", "stayed with one agent"], "seen once"); r["wait"] = r.sold - r["last"]; r["span"] = r["last"] - r["first"]; return r, int(ym.max())


def main(D):
    r, end = spells(D); rep = {}; rng = np.random.default_rng(1); r["cell"] = pd.cut(r.span, [0, 2, 5, 11, 23, 200], include_lowest=True).astype(str) + " " + (r["last"] // 6).astype(str)
    for w in (6, 12, 18):
        g = r[(r["last"] + w <= end) & (r.wait >= 0)].copy(); g["y"] = g.wait <= w; stay = g[g.kind == "stayed with one agent"].groupby("cell").y.agg(["mean", "size"])
        for kind in ("moved to another agent", "with two at once"):
            x = g[(g.kind == kind) & (g.span > 0) & g.cell.map(stay["size"]).ge(10)]; want = x.cell.map(stay["mean"]); d = (x.y - want).to_numpy(float); b = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            rep[f"{kind}, {w} months"] = {"homes": len(x), "sold": round(float(x.y.mean()), 3), "like_homes_with_one_agent": round(float(want.mean()), 3), "gap": round(float(d.mean()), 3), "range": [round(float(v), 3) for v in np.quantile(b, [.025, .975])]}; print(kind, w, rep[f"{kind}, {w} months"])
    print(r.kind.value_counts().to_dict()); json.dump(rep, open(OUT / "LISTING_AGENT_CHANGE.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
