"""Does a home that an agent had on its site, and that has not sold since, go on to sell? The test for listing_archive.py.

Each 1 January and 1 July from 2020: every home bought before the day, whether an agent's page about it had been seen since the owner
bought it (six months on or later), and how long ago the last sighting was. Then what happened: completed within 6 or 12 months, or
6 to 18 months on. A sighting is only used from the month the archive made it, so nothing later than the day is read.

    python listing_archive_test.py <folder>           the folder of listing_archive.py; writes outputs/signals/LISTING_ARCHIVE.json
    python listing_archive_test.py <folder> agents    then: one agent against two, and auction houses
"""
import json
import sys

import numpy as np
import pandas as pd

from failed_listing import OUT, before, sales, say

EDGES = [0, 3, 6, 12, 18, 24, 36, 96]


def main(D):
    k, ym, _ = sales(); S = pd.read_parquet(f"{D}/seen.parquet"); S = S[~S["let"]]; site = S.groupby("agent")["at"].min(); f = S.groupby(["agent", "key"])["at"].transform("min"); S["fresh"] = f > S.agent.map(site); S["start"] = f; S = S.groupby(["key", "at"]).agg(fresh=("fresh", "max"), start=("start", "max")).reset_index().sort_values(["key", "at"]); sk, sa = S.key.to_numpy(), S["at"].to_numpy(); say(f"{len(S):,} sightings of {S.key.nunique():,} homes, {S['at'].min() // 12} to {S['at'].max() // 12}")
    u = np.unique(k)[::25]; has = np.unique(sk); R, end = [], ym.max() - 5
    for day in [y * 12 + m for y in range(2020, 2027) for m in (0, 6)]:
        i, q, hi = before(has, k, ym, day); own = q > 0; w = np.where(i + 1 < hi, ym[np.minimum(i + 1, len(ym) - 1)] - day, 10 ** 6); b = ym[np.maximum(i, 0)]
        j, n, _ = before(has, sk, sa, day); last = np.where(n > 0, sa[np.maximum(j, 0)], -1); ok = own & (n > 0) & (last >= b + 6)
        ia, qa, ha = before(u, k, ym, day); wa = np.where(ia + 1 < ha, ym[np.minimum(ia + 1, len(ym) - 1)] - day, 10 ** 6)[qa > 0]
        base = [float((wa < 6).mean()), float((wa < 12).mean()), float(((wa >= 6) & (wa < 18)).sum() / (wa >= 6).sum())]; jj = np.maximum(j, 0); R.append(pd.DataFrame({"day": day, "key": has[ok], "fresh": (S.fresh.to_numpy()[jj] & (S.start.to_numpy()[jj] >= b + 6))[ok], "ago": day - last[ok], "w": w[ok], "own": (day - b[ok]) / 12, "b6": base[0], "b12": base[1], "bl": base[2]}))
    R = pd.concat(R, ignore_index=True); R["band"] = pd.cut(R.ago, [e - .5 for e in EDGES], labels=[f"{a} to {b - 1} months ago" for a, b in zip(EDGES, EDGES[1:])]); rep = {}
    for (c, t), g in [*(((n, t), g) for n, q in (("all", R), ("page first seen after the site was", R[R.fresh])) for t, g in q.groupby("band", observed=True))]:
        t = f"{c}: {t}"
        a, b, e = g[g.day + 6 <= end], g[g.day + 12 <= end], g[(g.day + 18 <= end) & (g.w >= 6)]
        rep[t] = {"home_days": len(g), "six": round(float((a.w < 6).mean()), 4), "six_all": round(float(a.b6.mean()), 4), "year": round(float((b.w < 12).mean()), 4), "year_all": round(float(b.b12.mean()), 4), "late": round(float((e.w < 18).mean()), 4), "late_all": round(float(e.bl.mean()), 4)}; print(t, rep[t], flush=True)
    R.to_parquet(f"{D}/days.parquet", index=False); json.dump({"sightings": len(S), "homes": int(S.key.nunique()), "bands": rep}, open(OUT / "LISTING_ARCHIVE.json", "w"), indent=1)


def agents(D):
    """Homes seen in the two years before the day: one agent or more, an auction house or not."""
    k, ym, _ = sales(); S = pd.read_parquet(f"{D}/seen.parquet"); S = S[~S["let"]]; S["auction"] = S.agent.str.contains("auction|hammer|suttonkersh|strettons"); end = ym.max() - 5; R = []
    for day in [y * 12 + m for y in range(2021, 2027) for m in (0, 6)]:
        s = S[(S["at"] < day) & (S["at"] >= day - 24)]; keys = np.unique(s.key); i, q, hi = before(keys, k, ym, day); s = s.merge(pd.DataFrame({"key": keys, "b": np.where(q > 0, ym[np.maximum(i, 0)], 10 ** 6), "w": np.where(i + 1 < hi, ym[np.minimum(i + 1, len(ym) - 1)] - day, 10 ** 6)}), on="key"); s = s[s["at"] >= s.b + 6]
        g = s.sort_values("at").groupby("key").agg(agents=("agent", "nunique"), auction=("auction", "last"), w=("w", "first"), last=("at", "max")); g["day"] = day; g["ago"] = day - g["last"]; R.append(g)
    R = pd.concat(R); R["kind"] = np.where(R.agents > 1, "two or more sites", np.where(R.auction, "one site, an auction house", "one site, an agent")); rep = {}
    for n, r in (("seen under 6 months ago", R[R.ago < 6]), ("seen 6 to 23 months ago", R[R.ago >= 6])):
        for t, g in r.groupby("kind"):
            a, b = g[g.day + 6 <= end], g[g.day + 12 <= end]; rep[f"{n}: {t}"] = {"home_days": len(a), "six": round(float((a.w < 6).mean()), 4), "year": round(float((b.w < 12).mean()), 4)}; print(n, t, rep[f"{n}: {t}"], flush=True)
    p = OUT / "LISTING_ARCHIVE.json"; j = json.load(open(p)); j["agents"] = rep; json.dump(j, open(p, "w"), indent=1)


if __name__ == "__main__":
    {"main": main, "agents": agents}[sys.argv[2] if len(sys.argv) > 2 else "main"](sys.argv[1])
