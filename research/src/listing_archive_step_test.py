"""What a page on an agent's site adds once the energy certificate has had its say. A tenth of postcode districts, 2021 to 2025.

    python listing_archive_step_test.py <folder of listing_archive.py> <folder of failed_listing.py>
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from failed_listing import OUT, before, say
from micro_test import logit

LAB = OUT.parent / "lab"


def main(M, D):
    d = pd.read_parquet(f"{D}/soft.parquet"); S = pd.read_parquet(f"{M}/seen.parquet"); d = d[d.key.isin(S.key.unique())].reset_index(drop=True); d["bought"] = d.Y * 12 - (d.own * 12).round().astype(int); S = S[~S["let"]].drop_duplicates(["key", "at", "agent"]).sort_values(["key", "at"]); sk, sa = S.key.to_numpy(), S["at"].to_numpy()
    p = d.model_deploy_late.to_numpy(float); lg = logit(p); spec = json.load(open(LAB / "lab_failed_listing.json")); m = lgb.Booster(model_file=str(LAB / spec["file"])); use = d.age.between(*spec["months"]).to_numpy(); X = np.column_stack([lg, d.own, d.age, d.n, d["first"], d.p, d.share, d.rent, d.other]).astype("float32"); v = lg.copy(); v[use] += m.predict(X[use], raw_score=True); d["with_cert"] = 1 / (1 + np.exp(-v)); d["seen"] = np.nan
    for y in range(2021, 2026):
        q = (d.Y == y).to_numpy(); j, n, _ = before(d.key.to_numpy()[q], sk, sa, y * 12); last = np.where(n > 0, sa[np.maximum(j, 0)], -1); d.loc[q, "seen"] = np.where((n > 0) & (last >= d.bought.to_numpy()[q] + 6), y * 12 - last, np.nan)
    d["band"] = pd.cut(d.seen, [-.5, 5.5, 11.5, 23.5, 47.5, 96]).astype(str); fresh = d.ok & (d.age < 12); say(f"{d.seen.notna().sum():,} home-years seen on an agent's site of {len(d):,}"); rep = {}
    for name, g in (("every home seen", d), ("and no sale certificate under a year old", d[~fresh])):
        t = g[g.seen.notna()].groupby("band").apply(lambda x: pd.Series({"homes": len(x), "six": (x.w < 6).mean(), "year": (x.w < 12).mean(), "late": (x.w[x.w >= 6] < 18).mean(), "live": x.model_deploy_late[x.w >= 6].mean(), "with_cert": x.with_cert[x.w >= 6].mean(), "has_cert": x.age.between(0, 120).mean()})).round(4); print(name); print(t.to_string(), flush=True); rep[name] = t.reset_index().to_dict("records")
    e = d[(d.w >= 6) & (d.Y >= 2023) & ~fresh]; y = (e.w < 18); print("all homes", {"six": round(float((d.w < 6).mean()), 4), "year": round(float((d.w < 12).mean()), 4), "late": round(float((d.w[d.w >= 6] < 18).mean()), 4)}); json.dump(rep, open(OUT / "LISTING_ARCHIVE_STEP.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
