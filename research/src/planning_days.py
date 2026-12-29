"""Does a home's planning history help with owners of twenty years or more? The second look, on years not used in the first.

The first (screen_planning.py, 2017 and 2018, 116 councils) found it does for them, +0.163 (+0.047 to +0.283) in sellers found
in the best tenth of each district, times random, and for nobody else. That was one strong result among twenty, so it might
have been luck. This is the one test that decides it, set down before it was run:

  Homes    the tenth never used to fit the live model, owned on 1 October of 2015 to 2019 (chance_days.py day), where the councils
           downloaded in full cover the home's area on that day
  Compare  a small second step on the live model's figure and the years owned, with and without the planning columns
           (planning_signals.py). Each is learned on the days at least two years before the one it is used on, so on nothing
           that would not have been known, and used on 1 October 2018 and 2019
  Passes   if, for owners of twenty years or more, the two days together gain with a 95% range wholly above zero, and both gain
           on their own. Other owners are reported, not decided on.

It was first set down for 2021 to 2024 and could not run: the applications downloaded are those of 2003 to 2019, so nothing
after can be read. No result was seen. For the same reason a pass alone does not put planning in the live score: that also
needs the applications of 2020 to today, from a commercial feed.

    python research/src/chance_days.py day 2018-10-01    (and 2017, 2016, 2015)                                                 (4 minutes each)
    python research/src/planning_days.py columns     the planning columns for the days; writes data/panel3/plan_<day>.npz        (2 minutes)
    python research/src/planning_days.py test        writes outputs/signals/PLANNING_DAYS.json and .md                          (3 minutes)

Run planning_link.py first if councils have been downloaded since.
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import chance_days as CD
import planning_signals as PS

DAYS, PANEL, OUT = [f"{y}-10-01" for y in range(2015, 2020)], CD.PANEL, CD.OUT
USED = DAYS[3:]
PLAN = [c for c in PS.COLS if c != "covered"]
PAR = dict(objective="binary", learning_rate=.04, num_leaves=31, min_data_in_leaf=1000, feature_fraction=.9, bagging_fraction=.7, bagging_freq=1, lambda_l2=10, verbose=-1, seed=7, num_threads=4)      # screen_planning.py's
ROUNDS = 250
OWNERS = {"20 years or more": (20, 99), "10 to 19 years": (10, 20), "Under 10 years": (0, 10), "All": (0, 99)}


def owned(tx, when):
    """The rows of the sale table behind chance_<day>.npz, in its order: panel2's expand(), worked out from the table itself."""
    y, m = int(when[:4]), int(when[5:7]); shift = (12 - (m - 1)) % 12; T = y + (1 if shift else 0)
    yr = (tx.ym.to_numpy() + shift) // 12; k = tx.key.to_numpy(); end = np.full(len(k), 9999); same = k[1:] == k[:-1]; end[:-1][same] = yr[1:][same]
    return np.flatnonzero((np.abs(k) % 100 < 10) & (yr < T) & (end >= T)), y * 12 + m - 1


def columns():
    tx = pd.read_parquet("research/data/live/transactions.parquet", columns=["key", "year", "month", "postcode", "price"]); tx["ym"] = tx.year.astype("int64") * 12 + tx.month.astype("int64") - 1
    one = np.concatenate(([True], tx.key.to_numpy()[1:] != tx.key.to_numpy()[:-1])); pl = PS.Plans(tx.key.to_numpy()[one], tx.postcode[one].astype(str).to_numpy())
    for w in DAYS:
        z = np.load(PANEL / f"chance_{w}.npz"); r, t0 = owned(tx, w)
        assert len(r) == len(z["price"]) and (tx.price.to_numpy()[r].astype("float32") == z["price"]).all(), f"{w}: the homes are not those chance_days.py scored"
        X = pl.features(tx.key.to_numpy()[r], tx.postcode.iloc[r].astype(str).to_numpy(), tx.ym.to_numpy()[r], np.full(len(r), t0)); c = X[:, PS.COLS.index("covered")] > 0
        assert np.nanmean(X[c][:, 0] > 0) > .03, f"{w}: hardly any home has an application since it was bought, so the link is broken"
        np.savez(PANEL / f"plan_{w}.npz", at=np.flatnonzero(c), X=X[c][:, [PS.COLS.index(k) for k in PLAN]]); print(w, f"{c.mean():.1%} of {len(r):,} homes covered; with an application since buying {np.nanmean(X[c][:, 0] > 0):.1%}", flush=True)
    json.dump({"councils": PS.complete_councils()}, open(PANEL / "plan_days.json", "w"))


def test():
    D = {}
    for w in DAYS:
        d = CD.read(w); z = np.load(PANEL / f"plan_{w}.npz"); d["o"] = CD.logit(CD.level(d.lp.to_numpy(), d.y.mean())); share = len(z["at"]) / len(d); d = d.iloc[z["at"]].reset_index(drop=True)[["o", "tenure", "y", "later", "district", "block"]]; D[w] = (pd.concat([d, pd.DataFrame(z["X"], columns=PLAN)], axis=1), share)
    R = {"councils": len(json.load(open(PANEL / "plan_days.json"))["councils"]), "covered": {w: round(v[1], 3) for w, v in D.items()}, "owners": {n: {"days": {}} for n in OWNERS}}; P = {}
    for w in USED:
        old = pd.concat([D[x][0] for x in DAYS if int(x[:4]) <= int(w[:4]) - 2], ignore_index=True); d = D[w][0]; P[w] = {}
        for n, cols in (("without", ["o", "tenure"]), ("with", ["o", "tenure"] + PLAN)):
            m = lgb.train(PAR, lgb.Dataset(old[cols], old.y, init_score=old.o), ROUNDS); P[w][n] = d.o.to_numpy() + m.predict(d[cols], raw_score=True)
        if w == USED[-1]:
            g = m.feature_importance("gain"); R["read_most"] = {c: round(float(v / g.sum()), 3) for v, c in sorted(zip(g, cols), reverse=True)[:12]}
        print(w, "done", flush=True)
    for n, (lo, hi) in OWNERS.items():
        A = {k: [] for k in ("a", "b", "l", "y", "z", "d", "k")}
        for i, w in enumerate(USED):
            d = D[w][0]; m = ((d.tenure >= lo) & (d.tenure < hi)).to_numpy(); v = dict(a=P[w]["with"][m], b=P[w]["without"][m], l=d.o.to_numpy()[m], y=d.y.to_numpy()[m], z=d.later.to_numpy(float)[m], d=d.district.to_numpy()[m].astype("int64") + i * 100_000, k=d.block.to_numpy()[m]); [A[k].append(x) for k, x in v.items()]
            R["owners"][n]["days"][w] = {"homes": int(m.sum()), "sold": int(v["y"].sum()), "gain": CD.gain(v["a"], v["b"], v["y"], v["d"], v["k"])}
        A = {k: np.concatenate(v) for k, v in A.items()}; R["owners"][n].update(all_days=CD.gain(A["a"], A["b"], A["y"], A["d"], A["k"]), nine_months_out=CD.gain(A["a"], A["b"], A["z"], A["d"], A["k"]), against_live_model=CD.gain(A["a"], A["l"], A["y"], A["d"], A["k"]))
    q = R["owners"]["20 years or more"]; R["passes"] = bool(q["all_days"][3] > 0 and all(v["gain"][2] > 0 for v in q["days"].values())); json.dump(R, open(OUT / "PLANNING_DAYS.json", "w"), indent=1)
    f = lambda v: f"{v[2]:+.3f} ({v[3]:+.3f} to {v[4]:+.3f})"                                                      # noqa: E731
    md = ["# Planning history and owners of twenty years or more: the second look", "", __doc__.split("\n\n    python")[0].split("\n\n", 1)[1], "", f"{R['councils']} councils downloaded in full; they cover {min(R['covered'].values()):.0%} to {max(R['covered'].values()):.0%} of the homes, by day.", "", "| Owners | Without | With | Gain, both days together | Nine months out or more | " + " | ".join(USED) + " |", "|---|---|---|---|---|" + "---|" * len(USED)]
    md += [f"| {n} | {v['all_days'][1]:.3f} | {v['all_days'][0]:.3f} | {f(v['all_days'])} | {f(v['nine_months_out'])} | " + " | ".join(f(v["days"][w]["gain"]) for w in USED) + " |" for n, v in R["owners"].items()]
    md += ["", "| Owners of 20 years or more | " + " | ".join(USED) + " |", "|---|" + "---|" * len(USED), "| Homes | " + " | ".join(f"{q['days'][w]['homes']:,}" for w in USED) + " |", "| Sold | " + " | ".join(f"{q['days'][w]['sold']:,}" for w in USED) + " |", "", f"Read most by the last step: {R['read_most']}", "", f"Passes: {'yes' if R['passes'] else 'no'}.", ""]
    (OUT / "PLANNING_DAYS.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    {"columns": columns, "test": test}[sys.argv[1]]()
