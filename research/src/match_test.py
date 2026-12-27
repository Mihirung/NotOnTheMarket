"""The comparison step of match_asof.py: which way of tying certificates to homes finds more later sellers.

Every set gets the same second step (screen_late.py's), started from the deployed model's own figure and the years owned,
fitted on one test year and scored on the other; the ranges count the test homes (300 resamples of blocks of homes) and the
second step's own randomness (three seeds). "Later" completes July to June; "far" October to June, nine months out or more.
"""
import json
from multiprocessing import get_context

import lightgbm as lgb
import numpy as np

import epc_signals as ES
import local_eval as LE
import screen_late as SL
import stack_late as ST

PANEL, LAB, OUT = SL.PANEL, SL.LAB, SL.OUT
SETS, SEEDS = ("none", "old", "sure", "likely"), (7, 8, 9)
PAIRS = [("old", "none"), ("sure", "old"), ("likely", "old")]


def band(job):
    """One band of owners: sellers found by each set, and the paired differences with their ranges."""
    name, lo, hi = job; tk, S, later, far, early = SHARED["a"]; L = LE.Local(tk, lo, hi); k = L.keep; top = {q: L.top_mask(v[k]) for q, v in S.items()}; res = {}
    for title, y in (("later", later), ("far", far)):
        L.y = y[k]; f = {q: L.lift(m) for q, m in top.items()}; r = {n: round(float(np.mean([f[n, s] for s in SEEDS])), 4) for n in SETS}
        rng = np.random.default_rng(3); draw = {n: [] for n in SETS}                      # the same resamples for every set, so differences are paired
        for _ in range(SL.BOOT):
            w = rng.poisson(1.0, LE.N_BLOCKS).astype(float)[L.block]
            for n in SETS:
                draw[n].append(L.lift(top[n, 7], w))
        for a, b in PAIRS:
            g = [f[a, s] - f[b, s] for s in SEEDS]; d = np.subtract(draw[a], draw[b]); half = float(np.hypot((np.percentile(d, 97.5) - np.percentile(d, 2.5)) / 2, 1.96 * np.std(g, ddof=1)))
            r[f"{a}-{b}"] = [round(float(np.mean(g)), 4), round(float(np.mean(g)) - half, 4), round(float(np.mean(g)) + half, 4)]
        res[title] = r
    res["under_way"] = {n: round(float((early[k] * top[n, 7]).sum() / top[n, 7].sum()), 4) for n in SETS}; return name, res


SHARED = {}


def main():
    t = LE.load_test(PANEL); keep = t["year"] <= 2018; ym = SL.end_ym()[keep]; tk = {k: v[keep] for k, v in t.items()}; year = tk["year"].astype("int64"); start = year * 12
    X = {"none": None, "old": np.vstack([np.load(PANEL / f"R_EPC_{c}.npy")[np.load(PANEL / f"year_{c}.npy") >= 2017] for c in (0, 1)]).astype("float32")[keep]}
    X.update({n: np.load(PANEL / f"test_M_{n}.npy") for n in ("sure", "likely")}); p = np.load(LAB / "preds" / f"{SL.CUR}@100.npy")[keep]
    later = ((ym >= start + 6) & (ym < start + 18)).astype(float); far = ((ym >= start + 9) & (ym < start + 18)).astype(float); early = ((ym >= start) & (ym < start + 6)).astype(float); S = {}
    base = np.column_stack([ST.logit(p), tk["tenure"].astype(float)])
    for n in SETS:
        Z = base if X[n] is None else np.column_stack([base, X[n]])
        for s in SEEDS:
            out = np.empty(len(later)); par = {**ST.PAR, "objective": "binary", "seed": s}
            for a, b in ((2017, 2018), (2018, 2017)):
                m = lgb.train(par, lgb.Dataset(Z[year == a], later[year == a], init_score=Z[year == a, 0]), ST.ROUNDS); out[year == b] = Z[year == b, 0] + m.predict(Z[year == b], raw_score=True)
            S[n, s] = out
        print(n, "scored", flush=True)
    known = {n: round(float(np.nanmean(X[n][:, ES.COLS.index("anchored")])), 4) for n in SETS[1:]}; R = {"homes": len(later), "later_sellers": int(later.sum()), "home_known": known, "bands": {}}
    SHARED["a"] = (tk, S, later, far, early)
    with get_context("fork").Pool(4) as pool:
        for name, res in pool.imap(band, LE.TENURE):
            R["bands"][name] = res; print(name, json.dumps(res), flush=True)
    json.dump(R, open(OUT / "MATCH_LATE.json", "w"), indent=1); M = json.load(open(LAB / "match_asof.json")); f = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"      # noqa: E731
    won = [n for n in ("sure", "likely") if R["bands"]["all"]["later"][f"{n}-old"][1] > 0]
    verdict = f"refit the full model with the learned match ({', '.join(won)}): it finds more later sellers and the range is clear of zero" if won else "keep the deployed rule: over all owners neither version of the learned match finds measurably more later sellers"
    md = ["# Tying certificates to homes: the learned match against the only-candidate rule", "", f"**Verdict:** {verdict}", "", "Later sellers found in the best tenth of each postcode district, times random, test years 2017 and 2018. A small second step on the deployed", "model, fitted on one year and scored on the other. Ranges are 95% and include the second step's own randomness.", "",
          "| Match | Right, against the Land Registry's own numbers | Test homes whose property is known |", "|---|---|---|"]
    md += [f"| {lab} | {100 * M[n]['right']:.0f}% | {100 * known[n]:.1f}% |" for n, lab in (("old", "Only-candidate rule (deployed)"), ("sure", "Learned, sure"), ("likely", "Learned, more likely right than not"))]
    for name, title in (("later", "Completes July to June"), ("far", "Completes October to June")):
        md += ["", f"## {title}", "", "| Owners | No certificates | Deployed rule | Learned, sure | Learned, likely | Sure against deployed | Likely against deployed |", "|---|---|---|---|---|---|---|"]
        md += [f"| {ST.BANDS[b]} | " + " | ".join(f"{v[name][n]:.3f}" for n in SETS) + f" | {f(v[name]['sure-old'])} | {f(v[name]['likely-old'])} |" for b, v in R["bands"].items()]
    (OUT / "MATCH_LATE.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
