"""Do the small things the laser survey sees about a house help say when it sells?

Homes in twelve 5 km squares owned on 1 January 2023, scored that day by the live model (fitted on sales to 2018), and their
sales from then to June 2026. The surveys (micro_survey.py) were flown before 2023. A small second model starts from the live
model's figure and may use its two figures and the years owned; the same again with the survey's columns. Fitted on four
fifths of the 1 km squares and scored on the fifth left out, in turn; ranges resample the 1 km squares.

    python micro_test.py <folder with held.parquet and m_*.parquet>

Writes research/outputs/signals/MICRO.json and .md.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

OUT = Path("research/outputs/signals"); SEEDS, BOOT = (1, 2, 3), 500
SAY = dict(roof_m2="Roof area", roof_h="Height", roof_uneven="Roof rises and falls", roof_fussy="Roof clutter: chimneys, dormers", roof_low="Single-storey share: extensions, garages", roof_flat="Flat-roof share",
           roof_two_way="Plain two-way roof", roof_four_way="Square-on roof", roof_south="Roof facing south", land_m2="Ground of its own", tree_share="Tree cover", bush_share="Bushes, hedges and cars", bare_share="Clear lawn or paving",
           clutter="Clutter on the ground", shed_m2="Sheds and outbuildings not on the map", tree_top="Tallest tree", tree_over_roof="Tree taller than the roof", trees_around="Trees in the neighbourhood", treeless_plot="Barer than the neighbourhood",
           land_slope="Sloping garden", land_steps="Steps, walls and terraces", road_near="Set back from the road", above_road="Height above the road", cars="Cars in sight", vans="Vans, caravans or boats", roof_m2_vs="Bigger than the neighbours",
           roof_h_vs="Taller than the neighbours", roof_low_vs="More extended than the neighbours", tree_share_vs="More trees than the neighbours", bush_share_vs="More bushes than the neighbours", bare_share_vs="Clearer than the neighbours",
           shed_m2_vs="More sheds than the neighbours", clutter_vs="More cluttered than the neighbours", land_m2_vs="More ground than the neighbours")
PAR = dict(objective="binary", learning_rate=.03, num_leaves=15, min_data_in_leaf=400, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=20, verbose=-1, num_threads=4)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def top(v, g):
    """The best tenth of each district."""
    r = pd.Series(v + 1e-9 * np.random.default_rng(0).random(len(v))).groupby(g).rank(pct=True, ascending=False).to_numpy(); return r <= .1


def additive(C, V, y, a, ridge=400.):
    """A plain additive step: the columns in V, each on one straight line, beside the controls in C. Fitted on rows a, scored on the rest."""
    m, s = np.nanmean(V[a], 0), np.nanstd(V[a], 0) + 1e-9; Q = np.column_stack([C, np.nan_to_num((V - m) / s)]).astype("float32"); w = np.zeros(Q.shape[1]); w[1] = 1.; pen = np.r_[np.zeros(C.shape[1]), np.full(V.shape[1], ridge)]
    for _ in range(5):
        p = 1 / (1 + np.exp(-Q[a] @ w)); W = (p * (1 - p)).astype("float32"); w += np.linalg.solve(((Q[a] * W[:, None]).T @ Q[a]).astype(float) + np.diag(pen + 1e-6), (Q[a].T @ (y[a] - p)).astype(float) - pen * w)
    return Q[~a] @ w


def folds(Z, y, base, fold, seed):
    out = np.empty(len(y))
    for k in range(5):
        a = fold != k; m = lgb.train({**PAR, "seed": seed}, lgb.Dataset(Z[a], y[a], init_score=base[a]), 160); out[~a] = base[~a] + m.predict(Z[~a], raw_score=True)
    return out


def main(folder):
    F = Path(folder); H = pd.read_parquet(F / "held.parquet"); M = pd.concat([pd.read_parquet(p) for p in sorted(F.glob("m_*.parquet"))]); D = H.merge(M, on="uprn"); D = D[(D.surveyed > .9) & (D.roof_m2 >= 15)].drop_duplicates("key").reset_index(drop=True)
    y = ((D.sold_ym >= 2023 * 12) & (D.sold_ym < 2026 * 12 + 6)).to_numpy(float); late = ((D.sold_ym >= 2023 * 12 + 6) & (D.sold_ym < 2026 * 12 + 6)).to_numpy(float); sq = pd.factorize(D.square + "|" + (D.x // 1000).astype(str) + "|" + (D.y // 1000).astype(str))[0]; nb = sq.max() + 1
    fold = np.random.default_rng(5).permutation(nb)[sq] % 5; g = pd.factorize(D.square + "|" + D.district.astype(str))[0]; cols = [c for c in M.columns if c in SAY]
    print(len(D), "homes", int(y.sum()), "sold", D.square.nunique(), "squares", nb, "1 km squares", flush=True); own = np.log1p(D.tenure.to_numpy(float)); base = logit(D.model_deploy_late.to_numpy(float)); base += np.log(y.mean() / (1 - y.mean())) - logit(np.array([D.model_deploy_late.mean()]))[0]
    Z0 = np.column_stack([logit(D.model_deploy_late), logit(D.model_deploy), D.tenure]); Z1 = np.column_stack([Z0, D[cols].to_numpy(float)]); R = {"homes": len(D), "sold": int(y.sum()), "squares": sorted(D.square.unique()), "one": {}, "sets": {}}
    # each column alone, on top of the model: sellers per step up, model's figure and years owned held still
    Q = np.column_stack([np.ones(len(y)), base, own, own ** 2]); w = np.zeros(4); w[1] = 1
    for _ in range(8):
        p = 1 / (1 + np.exp(-Q @ w)); W = p * (1 - p); w += np.linalg.solve((Q * W[:, None]).T @ Q, Q.T @ (y - p))
    p = 1 / (1 + np.exp(-Q @ w)); W = p * (1 - p); A = np.linalg.solve((Q * W[:, None]).T @ Q, (Q * W[:, None]).T); rng = np.random.default_rng(3); draw = rng.poisson(1., (BOOT, nb)).astype(float); tile = pd.factorize(D.square)[0]
    for c in cols:
        v = D[c].to_numpy(float); v = pd.Series(np.where(np.isfinite(v), v, np.nanmedian(v))).rank(pct=True).to_numpy(); v = (v - v.mean()) / v.std(); v = v - Q @ (A @ v); num, den = np.bincount(sq, v * (y - p), nb), np.bincount(sq, v * v * W, nb)
        b = num.sum() / den.sum(); s = np.percentile((draw @ num) / (draw @ den), [2.5, 97.5]); t = np.bincount(tile, v * (y - p)) / np.bincount(tile, v * v * W)
        R["one"][c] = [round(float(100 * (np.exp(k) - 1)), 1) for k in (b, *s)] + [int((np.sign(t) == np.sign(b)).sum()), len(t)]
    f = lambda s, yy, m, ww: ((ww * yy * m).sum() / (ww * m).sum()) / ((ww * yy).sum() / ww.sum())                               # noqa: E731
    P = {("model", 0): base}; P.update({(n, s): folds(Z, y, base, fold, s) for n, Z in (("second", Z0), ("survey", Z1)) for s in SEEDS})
    U = np.column_stack([pd.Series(D[c]).rank(pct=True).to_numpy() for c in cols]); S = {n: np.empty(len(y)) for n in ("plain", "plain_survey")}; C = np.column_stack([np.ones(len(y)), base, own, own ** 2])
    for k in range(5):
        a = fold != k; S["plain"][~a] = additive(C, U[:, :0], y, a); S["plain_survey"][~a] = additive(C, U, y, a)
    P["plain", 0], P["plain_survey", 0] = S["plain"], S["plain_survey"]; T = {k: top(v, g) for k, v in P.items()}
    for nm, yy in (("sold", y), ("sold_after_six_months", late)):
        L = {k: f(None, yy, m, np.ones(len(yy))) for k, m in T.items()}; sm = {k: np.bincount(sq, yy * m, nb) for k, m in T.items()}; tm = {k: np.bincount(sq, m.astype(float), nb) for k, m in T.items()}; yt, n = np.bincount(sq, yy, nb), np.bincount(sq, minlength=nb).astype(float)
        lift = {k: ((draw @ sm[k]) / (draw @ tm[k])) / ((draw @ yt) / (draw @ n)) for k in T}; mean = lambda n: float(np.mean([L[n, s] for s in SEEDS])); d = np.mean([lift["survey", s] - lift["second", s] for s in SEEDS], 0)      # noqa: E731
        R["sets"][nm] = {"model": round(float(L["model", 0]), 3), "second": round(mean("second"), 3), "survey": round(mean("survey"), 3), "gain": [round(v, 3) for v in (mean("survey") - mean("second"), *np.percentile(d, [2.5, 97.5]).tolist())]}
        d = lift["plain_survey", 0] - lift["plain", 0]; R["sets"][nm]["additive"] = [round(float(v), 3) for v in (L["plain", 0], L["plain_survey", 0], L["plain_survey", 0] - L["plain", 0], *np.percentile(d, [2.5, 97.5]))]
        print(nm, json.dumps(R["sets"][nm]), flush=True)
    ll = lambda s: -(y * s - np.log1p(np.exp(s)))                                                                             # noqa: E731
    d = np.bincount(sq, np.mean([ll(P["second", s]) - ll(P["survey", s]) for s in SEEDS], 0), nb); n = np.bincount(sq, minlength=nb); R["fit"] = [round(float(1e5 * v), 1) for v in (d.sum() / n.sum(), *np.percentile((draw @ d) / (draw @ n), [2.5, 97.5]))]; print("fit gain, per 100,000 homes", R["fit"])
    json.dump(R, open(OUT / "MICRO.json", "w"), indent=1); o = sorted(R["one"].items(), key=lambda k: -abs(k[1][0]))
    for c, v in o:
        print(f"{SAY[c]:45s} {v[0]:+5.1f}% ({v[1]:+.1f} to {v[2]:+.1f})  same way in {v[3]} of {v[4]}")
    G = [max(a, b) for a, b in zip(R["sets"]["sold"]["gain"], R["sets"]["sold"]["additive"][2:])]; md = ["# MICRO: small things the laser survey sees about a house", "", __doc__.split("\n\n")[1].replace("\n", " "), "", f"**Verdict:** {'worth building for every home: it finds more sellers and the range is clear of zero' if G[1] > 0 else 'not shown to help: the range on the gain includes zero, with trees and with a plain additive step'}", "",
        f"Homes: {len(D):,}, of which {int(y.sum()):,} sold. Squares: {', '.join(R['squares'])}.", "", "| Sellers in the best tenth, times random | Live model | Second step | With the survey | Gain |", "|---|---|---|---|---|"]
    md += [f"| {t} | {v['model']:.3f} | {v['second']:.3f} | {v['survey']:.3f} | {v['gain'][0]:+.3f} ({v['gain'][1]:+.3f} to {v['gain'][2]:+.3f}) |" for t, v in (("Sold by June 2026", R["sets"]["sold"]), ("Sold July 2023 to June 2026", R["sets"]["sold_after_six_months"]))]
    v = R["sets"]["sold"]["additive"]; md += ["", f"With a plain additive step in place of the trees: {v[0]:.3f} without the survey, {v[1]:.3f} with it, {v[2]:+.3f} ({v[3]:+.3f} to {v[4]:+.3f})."]
    md += ["", "## Each on its own, on top of the live model", "", "Change in the odds of selling per standard step up, the model's figure and years owned held still.", "", "| What the survey sees | Odds of selling | Same direction |", "|---|---|---|"] + [f"| {SAY[c]} | {v[0]:+.1f}% ({v[1]:+.1f} to {v[2]:+.1f}) | {v[3]} of {v[4]} squares |" for c, v in o]
    (OUT / "MICRO.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
