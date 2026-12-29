"""Does knowing a home's floor area or its plot improve the score for homes likely to sell and not yet listed?

The plots and floor areas shown on the map can't be used for this: how surely we know a home's own figures depends on whether
it has sold lately, which is the very thing being predicted. So each test home gets the figures we would have had in January
2017: its likeliest properties by home_place.py's method, from certificates lodged and sales made before then and with none of
the Land Registry's later answers, then the size with half the chance below it. Plot outlines are today's; they change little
and not because of a sale. The home's match to its own certificate is match_asof.py's, which looks at nothing past the purchase.

The test is match_test.py's: a small second step on the deployed model's figure, the years owned and the certificate columns
already in use, fitted on one test year (2017, 2018) and scored on the other.

    python research/src/size_late.py columns     writes data/panel3/test_SIZE.npy                                  (10 minutes)
    python research/src/size_late.py test        writes outputs/signals/SIZE_LATE.json and .md                     (5 minutes)
"""
import json
import sys
from multiprocessing import get_context

import lightgbm as lgb
import numpy as np
import pandas as pd

import home_place as HP
import local_eval as LE
import match_test as MT
import screen_late as SL
import stack_late as ST

PANEL, LAB, OUT = SL.PANEL, SL.LAB, SL.OUT
NOW = HP.month(2017, 1)
COLS = ["area", "area_known", "area_pc", "area_sector", "plot", "plot_hi", "plot_known", "plot_pc", "plot_sector", "plot_per_floor"]
FLOOR, LAND = COLS[:4], COLS[4:9]
SETS = {"none": [], "floor": FLOOR, "land": LAND, "both": COLS}
PAIRS = [("floor", "none"), ("land", "none"), ("both", "none")]


def columns():
    import panel2 as P2
    import screen_catb as SC
    tx = P2.Panel("research/data/transactions.parquet", verbose=False); rows = SC.test_rows(); years = LE.load_test(str(PANEL))["year"]; rows = rows[years <= 2018]; want = tx.key[rows]
    z, u = HP.load(); key = z["key"]; o = np.argsort(key); s = key[o]; at = lambda k: (lambda i: np.where(s[i] == k, o[i], -1))(np.minimum(np.searchsorted(s, k), len(s) - 1)); me = at(want)                 # noqa: E731
    HP.say(f"{len(rows):,} test rows, {(me >= 0).mean():.1%} with an address")
    # what was known in January 2017: certificates, each home's match to one, its latest price; and no official answers
    t = pd.read_parquet("research/data/live/transactions.parquet", columns=["key", "year", "month", "price"]); med = np.log(t.price.clip(lower=1)).groupby(t.year).median(); t = t[t.year < 2017]
    t["m"] = HP.month(t.year.astype("int32"), t.month.astype("int32")); t["adj"] = np.log(t.price.clip(lower=1)) - med.reindex(t.year).to_numpy(); t = t.sort_values("m", kind="stable").drop_duplicates("key", keep="last"); i = at(t.key.to_numpy()); g = i >= 0
    z["adj_then"][:] = np.nan; z["m_then"][:] = -1; z["adj_then"][i[g]], z["m_then"][i[g]] = t.adj.to_numpy()[g], t.m.to_numpy()[g]; z["off"][:] = -1; del t
    f = HP.pq.read_table(HP.CACHE / "floor.parquet", columns=["uprn", "m", "area", "kind"], filters=[("m", "<", NOW)]).to_pandas().sort_values("m", kind="stable").drop_duplicates("uprn", keep="last"); c = dict(kind=HP.put(u["u"], u["order"], f.uprn, f.kind, -1, "int8"), area=HP.put(u["u"], u["order"], f.uprn, f.area, np.nan, "float32")); del f
    m = np.load(PANEL / "match_asof.npz"); ym = (np.asarray(tx.year, "int32") - 1995) * 12 + np.asarray(tx.month, "int32") - 1; k = np.flatnonzero((m["p"] > .02) & (ym < NOW)); d = pd.DataFrame({"r": at(tx.key[k]), "u": m["u"][k], "p": m["p"][k]}); d = d[d.r >= 0].groupby(["r", "u"], sort=False).p.max().reset_index().sort_values(["r", "p"], ascending=[True, False]); d["z"] = d.groupby("r").cumcount(); d = d[d.z < 3]
    c["cu"], c["cp"] = np.full((len(key), 3), -1, "int64"), np.zeros((len(key), 3), "float32"); c["cu"][d.r, d.z], c["cp"][d.r, d.z] = d.u, d.p; HP.say(f"homes with a match by then: {(c['cu'][me[me >= 0], 0] >= 0).mean():.1%}"); del tx, d
    use = np.zeros(len(key), bool); use[me[me >= 0]] = True; use &= z["fits"]; HP.say(f"{use.sum():,} homes to size"); a = HP.answers(lgb.Booster(model_file=str(HP.MODEL)), z, u, c, NOW, use, shared=False); HP.say("sized")
    F = np.full((len(key), 5), np.nan, "float32"); F[a.r.to_numpy()] = a[["area", "known_area", "plot", "plot_hi", "known_plot"]].to_numpy("float32"); F = F[me]; F[me < 0] = np.nan; r = np.maximum(me, 0); d = pd.DataFrame(F, columns=["area", "area_known", "plot", "plot_hi", "plot_known"]); d["pc"], d["st"] = z["pc"][r], z["sec"][z["pc"][r]].astype("int64") * 4 + z["pt"][r]
    # against the test homes around it: a tenth of all homes, so the postcode is thin and the sector is the steadier yardstick
    for v in ("area", "plot"):
        d[v + "_pc"] = d[v] - d.groupby("pc")[v].transform("median"); d[v + "_sector"] = d[v] - d.groupby("st")[v].transform("median")
    d["plot_per_floor"] = d["plot"] - d["area"]; np.save(PANEL / "test_SIZE.npy", d[COLS].to_numpy("float32")); HP.say("known:", d[COLS].notna().mean().round(3).to_dict())


def band(job):
    MT.SETS, MT.PAIRS = tuple(SETS), PAIRS; MT.SHARED.update(SHARED); return MT.band(job)


SHARED = {}


def test():
    t = LE.load_test(PANEL); keep = t["year"] <= 2018; ym = SL.end_ym()[keep]; tk = {k: v[keep] for k, v in t.items()}; year = tk["year"].astype("int64"); start = year * 12; p = np.load(LAB / "preds" / f"{SL.CUR}@100.npy")[keep]
    cert = np.vstack([np.load(PANEL / f"R_EPC_{c}.npy")[np.load(PANEL / f"year_{c}.npy") >= 2017] for c in (0, 1)]).astype("float32")[keep]; X = np.load(PANEL / "test_SIZE.npy"); assert len(X) == len(p)
    later = ((ym >= start + 6) & (ym < start + 18)).astype(float); far = ((ym >= start + 9) & (ym < start + 18)).astype(float); early = ((ym >= start) & (ym < start + 6)).astype(float); base = np.column_stack([ST.logit(p), tk["tenure"].astype(float), cert]); S, gain = {}, {}
    for n, cols in SETS.items():
        Z = np.column_stack([base, X[:, [COLS.index(c) for c in cols]]]) if cols else base
        for s in MT.SEEDS:
            out = np.empty(len(later)); par = {**ST.PAR, "objective": "binary", "seed": s}
            for a, b in ((2017, 2018), (2018, 2017)):
                m = lgb.train(par, lgb.Dataset(Z[year == a], later[year == a], init_score=Z[year == a, 0]), ST.ROUNDS); out[year == b] = Z[year == b, 0] + m.predict(Z[year == b], raw_score=True)
            S[n, s] = out
        gain[n] = round(float(m.feature_importance("gain")[base.shape[1]:].sum() / m.feature_importance("gain").sum()), 3) if cols else 0
        print(n, "scored", flush=True)
    # sold against what the model already expected, by size: is there anything left for size to say?
    say = 1 / (1 + np.exp(-S["none", MT.SEEDS[0]])); say *= later.mean() / say.mean(); D = {}
    for v in ("area", "plot"):
        x = np.exp(X[:, COLS.index(v)]); cut = [0, 50, 70, 90, 110, 140, 180, 1e4] if v == "area" else [0, 100, 200, 300, 500, 1000, 2000, 4047, 1e7]; g = pd.DataFrame({"y": later, "e": say, "s": pd.cut(x, cut)}).groupby("s", observed=True)
        D[v] = [[str(k), len(q), round(float(q.y.mean() * 100), 2), round(float(q.e.mean() * 100), 2), round(float(1.96 * np.sqrt(q.y.mean() / len(q)) * 100), 2)] for k, q in g]
    R = {"homes": len(later), "later_sellers": int(later.sum()), "known": {c: round(float(np.isfinite(X[:, i]).mean()), 3) for i, c in enumerate(COLS)}, "share_of_second_step": gain, "by_size": D, "bands": {}}; SHARED["a"] = (tk, S, later, far, early)
    with get_context("fork").Pool(4) as pool:
        for name, res in pool.imap(band, LE.TENURE):
            R["bands"][name] = res; print(name, json.dumps(res), flush=True)
    json.dump(R, open(OUT / "SIZE_LATE.json", "w"), indent=1); f = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"                                             # noqa: E731
    won = [n for n in ("floor", "land", "both") if R["bands"]["all"]["later"][f"{n}-none"][1] > 0]; verdict = f"worth a refit of the full model: {', '.join(won)}" if won else "no measurable gain over all owners"
    md = ["# Floor area and plot size in the sale-timing score", "", f"**Verdict:** {verdict}", "", "Later sellers found in the best tenth of each postcode district, times random, test years 2017 and 2018, with sizes as they could have been", "known in January 2017. A small second step on the deployed model and its certificates. Ranges are 95%.", ""]
    for name, title in (("later", "Completes July to June"), ("far", "Completes October to June")):
        md += [f"## {title}", "", "| Owners | As now | With floor area | With plot | With both | Floor adds | Plot adds | Both add |", "|---|---|---|---|---|---|---|---|"]
        md += [f"| {ST.BANDS[b]} | " + " | ".join(f"{v[name][n]:.3f}" for n in SETS) + " | " + " | ".join(f(v[name][f"{n}-none"]) for n in ("floor", "land", "both")) + " |" for b, v in R["bands"].items()] + [""]
    for v, title in (("area", "Floor area (m2)"), ("plot", "Plot (m2, houses)")):
        md += [f"## {title}", "", "| Size | Homes | Sold | The model expected | Margin |", "|---|---|---|---|---|"] + [f"| {a} | {n:,} | {y}% | {e}% | ±{h} |" for a, n, y, e, h in D[v]] + [""]
    (OUT / "SIZE_LATE.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    {"columns": columns, "test": test}[sys.argv[1]]()
