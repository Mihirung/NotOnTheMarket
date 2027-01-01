"""What makes two homes the same kind of place, learnt without price, so a few example homes can find others like them.

People have already sorted the country into kinds of place when they named its streets: Marine Parade, Mill Lane, The Quay, Church Row, Coastguard Cottages. Streets that share
a name sit in different towns and share little but the kind of place they were named for. So for every fact we hold about a home (the 360 degree scene, command and shape of
the view, the grain of buildings and lanes, planting, the house and its light, what is near, the climate) this learns how much it varies inside a kind and how much between
kinds (probabilistic linear discriminant analysis). A home is then scored against one or more examples by how much likelier its facts are if it is of their kind than if
it is any home at all: with one example the score leans on what usually holds a kind together, with more it narrows on what the examples share.

Left out on purpose: price and its stand-ins (price a square metre, council tax band, income and deprivation), ethnicity and religion, and the beauty score, whose ratings'
licence is not settled.

test [groups]         names it has not seen, in other 100 km squares             -> outputs/signals/ALIKE.json
fit                   on every name                                              -> outputs/national/alike_model.npz

Usage: PYTHONPATH=research/src python research/src/alike.py <step> <dir>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SIG = "research/data/signals/{}_postcode.parquet"; OUT = Path("research/outputs/signals"); MODEL = Path("research/outputs/national/alike_model.npz"); KNOTS = 129
GROUPS = {
    "scene": ("scene", None),
    "feel": ("feel", ["stands_over_500", "stands_over_2k", "backed", "arms", "look_down", "clear_ahead", "ridges", "far", "seen", "sky", "sky_varies", "height_sd", "water", "opensea", "shore_near", "shore_far", "rise", "shore_log", "sweep", "framed", "built250", "built_seen", "wood250", "wood_seen", "homes_300", "homes_1km"]),
    "grain": ("grain", None),
    "planting": ("planting", None),
    "house": ("house", ["u_horizon", "u_open", "u_long", "u_long5", "u_longest_km", "u_water", "u_tidal", "u_hills", "u_overlooked", "g_horizon", "g_long", "g_overlooked", "sun_jun", "sun_evening_jun", "sun_equinox", "sun_dec", "garden_clear", "plot_open", "light_front", "light_back", "light_both", "storeys", "height", "depth_m", "road_m", "lm_n", "lm_cathedral", "lm_castle", "lm_tower", "lm_church", "lm_hill", "garden", "sd_u_long", "sd_light_both", "n_houses"]),
    "near": ("amenity", ["km_pub", "pubs_1km", "takeaways_1km", "restaurants_1km", "km_park", "park_ha_1km", "km_wood", "km_water", "km_sea", "km_blue"]),
    "reach": ("access", ["km_rail", "km_metro", "bus_stops_500m", "km_motorway", "km_a_road"]),
    "stock": ("stock", ["built_pre1919", "built_1919_44", "built_1945_64", "built_1965_82", "built_1983_99", "built_2000_09", "built_2010_16", "one_period", "bungalows", "flats", "terraced", "semis", "detached", "beds_1_2", "beds_4_plus"]),
    "heritage": ("pd", ["listed_share", "pd_heritage_share", "flat_share", "pd_two_storey_share"]),
    "climate": ("climate", ["temp_year", "temp_summer", "temp_winter", "temp_range", "rain_year", "rain_summer", "frost_days", "sun_hours_year", "sun_hours_winter", "cloud_year", "wind"]),
    "people": ("people", ["children", "age_20_29", "age_30_44", "age_45_59", "age_65_74", "age_85_plus", "median_age", "hh_students", "hh_young_children", "retired", "no_car", "cars_per_household", "private_rent", "social_rent", "own_outright", "self_employed"])}


def say(*a): print(*a, flush=True)


def gauss(v, knots):
    """A fact's rank in the country, as a bell curve; unknown counts as typical."""
    from scipy.special import ndtri
    q = ndtri(np.clip(np.linspace(0, 1, KNOTS), .002, .998)); lo = np.searchsorted(knots, v, "left"); hi = np.searchsorted(knots, v, "right"); mid = (lo + hi) / 2; i = np.clip(np.where(hi > lo, mid - .5, lo - 1 + np.where((lo > 0) & (lo < KNOTS), (v - knots[np.clip(lo - 1, 0, KNOTS - 1)]) / np.maximum(knots[np.clip(lo, 0, KNOTS - 1)] - knots[np.clip(lo - 1, 0, KNOTS - 1)], 1e-9), 0)), 0, KNOTS - 1); return np.where(np.isfinite(v), np.interp(i, np.arange(KNOTS), q), 0.).astype(np.float32)


def table(d, rows=None):
    """Every fact for the postcodes at `rows` (all, if None), each as its rank in the country. Built in memory: the whole table would be 600 MB on disk."""
    g = pd.read_parquet(d + "/grain.parquet", columns=["postcode", "x", "y", "uprn", "street"]); idx = pd.Index(g.postcode); rows = np.arange(len(g)) if rows is None else rows; cols = []; X = []; kn = []
    for k, (f, c) in GROUPS.items():
        t = pq.read_table(SIG.format(f), columns=None if c is None else ["postcode"] + c).to_pandas().drop_duplicates("postcode").set_index("postcode"); i = t.index.get_indexer(idx); r = i[rows]
        for q in t.columns:
            a = t[q].to_numpy(np.float32); e = np.nanquantile(a[i[i >= 0]][::7], np.linspace(0, 1, KNOTS)).astype(np.float32); kn.append(e); X.append(gauss(np.where(r >= 0, a[r], np.nan), e)); cols.append(f"{k}:{q}")
    return np.column_stack(X).astype(np.float32), cols, np.array(kn), g


def kinds(g, least=40):
    """One standing point for every street of a name, in names found in many places."""
    s = g[g.street.notna()].copy(); s["row"] = np.nonzero(g.street.notna().to_numpy())[0]; s["name"] = s.street.str.lower().str.replace(r"^the ", "", regex=True).str.replace(r"[^a-z ]", "", regex=True).str.strip(); s["k5"] = (s.x // 3000).astype(int) * 1000 + (s.y // 3000).astype(int); s = s.sample(frac=1, random_state=3).drop_duplicates(["name", "k5"]); n = s.name.value_counts(); s = s[s.name.isin(n.index[n >= least])]; s["big"] = (s.x // 100000).astype(int) * 100 + (s.y // 100000).astype(int); return s.reset_index(drop=True)


def learn(X, name, ridge=.03, dims=48):
    """Inside-kind and between-kind spread -> a space where the first is 1 in every direction and the second is psi."""
    u, inv, n = np.unique(name, return_inverse=True, return_counts=True); M = np.zeros((len(u), X.shape[1])); np.add.at(M, inv, X); M /= n[:, None]; R = X - M[inv]; W = R.T @ R / (len(X) - len(u)); mu = X.mean(0); w = np.minimum(n, 200.); C = (M - mu); B = (C * w[:, None]).T @ C / w.sum() - W * len(u) * 0 - W * (w / n).sum() / w.sum(); W = W + ridge * np.eye(len(W)) * np.trace(W) / len(W)
    L = np.linalg.cholesky(W); Li = np.linalg.inv(L); v, e = np.linalg.eigh(Li @ B @ Li.T); o = np.argsort(-v)[:dims]; return mu, (Li.T @ e[:, o]).astype(np.float32), np.maximum(v[o], 1e-4)


def score(Z, E, psi):
    """How much likelier each row of Z is if it is of the kind E shows than if it is any home."""
    n = len(E); m = E.mean(0); c = n * psi / (n * psi + 1); mean = c * m; var = psi / (n * psi + 1) + 1; return (-(Z - mean) ** 2 / (2 * var) - .5 * np.log(var) + Z ** 2 / (2 * (psi + 1)) + .5 * np.log(psi + 1)).sum(1)


def trial(X, s, bg, psi_dims=48, seeds=(1,), ns=(1, 3, 6), plain=False, per=150):
    """Names never seen in learning; examples from some 100 km squares, sought in the others, among 8,000 random homes there."""
    names = np.sort(s.name.unique()); out = {n: [] for n in ns}; rows = s.row.to_numpy(); big = s.big.to_numpy(); nm = s.name.to_numpy()
    for sd in seeds:
        rng = np.random.default_rng(sd); f = dict(zip(rng.permutation(names), np.arange(len(names)) % 4)); fold = np.array([f[k] for k in nm])
        for k in range(4):
            tr = fold != k
            if plain: mu, T, psi = X[bg[0]].mean(0), None, np.full(X.shape[1], 1.)
            else: mu, T, psi = learn(X[rows[tr]], nm[tr], dims=psi_dims)
            pr = (lambda v: v - mu) if T is None else (lambda v: (v - mu) @ T); Zb = pr(X[bg[0]]); Zs = pr(X[rows])
            for name in rng.permutation(names[[f[q] == k for q in names]])[:per]:
                i = np.nonzero(nm == name)[0]
                for n in ns:
                    for _ in range(1):
                        e = rng.choice(i, n, replace=False); far = ~np.isin(big[i], big[e]); t = i[far]; b = ~np.isin(bg[1], big[e])
                        if len(t) < 8: continue
                        E = Zs[e]; q = (lambda v: -((v - E.mean(0)) ** 2).sum(1)) if plain else (lambda v: score(v, E, psi)); a, r = q(Zs[t]), np.sort(q(Zb[b])); pos = np.searchsorted(r, a) / len(r); out[n].append((name, pos.mean(), (pos > .99).mean(), (pos > .9).mean()))
    return {n: pd.DataFrame(v, columns=["name", "auc", "top1", "top10"]).groupby("name")[["auc", "top1", "top10"]].mean() for n, v in out.items()}


def setup(d):
    """The streets and 8,000 random postcodes, kept in <dir>/alike_rows.npz so the parts of the test can run side by side."""
    f = Path(d) / "alike_rows.npz"
    if f.exists(): z = np.load(f, allow_pickle=True); return z["X"].astype(np.float32), list(z["cols"]), z["kn"], pd.read_parquet(d + "/alike_rows.parquet"), (z["b0"], z["b1"])
    g = pd.read_parquet(d + "/grain.parquet", columns=["postcode", "x", "y", "street"]); s = kinds(g); rng = np.random.default_rng(9); b = np.sort(rng.choice(len(g), 8000, replace=False)); big = ((g.x // 100000).astype(int) * 100 + (g.y // 100000).astype(int)).to_numpy(); need = np.unique(np.concatenate([s.row.to_numpy(), b])); X, cols, kn, g = table(d, need); s["row"] = np.searchsorted(need, s.row); bg = (np.searchsorted(need, b), big[b]); np.savez(f, X=X.astype(np.float16), cols=np.array(cols), kn=kn, b0=bg[0], b1=bg[1]); s.to_parquet(d + "/alike_rows.parquet"); return X, cols, kn, s, bg


def test(d, *which):
    X, cols, _, s, bg = setup(d); grp = np.array([c.split(":")[0] for c in cols]); say(s.name.nunique(), "names,", len(s), "streets;", len(cols), "facts"); res = {}; f = OUT / f"ALIKE{os.environ.get(chr(65) + "LIKE_PART", "")}.json"
    base = grp != "people"; sets = {"all": base, "all and people": np.ones(len(grp), bool), **{f"only {k}": grp == k for k in GROUPS}, **{f"without {k}": base & (grp != k) for k in GROUPS if k != "people"}}
    names = which or list(sets)
    for k in names:
        r = trial(X[:, sets[k]], s, bg); res[k] = {n: [round(float(v[c].mean()), 4) for c in ("auc", "top1", "top10")] for n, v in r.items()}; say(k, res[k])
        if k == "all": per = r[3].sort_values("auc"); say("best", per.tail(25).auc.round(3).to_dict()); say("worst", per.head(12).auc.round(3).to_dict()); r0 = trial(X[:, base], s, bg, plain=True); res["all, unweighted"] = {n: [round(float(v[c].mean()), 4) for c in ("auc", "top1", "top10")] for n, v in r0.items()}; say("unweighted", res["all, unweighted"])
        old = json.loads(f.read_text()) if f.exists() else {}; old.update(res); f.write_text(json.dumps(old, indent=1))


def fit(d):
    X, cols, kn, s, bg = setup(d); use = np.array([c.split(":")[0] != "people" for c in cols]); mu, T, psi = learn(X[s.row.to_numpy()][:, use], s.name.to_numpy()); np.savez(MODEL, mu=mu, T=T, psi=psi, knots=kn[use], cols=np.array(cols)[use]); say("fitted on", len(s), "streets of", s.name.nunique(), "names; psi", psi[:12].round(2))


if __name__ == "__main__":
    {"test": test, "fit": fit}[sys.argv[1]](*sys.argv[2:])
