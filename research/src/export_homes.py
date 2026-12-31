"""Data for the homes map: every home in the top quarter for its chance of selling, with what the map filters on.

Reads the live scores (export_site_v5.py live), home_uprn.py's answer to which property each home is, and the
house-by-house and neighbourhood tables, and writes to a folder git ignores:

  h/<AREA>.json     one object of columns, which packs a third smaller than a record a home:
                      by postcode: pc; a, o (lat and lon x100,000, each as the step from the one before); n (homes there);
                             f, twelve columns: view and light flags (most homes there), clean-air step, open-space step, crime quarter,
                             then km x10 to a good primary, good secondary, station, park, pub, GP and water,
                             then the share of the sector's homes sold in the past five years (%);
                             L and H: the streets and towns used there, then each home's number or name in the order below, joined by
                             "~", with "1|" first where it is not on the first line (home_address.py)
                      by home, likeliest first in each postcode: h, nine columns: chance x1000, type, predicted price GBP k
                             (price_model.py), year bought, price paid GBP k, energy certificate since bought (0 no, 1 on this home,
                             2 one here that is probably its own, 16 and up: one for a sale at least a year ago, in 2000 plus this, and not sold since), floor area m2, plot m2 (home_size.py; below zero where it is an
                             estimate, 0 where there is none), and for an estimated plot how many per cent bigger one in five would be;
                             own: a string, 1 where the home is on its own house
                      by home on its own house: la, lo (from the postcode's, in 1e-5 degree) and of, its own flags
  districts.json    counts by filter band for each postcode district, for the zoomed-out map
  sample.json       a weighted sample of homes with everything above, for zoomed-out counts of the other filters
  homes.json        areas with their boxes, the cut-offs and the dates;   towns.json   names for the search box

A home is put on its own house where home_uprn.py or a planning record settles which it is; otherwise at the middle of its postcode. Homes named in a deceased-estate notice are in, at the chance they score; those with no sale on record are not, as there is no price to start from.
The output holds addresses and home-level scores: it is for a private page, never the repo.

Usage: python research/src/export_homes.py <out_dir>
"""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyproj import Transformer
from scipy.spatial import cKDTree

import home_address
import home_place
import home_size

CACHE = Path("research/outputs/site5_cache")
SITE = Path("research/outputs/site5")
SIG = "research/data/signals/{}_postcode.parquet"
TYPES = "DSTF"
LONDON = "E EC N NW SE SW W WC BR CR EN HA IG KT RM SM TW UB".split()
CHANCE = [0, 50, 60, 70, 80, 100, 120, 150, 200]                      # x1000, lower edges of the filter's steps
PRICE = [0, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1500, 2000, 3000]   # GBP k, lower edges
OWNED = [0, 3, 8, 15, 25]                                             # years, lower edges
FLAGS = ["long", "water", "hills", "private", "evening", "swgarden", "lightback", "lightfront", "wintersun", "extend", "loftok", "historic"]
KM = [("now", "km_primary_good"), ("now", "km_secondary_good"), ("access", "km_rail"), ("amenity", "km_park"), ("amenity", "km_pub"), ("geo", "km_gp"), ("amenity", "km_blue")]
TO_LL = Transformer.from_crs(27700, 4326, always_xy=True)


def labels(both=False):
    """Every place name on the site's base map (OS Open Names): name, lat, lon, rank (1 city to 4 hamlet). `both`: a place with a
    name in two languages is listed under each."""
    rows = []
    for f in [SITE / "base/gb.json", *sorted((SITE / "base/sq").glob("*.json"))]:
        F = json.load(open(f)); o = F.get("o", [0, 0]); q = 10000
        rows += [(n, (o[1] + t[2]) / q, (o[0] + t[1]) / q, t[3]) for t in F.get("t", []) for n in (t[0].split(" / ") if both else t[0].split(" / ")[:1])]
    L = pd.DataFrame(rows, columns=["name", "lat", "lon", "rank"]).sort_values("rank")
    return L[~L.assign(a=L.lat.round(2), o=L.lon.round(2)).duplicated(["name", "a", "o"])].reset_index(drop=True)


def xy(lat, lon):
    return np.column_stack([np.asarray(lon) * 69.0, np.asarray(lat) * 111.2])       # km, near enough at these latitudes


def flag_bits(H):
    """The site's view, light and building flags (export_site_v4/5) as one number for each house."""
    winter = np.maximum(H.winter_front, H.winter_back)
    f = [H.has_long, H.has_water, H.has_hills, H.has_private, H.has_evening, H.has_swgarden, H.light_back >= 5, H.light_front >= 5, winter >= 2,
         (H.pd_rear_m.fillna(0) > 0) | H.pd_loft.fillna(False).astype(bool), H.pd_loft, H.in_conservation.fillna(False).astype(bool) | H.listed.fillna(False).astype(bool)]
    return np.column_stack([v.fillna(False).to_numpy(dtype=bool) for v in f])


def steps(v, cuts):
    """How many of the site's named steps a value passes: 0 none, 4 the strictest."""
    return sum((v <= c).to_numpy().astype(int) for c in cuts)


def by_planning(s):
    """Homes whose planning application gives the position: an address point in the home's postcode, within 1.5 m. Refused
    if two properties share the spot, or if it is the postcode's own centre, which says nothing about the house."""
    A = pq.read_table("research/data/planning/applications.parquet", columns=["key", "location_x", "location_y"])
    A = A.filter(pc.is_in(A["key"], value_set=pa.array(s.key.unique(), type=A.schema.field("key").type))).to_pandas().dropna()
    A["E"], A["N"] = Transformer.from_crs(4326, 27700, always_xy=True).transform(A.location_x.to_numpy(), A.location_y.to_numpy())
    A["spot"] = A.E.round().astype("int64") * 10_000_000 + A.N.round().astype("int64")
    A = A[A.groupby("spot").key.transform("nunique") == 1].drop_duplicates(["key", "spot"])
    one = s[~s.key.duplicated(keep=False)]; A = A.merge(pd.DataFrame({"key": one.key, "i": one.index, "pc": one.postcode}), on="key")
    g = pd.read_parquet("research/data/geo_postcode.parquet", columns=["postcode", "lat", "lon"]).set_index("postcode").reindex(A.pc)
    ce, cn = Transformer.from_crs(4326, 27700, always_xy=True).transform(g.lon.to_numpy(), g.lat.to_numpy()); A = A[np.hypot(A.E - ce, A.N - cn) > 3]
    H = pq.read_table("research/data/ew_positions.parquet", columns=["x", "y", "postcode", "uprn"])
    H = H.filter(pc.is_in(pc.cast(H["postcode"], pa.string()), value_set=pa.array(A.pc.unique()))).to_pandas(); H["postcode"] = H.postcode.astype(str)
    d, i = cKDTree(H[["x", "y"]].to_numpy() + .5).query(A[["E", "N"]].to_numpy()); A["d"] = d
    A["x"], A["y"], A["hp"] = H.x.to_numpy()[i], H.y.to_numpy()[i], H.postcode.to_numpy()[i]; A["uprn"] = H.uprn.to_numpy()[i]
    return A[(A.d <= 1.5) & (A.hp == A.pc)].sort_values("d").drop_duplicates("i").set_index("i")


def tidy(m2, estimate):
    """A size as people read it: an estimate to about two figures, a measured plot to 10 m2 from 1,000 and 100 from 10,000."""
    v = np.nan_to_num(np.asarray(m2, float)); step = np.where(v >= 10_000, 1000 if estimate else 100, np.where(v >= 1000, 100 if estimate else 10, np.where(v >= 200, 10, 5) if estimate else 1))
    return (np.round(v / step) * step).astype(int)


def dump(path, rows):
    path.write_text("[\n" + ",\n".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) for r in rows) + "\n]\n")


def dump_columns(path, d):
    path.write_text("{" + ",\n".join(json.dumps(k) + ":" + json.dumps(v, separators=(",", ":"), ensure_ascii=False) for k, v in d.items()) + "}\n")


def main(out):
    out = Path(out).resolve()
    if Path.cwd().resolve() in out.parents:                           # home-level data: only where git will not pick it up
        assert subprocess.run(["git", "check-ignore", "-q", str(out / "h/x.json")]).returncode == 0, "write to a folder git ignores"
    (out / "h").mkdir(parents=True, exist_ok=True)
    live = json.load(open(CACHE / "live.json")); now = int(live["scored_on"][:4])
    s = pd.read_parquet(CACHE / "scored_all.parquet", columns=["ptype", "tenure", "price", "p_sale", "est_value", "postcode", "unseen"])
    own = pd.read_parquet(CACHE / "home_uprn.parquet"); assert len(own) == len(s), "run home_uprn.py again: the scores have changed"
    s["uprn"], s["how"], s["z"], s["key"] = own.uprn.to_numpy(), own.how.to_numpy(), own.cert24.to_numpy(), own.key.to_numpy(); del own
    u = pd.read_parquet(CACHE / "unused_certificate.parquet").drop_duplicates("key").set_index("key").year; y = u.reindex(s.key).fillna(0).to_numpy("int16"); s["z"] = np.where(y >= 2010, y - 2000, s.z.to_numpy()).astype("int8"); print("got ready for sale, not sold since", int((s.z > 9).sum())); del u, y
    pr = pd.read_parquet(CACHE / "price.parquet"); assert len(pr) == len(s) and (pr.key.to_numpy() == s.key.to_numpy()).all(), "run price_model.py price again: the scores have changed"
    s["est_value"] = pr.price.to_numpy(); del pr
    z = pd.read_parquet(CACHE / "home_size.parquet"); assert len(z) == len(s) and (z.key.to_numpy() == s.key.to_numpy()).all(), "run home_size.py again: the scores have changed"
    s["m2"], s["plot"], s["plot_hi"], s["m2_how"], s["plot_how"] = (z[c].to_numpy() for c in ("m2", "plot", "plot_hi", "m2_how", "plot_how")); del z
    s = s[~s.unseen]
    cut, mean, n_all, known = float(np.quantile(s.p_sale, .75)), float(s.p_sale.mean()), len(s), float((s.uprn >= 0).mean())
    # how often homes change hands: the share of each postcode sector's homes bought in the past five years
    cats = s.postcode.cat.categories; sec = pd.factorize(cats.str[:-2])[0][s.postcode.cat.codes]
    n_sec = np.bincount(sec); t5 = np.bincount(sec, weights=s.tenure <= 5) / n_sec
    order = np.argsort(t5); w = np.cumsum(n_sec[order]) / n_sec.sum(); fast = [int(round(100 * t5[order][np.searchsorted(w, q)])) for q in (.2, .4, .6, .8)]
    s["turn"] = np.round(100 * t5[sec]).astype(int)
    s = s[s.p_sale >= cut].copy(); s["postcode"] = s.postcode.astype(str)
    s["area"] = s.postcode.str.extract(r"^([A-Z]+)")[0]

    # neighbourhood facts, by postcode
    G = pd.read_parquet("research/data/geo_postcode.parquet", columns=["postcode", "lat", "lon", "nox", "pc_within_1km", "km_gp"])
    G = G[G.postcode.isin(s.postcode.unique())].set_index("postcode")
    for t, cols in {"now": ["km_primary_good", "km_secondary_good", "crime_all"], "access": ["km_rail"], "amenity": ["km_park", "km_pub", "km_blue"]}.items():
        d = pd.read_parquet(SIG.format(t), columns=["postcode", *cols]); d["postcode"] = d.postcode.astype(str); G = G.join(d.set_index("postcode"))
    site = json.load(open(SITE / "site_data.json")); crime = json.load(open(SITE / "sectors.json"))["national"]["crime"]
    G["air"] = steps(G.nox, [site["nox_national"][k] for k in ("0.75", "0.5", "0.25", "0.1")])
    G["open"] = steps(G.pc_within_1km, [site["density_national"][k] for k in ("0.75", "0.5", "0.25", "0.1")])
    G["crime"] = np.where(G.crime_all.isna(), 0, np.searchsorted([crime["0.25"], crime["0.5"], crime["0.75"]], G.crime_all.fillna(0), "right") + 1)
    near = [c for _, c in KM]
    G[near] = np.minimum(np.round(G[near].fillna(99) * 10), 990).astype(int)
    s = s[s.postcode.isin(G.index[G.lat.notna()])]

    # the homes whose own property is known: where it stands. Its postcode already agrees (home_place.py); this only guards against a postcode that has moved
    u = s.uprn[s.uprn >= 0]; u = u[~u.duplicated(keep=False)]
    P = pq.read_table("research/data/ew_positions.parquet", columns=["x", "y", "uprn"])
    P = P.filter(pc.is_in(P["uprn"], value_set=pa.array(u.to_numpy(), type=P.schema.field("uprn").type))).to_pandas()
    P = pd.DataFrame({"i": u.index, "uprn": u.to_numpy()}).merge(P, on="uprn").set_index("i")
    g = G.loc[s.postcode.reindex(P.index), ["lat", "lon"]]; ce, cn = Transformer.from_crs(4326, 27700, always_xy=True).transform(g.lon.to_numpy(), g.lat.to_numpy()); far = np.hypot(P.x - ce, P.y - cn); print("from the postcode's centre, m:", np.percentile(far, [50, 90, 99, 99.9]).round().tolist(), f"left out as over 2 km: {(far > 2000).sum():,}"); P = P[far <= 2000]
    Q = by_planning(s)                                                # a second, independent way to the same answer
    both = P.index.intersection(Q.index); both = both[s.how[both] == 2]; same = np.hypot(P.x[both] - Q.x[both], P.y[both] - Q.y[both]) <= 2
    when_ = pd.cut(live["year"] - s.tenure[both], [2000, 2014, 2019, 2023, 2030]); print(f"by property number {len(P):,}, by planning record {len(Q):,}; matched homes also in planning {len(both):,}, same house {same.mean():.1%};",
          "by year bought", same.groupby(when_, observed=True).agg(["mean", "size"]).round(3).to_dict("index"))
    s.loc[both[~same], "uprn"] = -1; P = pd.concat([P[["x", "y"]].drop(both[~same]), Q.loc[Q.index.difference(P.index), ["x", "y"]]])      # where they disagree, neither
    P = P[~P.duplicated(keep=False)]
    s["x"], s["y_"] = P.x.reindex(s.index), P.y.reindex(s.index)
    q = Q.uprn.reindex(P.index.difference(both).intersection(Q.index)); q = q[s.how[q.index] == 0].astype("int64"); a, b = home_size.measured(q.to_numpy())      # placed by planning alone: its own sizes
    g = np.isfinite(a); s.loc[q.index[g], "m2"], s.loc[q.index[g], "m2_how"] = a[g].astype("float32"), 1; g = np.isfinite(b) & (s.ptype[q.index] != "F").to_numpy(); s.loc[q.index[g], "plot"], s.loc[q.index[g], "plot_how"] = b[g].astype("float32"), 1

    s["c"] = np.round(s.p_sale * 1000).astype(int)
    s["t"] = s.ptype.map({k: i for i, k in enumerate(TYPES)}).astype(int)
    step = np.where(s.est_value >= 1e6, 10, 5)                        # an estimate: to the nearest 5k, or 10k over 1m
    s["v"] = (np.round(s.est_value / 1000 / step) * step).astype(int)
    s["y"] = (live["year"] - s.tenure).astype(int)
    s["k"] = np.maximum(1, np.round(s.price / 1000)).astype(int)
    s["district"] = s.postcode.str.rsplit(" ", n=1).str[0]
    s["cell"] = ((np.searchsorted(CHANCE, s.c, "right") - 1) * len(TYPES) * len(PRICE) * len(OWNED) + s.t * len(PRICE) * len(OWNED)
                 + (np.searchsorted(PRICE, s.v, "right") - 1) * len(OWNED) + (np.searchsorted(OWNED, now - s.y, "right") - 1)).astype(int)
    s = s.sort_values(["area", "postcode", "c", "v"], ascending=[True, True, False, False], ignore_index=True)
    ll = s.x.notna().to_numpy(); s["la"], s["lo"] = np.nan, np.nan
    lo, la = TO_LL.transform(s.x[ll].to_numpy() + .5, s.y_[ll].to_numpy() + .5); s.loc[ll, "la"], s.loc[ll, "lo"] = la, lo

    # area by area: the flags of every house, most homes' flags for each postcode, and the home's own where it is known
    place = ["air", "open", "crime", *near]; boxes, bits = [], 1 << np.arange(len(FLAGS)); s["own"], s["most"] = -1, 0
    for a, x in s.groupby("area"):
        f = CACHE / f"houses/{a}.parquet"
        H = pd.read_parquet(f, columns=["x", "y", "postcode", "n_uprn", "has_long", "has_water", "has_hills", "has_private", "has_evening", "has_swgarden", "light_back",
                                        "light_front", "winter_front", "winter_back", "pd_rear_m", "pd_loft", "in_conservation", "listed"])
        B = flag_bits(H); H["bits"] = B @ bits; ph = H.postcode.astype(str); ids, names_ = pd.factorize(ph); wt = H.n_uprn.to_numpy(float)
        share = np.column_stack([np.bincount(ids, weights=B[:, j] * wt) for j in range(len(FLAGS))]) / np.bincount(ids, weights=wt)[:, None]
        most = pd.Series((share > .5) @ bits, index=names_)
        s.loc[x.index, "most"] = most.reindex(x.postcode).fillna(0).to_numpy(int)
        o = x[x.x.notna()]
        own = H.drop_duplicates(["x", "y"]).set_index(["x", "y"]).bits.reindex(pd.MultiIndex.from_arrays([o.x.astype(int), o.y_.astype(int)])).to_numpy()
        s.loc[o.index, "own"] = np.nan_to_num(own, nan=-1).astype(int)
    s["no"], s["line"] = home_address.find(s.key.to_numpy()); print(f"with an address {(s.no != '').mean():.2%}")
    gone = s.own < 0; s.loc[gone, ["la", "lo"]] = np.nan
    for c, how in (("m2", "m2_how"), ("plot", "plot_how")):           # measured only where the home is on its own house, or is a flat we know (flats share a point, so most have no pin)
        mine = (~gone | (s.ptype == "F") & (s.uprn >= 0)) & (s[how] == 1); s[c[0] + "_"] = np.where(mine, tidy(s[c], False), -tidy(s[c], True))
    s["up"] = np.where((s.p_ < 0) & (s["plot"] > 0), np.clip(np.round((s.plot_hi / s["plot"].clip(lower=1) - 1) * 20) * 5, 0, 990), 0).astype(int); COL = ["c", "t", "v", "y", "k", "z", "m_", "p_", "up"]
    for a, x in s.groupby("area"):
        pcs = x.postcode.to_numpy(); st = np.flatnonzero(np.r_[True, pcs[1:] != pcs[:-1]]); g = G.loc[pcs[st]]; n = np.diff(np.r_[st, len(x)]); here = np.repeat(np.arange(len(st)), n); num, line = x.no.to_numpy(), x.line.to_numpy()
        A, O = np.round(g.lat.to_numpy() * 1e5).astype(int), np.round(g.lon.to_numpy() * 1e5).astype(int); o = np.flatnonzero(x.own.to_numpy() >= 0); L_, H_ = [], []
        for q, b in zip(st, st + n):
            ln = line[q:b]; lines = [v for v, _ in Counter(ln.tolist()).most_common()]; L_.append(lines); H_.append("~".join(v if w == lines[0] else f"{lines.index(w)}|{v}" for v, w in zip(num[q:b], ln)))
        dump_columns(out / "h" / f"{a}.json", {"pc": pcs[st].tolist(), "a": np.diff(A, prepend=0).tolist(), "o": np.diff(O, prepend=0).tolist(), "n": n.tolist(),
                                               "f": [x.most.to_numpy()[st].tolist(), *(g[c].to_numpy(int).tolist() for c in place), x.turn.to_numpy()[st].tolist()], "h": [x[c].to_numpy(int).tolist() for c in COL],
                                               "own": "".join(np.where(x.own.to_numpy() >= 0, "1", "0")), "la": np.round(x.la.to_numpy()[o] * 1e5 - A[here[o]]).astype(int).tolist(), "lo": np.round(x.lo.to_numpy()[o] * 1e5 - O[here[o]]).astype(int).tolist(),
                                               "of": x.own.to_numpy()[o].astype(int).tolist(), "L": L_, "H": H_})
        boxes.append([a, *[round(float(v), 4) for v in (g.lat.min(), g.lon.min(), g.lat.max(), g.lon.max())], len(x)])

    s = s.join(G[["lat", "lon", *place]], on="postcode")
    L = labels(); towns = L[L["rank"] <= 2]; mid = s.groupby("district")[["lat", "lon"]].mean(); dist = list(mid.index)
    _, i = cKDTree(xy(towns.lat, towns.lon)).query(xy(mid.lat, mid.lon)); nm = dict(zip(mid.index, towns.name.to_numpy()[i]))
    lond = mid[mid.index.str.extract(r"^([A-Z]+)")[0].isin(LONDON).to_numpy()]      # towns are sparse in London: use the neighbourhood
    hood = L[L["rank"] <= 3]; _, i = cKDTree(xy(hood.lat, hood.lon)).query(xy(lond.lat, lond.lon)); nm.update(zip(lond.index, hood.name.to_numpy()[i]))
    rows = []
    for d, x in s.groupby("district"):
        cells, counts = np.unique(x.cell.to_numpy(), return_counts=True)
        rows.append([d, nm[d], round(float(x.lat.mean()), 4), round(float(x.lon.mean()), 4), np.column_stack([np.diff(cells, prepend=0), counts]).ravel().tolist()])
    dump(out / "districts.json", rows)
    km, i = cKDTree(xy(mid.lat, mid.lon)).query(xy(L.lat, L.lon))
    P = L.assign(near=mid.index.to_numpy()[i])[km < 9]; pcs = s.drop_duplicates("postcode")    # of two places with one name, the more built-up comes first
    P["around"] = cKDTree(xy(pcs.lat, pcs.lon)).query_ball_point(xy(P.lat, P.lon), 1.5, return_length=True, workers=4)
    P = P.assign(big=P["rank"].clip(upper=3)).sort_values(["big", "around"], ascending=[True, False])
    dump(out / "towns.json", [[n, round(a, 4), round(o, 4), int(r), d] for n, a, o, r, d in zip(P.name, P.lat, P.lon, P["rank"], P.near)])

    rng = np.random.default_rng(7); w = np.where(s.c >= 100, 1, np.where(s.c >= 80, 5, 40)); k = s[rng.random(len(s)) < 1 / w].copy(); k["w"] = w[k.index]
    k["d"] = k.district.map({d: i for i, d in enumerate(dist)}); k["a"], k["o"] = (k.lat * 1000).round().astype(int), (k.lon * 1000).round().astype(int)
    cols = ["d", "a", "o", "w", "most", *place, "turn", "c", "t", "v", "y", "k", "z", "own", "m_", "p_", "up"]
    dump(out / "sample.json", k[cols].astype(int).to_numpy().tolist())
    R = json.load(open(home_place.REPORT)); T = R["shared_out"]
    meta = {"homes": len(s), "scored": n_all, "cut": round(cut, 4), "mean": round(mean, 4), "year": now, "scored_on": live["scored_on"], "sales_to": live["sales_to"], "notices_to": live["notices_to"],
            "exact": int((s.own >= 0).sum()), "price": json.load(open("research/outputs/lab/price.json"))["page"], "placed": {"homes": T["homes"], "share": T["placed"], "right": T["placed_right"], "plot": T["plot"]["within_20"], "plots": T["plot"]["homes"], "floor": T["floor"]["within_20"], "acre": R["large_plots"]["at_4000"]},
            "sized": {"floor": int((s.m_ > 0).sum()), "plot": int((s.p_ > 0).sum()), "no_floor": int((s.m_ == 0).sum()), "no_plot": int(((s.p_ == 0) & (s.ptype != "F")).sum())}, "fast": fast, "by_chance": np.bincount(np.searchsorted(CHANCE, s.c, "right") - 1, minlength=len(CHANCE)).tolist(), "areas": boxes}
    json.dump(meta, open(out / "homes.json", "w"), separators=(",", ":"))
    print({k: v for k, v in meta.items() if k != "areas"}); print(f"property known: {known:.1%} of all homes, {(s.uprn >= 0).mean():.1%} of these; on their own house {(s.own >= 0).mean():.1%}; by type",
          s.assign(e=s.own >= 0).groupby("t").e.mean().round(3).tolist(), "| certificates", np.bincount(np.minimum(s.z, 3), minlength=4).tolist(), "| sample", len(k))


if __name__ == "__main__":
    main(sys.argv[1])
