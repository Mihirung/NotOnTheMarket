"""Data for the likely-seller map: every home in the top quarter for its chance of selling.

Reads the live scores (export_site_v5.py live) and writes, to a folder OUTSIDE the repository:

  districts.json    one record per postcode district, with counts by filter band, for the zoomed-out map
  areas.json        one record per postcode area: its bounding box and number of homes
  homes/<AREA>.json one record per postcode: [postcode, lat, lon, [chance x1000, type, value in GBP k,
                    year bought, price paid in GBP k, ... repeated for each home, highest chance first]]
  places.json       place names for the search box: [name, lat, lon, rank, nearest district]
  meta.json         the cut-off, averages and dates

A home is placed at the middle of its postcode: the sale records hold no position for a house, and no
address is written. Homes named in a deceased-estate notice are left out, so the map cannot reveal one.
The output holds home-level scores by postcode: it is for a private page, never the public site or the repo.

Usage: python research/src/export_seller_map.py <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

CACHE = Path("research/outputs/site5_cache")
BASE = Path("research/outputs/site5/base")
TYPES = "DSTF"
LONDON = "E EC N NW SE SW W WC BR CR EN HA IG KT RM SM TW UB".split()
CHANCE = [0, 50, 60, 70, 80, 100, 120, 150, 200]                      # x1000, lower edges of the filter's steps
PRICE = [0, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1500, 2000, 3000]   # GBP k, lower edges
OWNED = [0, 5, 10, 15, 20]                                            # years, lower edges


def labels():
    """Every place name on the live site's base map (OS Open Names): name, lat, lon, rank (1 city to 4 hamlet)."""
    rows = []
    for f in [BASE / "gb.json", *sorted((BASE / "sq").glob("*.json"))]:
        F = json.load(open(f)); o = F.get("o", [0, 0]); q = 10000
        rows += [(t[0].split(" / ")[0], (o[1] + t[2]) / q, (o[0] + t[1]) / q, t[3]) for t in F.get("t", [])]
    L = pd.DataFrame(rows, columns=["name", "lat", "lon", "rank"]).sort_values("rank")
    return L[~L.assign(a=L.lat.round(2), o=L.lon.round(2)).duplicated(["name", "a", "o"])].reset_index(drop=True)


def xy(lat, lon):
    return np.column_stack([np.asarray(lon) * 69.0, np.asarray(lat) * 111.2])       # km, near enough at these latitudes


def main(out):
    out = Path(out).resolve()
    assert Path.cwd().resolve() not in out.parents, "write outside the repository: this is home-level data"
    (out / "homes").mkdir(parents=True, exist_ok=True)
    live = json.load(open(CACHE / "live.json"))
    s = pd.read_parquet(CACHE / "scored_all.parquet", columns=["ptype", "tenure", "price", "p_sale", "notice", "est_value", "postcode", "unseen"])
    s = s[~s.notice & ~s.unseen]
    cut, mean, n_all = float(np.quantile(s.p_sale, .75)), float(s.p_sale.mean()), len(s)
    s = s[s.p_sale >= cut].copy()
    s["postcode"] = s.postcode.astype(str)
    g = pd.read_parquet("research/data/geo_postcode.parquet", columns=["postcode", "lat", "lon"])
    s = s.merge(g, on="postcode", how="left")
    lost = int(s.lat.isna().sum()); s = s[s.lat.notna()]
    s["c"] = np.round(s.p_sale * 1000).astype(int)
    s["t"] = s.ptype.map({k: i for i, k in enumerate(TYPES)}).astype(int)
    step = np.where(s.est_value >= 1e6, 10, 5)                        # an estimate: to the nearest 5k, or 10k over 1m
    s["v"] = (np.round(s.est_value / 1000 / step) * step).astype(int)
    s["y"] = (live["year"] - s.tenure).astype(int)
    s["k"] = np.maximum(1, np.round(s.price / 1000)).astype(int)
    s["district"] = s.postcode.str.rsplit(" ", n=1).str[0]
    s["area"] = s.district.str.extract(r"^([A-Z]+)")[0]
    now = int(live["scored_on"][:4])
    s["cell"] = ((np.searchsorted(CHANCE, s.c, "right") - 1) * len(TYPES) * len(PRICE) * len(OWNED)
                 + s.t * len(PRICE) * len(OWNED)
                 + (np.searchsorted(PRICE, s.v, "right") - 1) * len(OWNED)
                 + (np.searchsorted(OWNED, now - s.y, "right") - 1)).astype(int)
    s = s.sort_values(["area", "postcode", "c", "v"], ascending=[True, True, False, False], ignore_index=True)

    L = labels(); towns = L[L["rank"] <= 2]; lines = []
    mid = s.groupby("district")[["lat", "lon"]].mean()
    km, i = cKDTree(xy(towns.lat, towns.lon)).query(xy(mid.lat, mid.lon))
    nm = dict(zip(mid.index, towns.name.to_numpy()[i]))
    lond = mid[mid.index.str.extract(r"^([A-Z]+)")[0].isin(LONDON).to_numpy()]      # towns are sparse in London: use the neighbourhood
    near = L[L["rank"] <= 3]; km, i = cKDTree(xy(near.lat, near.lon)).query(xy(lond.lat, lond.lon))
    nm.update(zip(lond.index, near.name.to_numpy()[i]))
    km, i = cKDTree(xy(mid.lat, mid.lon)).query(xy(L.lat, L.lon))
    P = L.assign(near=mid.index.to_numpy()[i])[km < 9]                # places in England and Wales, with their nearest district
    pcs = s.drop_duplicates("postcode")                               # of two places with one name, the more built-up comes first
    P["around"] = cKDTree(xy(pcs.lat, pcs.lon)).query_ball_point(xy(P.lat, P.lon), 1.5, return_length=True, workers=4)
    P = P.assign(big=P["rank"].clip(upper=3)).sort_values(["big", "around"], ascending=[True, False])
    (out / "places.json").write_text("[\n" + ",\n".join(json.dumps([r.name_, round(r.lat, 4), round(r.lon, 4), int(r.rank_), r.near], ensure_ascii=False, separators=(",", ":"))
                                                       for r in P.rename(columns={"name": "name_", "rank": "rank_"}).itertuples()) + "\n]\n")
    for d, x in s.groupby("district"):
        cells, counts = np.unique(x.cell.to_numpy(), return_counts=True)
        flat = np.column_stack([np.diff(cells, prepend=0), counts]).ravel().tolist()
        lines.append(json.dumps([d, nm.get(d, ""), round(float(x.lat.mean()), 4), round(float(x.lon.mean()), 4), flat], separators=(",", ":")))
    (out / "districts.json").write_text("[\n" + ",\n".join(lines) + "\n]\n")

    boxes = []
    for a, x in s.groupby("area"):
        rows = []
        vals = x[["c", "t", "v", "y", "k"]].to_numpy()
        starts = np.flatnonzero(np.r_[True, x.postcode.to_numpy()[1:] != x.postcode.to_numpy()[:-1]])
        pc, la, lo = x.postcode.to_numpy()[starts], x.lat.to_numpy()[starts], x.lon.to_numpy()[starts]
        for i, b in enumerate(np.r_[starts[1:], len(x)]):
            rows.append(json.dumps([pc[i], round(float(la[i]), 5), round(float(lo[i]), 5), vals[starts[i]:b].ravel().tolist()], separators=(",", ":")))
        (out / "homes" / f"{a}.json").write_text("[\n" + ",\n".join(rows) + "\n]\n")
        boxes.append([a, *[round(float(v), 4) for v in (la.min(), lo.min(), la.max(), lo.max())], len(x)])
    (out / "areas.json").write_text("[\n" + ",\n".join(json.dumps(b, separators=(",", ":")) for b in boxes) + "\n]\n")
    meta = {"homes": len(s), "scored": n_all, "cut": round(cut, 4), "mean": round(mean, 4), "year": now, "scored_on": live["scored_on"],
            "sales_to": live["sales_to"], "chance": CHANCE, "price": PRICE, "owned": OWNED, "types": TYPES,
            "by_chance": np.bincount(np.searchsorted(CHANCE, s.c, "right") - 1, minlength=len(CHANCE)).tolist()}
    json.dump(meta, open(out / "meta.json", "w"))
    print(meta); print("no position for", lost, "| districts", len(lines), "| areas", len(boxes))


if __name__ == "__main__":
    main(sys.argv[1])
