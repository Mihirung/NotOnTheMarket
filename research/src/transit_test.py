"""The timetable planner against the government's own public-transport times.

  python research/src/transit_test.py research/data/travel/city.npz research/data/travel/cities.json
Times from a sample of neighbourhoods to the nearest city centre (JTS0930, 2015): mostly buses, and not used to make anything here."""
import glob
import json
import sys
import time

import numpy as np
import pandas as pd
import transit_times as T
from pyproj import Transformer
from road_speeds import report

obs, cities = sys.argv[1:]; t = time.time(); o = np.load(obs); q = json.load(open(cities)); G = Transformer.from_crs(4326, 27700, always_xy=True)
g = pd.read_parquet("research/data/geo_postcode.parquet", columns=["lsoa", "lon", "lat"]).groupby("lsoa").median().reindex(o["ls"]); ok = g.lon.notna().to_numpy(); H = np.column_stack(G.transform(g.lon.fillna(0).to_numpy(), g.lat.fillna(50).to_numpy())); C = np.column_stack(G.transform([c[2] for c in q], [c[1] for c in q])); km = np.hypot(H[:, None, 0] - C[None, :, 0], H[:, None, 1] - C[None, :, 1]).min(1) / 1000
pick = np.random.default_rng(2).permutation(np.flatnonzero(ok & np.isfinite(o["pt"]) & (km < 25)))[:4000]; r = np.load(T.D + "rail.npz"); st = np.column_stack(G.transform(r["lon"], r["lat"])); P, hops = T.join(sorted(glob.glob(T.D + "morning_*.npz"))); print(f"ready ({time.time() - t:.0f} s)"); y = o["pt"][pick]; k = km[pick]
old = np.minimum(8 + k * 1.35 / 16 * 60, k * 1.3 / 4.8 * 60); CLEAR = "Birmingham Liverpool Newcastle Norwich Nottingham Plymouth Exeter York Hull Leicester Oxford Cambridge Bristol Southampton Portsmouth Brighton Sheffield Leeds Gloucester Peterborough Stoke Coventry Sunderland".split()
# the official list of cities is not published with the table: these are ones that must be on it, with no other large town nearer
near = np.hypot(H[pick][:, None, 0] - C[None, :, 0], H[pick][:, None, 1] - C[None, :, 1]).argmin(1); clear = np.isin(np.array([c[0] for c in q])[near], CLEAR) & (k < 15); y = np.where(clear, y, np.nan); report("the formula used until now", old, y)
B = T.run(P, hops, np.concatenate([C, st]), np.concatenate([H[pick], st]), say=False); bus = B[:len(C), :len(pick)].min(0) / 10; report(f"buses, trams, tube and walking ({time.time() - t:.0f} s)", bus, y)
full = T.with_trains(B[:len(C)], B[len(C):], B[:len(C), len(pick):].copy(), np.minimum(r["T"] * 10, 10**6).astype("int32"), 24)[:, :len(pick)].min(0) / 10; report(f"and trains ({time.time() - t:.0f} s)", full, y)
for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 15)): s = (k >= lo) & (k < hi); report(f"    {lo} to {hi} km", full[s], y[s])
d = pd.DataFrame({"city": np.array([c[0] for c in q])[near], "r": full / y, "ours": full, "official": y})[clear & (k > 2)]
z = d.groupby("city").agg(r=("r", "median"), ours=("ours", "median"), official=("official", "median"), n=("r", "size")).sort_values("r").round(2); print(z.to_string())
np.savez(T.D + "check_pt.npz", pick=pick, full=full, bus=bus, y=y, km=k)
