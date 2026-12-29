"""The shortlist from window_match.py, scored on what the windows see.

Same measures, weights and tolerances as like_this_house_rank.py, but with the
real window view of every finalist and of the chosen house, all measured alike.

Usage: python like_this_house_final.py <folder of wm_*.parquet> <chosen house's file name> <out.parquet>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "research/src")
import like_this_house_rank as R  # noqa: E402


def main(folder, mine, out):
    F = Path(folder); t = pd.concat([pd.read_parquet(p) for p in F.glob("wm_*.parquet") if p.name != mine], ignore_index=True).drop_duplicates("uprn"); me = pd.read_parquet(F / mine)
    a = pd.concat([me, t], ignore_index=True)
    v = pd.DataFrame(dict(water=a.w_water, sea=a.w_sea, across=a.w_across, ground=a.ground, u_open=a.w_open, u_longest_km=a.w_far_km, faces=a.w_faces, storeys=a.storeys, light_m=a.light_m, castle_m=a.w_cas_m), index=a.index)
    f = v.iloc[0]; d = R.first_pass(v, f)
    d["shore_m"] = (a.shore_m - a.shore_m[0]) / R.MEASURES["shore_m"][1]
    d["town"] = (np.log10(a.w_town + 10) - np.log10(a.w_town[0] + 10)) / R.MEASURES["town"][1] * 2
    d["front"] = (np.log1p(a.front_n) - np.log1p(a.front_n[0])) / R.MEASURES["front"][1]
    d["homes"] = np.where(a.homes <= 1, 0, 2); d["alone"] = np.where(a.alone == a.alone[0], 0, 1.5)
    a["final"] = R.total(d); a = a.join(d.add_prefix("f_")); a.to_parquet(out); pd.set_option("display.width", 260)
    g = a.iloc[1:].sort_values("final", ascending=False); g["place"] = (g.x // 5000).astype(int).astype(str) + "_" + (g.y // 5000).astype(int).astype(str)
    print(len(g)); print(a.head(1)[[c for c in SHOW if c in a]].round(2).to_string(index=False)); print(g.head(14)[[c for c in SHOW if c in g]].round(2).to_string(index=False)); print(g.drop_duplicates("place").head(14)[[c for c in SHOW if c in g]].round(2).to_string(index=False))


SHOW = ["postcode", "x", "y", "final", "like0", "w_water", "w_sea", "w_across", "w_faces", "ground", "shore_m", "w_town", "w_cas", "w_cas_m", "front_n", "alone", "homes", "storeys", "w_open", "w_far_km"]
if __name__ == "__main__":
    main(*sys.argv[1:])
