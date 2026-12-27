"""The address of every home sold since 1995, for the private homes map (export_homes.py).

The tables the model reads keep only a coded key for each home. This reads the Land Registry's yearly Price Paid files again
and keeps, beside that key, the address as the register gives it. It is for the owner's own page and stays in a folder git
ignores. Price Paid Data is Open Government Licence; its addresses contain Royal Mail and Ordnance Survey data, which may be
shown for personal use or in a residential property price service, so check those terms before showing them any other way.

    python research/src/home_address.py           reads the years not on disk, and the last two again if reissued

Writes research/data/live/addresses/pp-<year>.parquet (key, own, line) and read.json: `own` is what tells the home apart
("Flat 2, 14" or "The Old Rectory"), `line` the rest ("Royal Crescent, Bath").
"""
import datetime as dt
import json
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://price-paid-data.publicdata.landregistry.gov.uk/pp-{y}.csv"
OUT = Path("research/data/live/addresses")
SMALL = {"And", "At", "By", "Cum", "De", "En", "In", "Le", "Next", "Of", "On", "Super", "The", "To", "Under", "Upon", "With", "Y", "Yr"}
KEEP = {"Ii": "II", "Iii": "III", "Iv": "IV", "Vi": "VI", "Vii": "VII", "Bt": "BT", "Hms": "HMS", "Raf": "RAF", "Rnli": "RNLI", "Uk": "UK"}


def proper(s):
    """FLAT 2B, THE LODGE, ST JOHN'S-ON-THE-HILL to Flat 2B, The Lodge, St John's-on-the-Hill."""
    out = re.sub(r"[A-Z][A-Z']*", lambda m: m[0] if m.start() and s[m.start() - 1].isdigit() else m[0][0] + m[0][1:].lower(), s)
    out = re.sub(r"\b(O|D)'([a-z])", lambda m: f"{m[1]}'{m[2].upper()}", out); out = re.sub(r"\bMc([a-z])", lambda m: "Mc" + m[1].upper(), out)
    out = re.sub(r"(?<=[^,][ -])([A-Z][a-z]*)(?=[ -])", lambda m: m[1].lower() if m[1] in SMALL else m[1], out)
    out = re.sub(r"(\d)(ST|ND|RD|TH)\b", lambda m: m[1] + m[2].lower(), out)
    return re.sub(r"\b[A-Z][a-z]+\b", lambda m: KEEP.get(m[0], m[0]), out)


def head(y):
    r = subprocess.run(["curl", "-sS", "--fail", "-I", "--retry", "4", "-A", "research-client/1.0", URL.format(y=y)], capture_output=True, text=True)
    return next((v.split(":", 1)[1].strip() for v in r.stdout.splitlines() if v.lower().startswith("last-modified:")), "")


def read(y):
    tmp = OUT / f"pp-{y}.csv.part"
    subprocess.run(["curl", "-sS", "--fail", "--retry", "4", "--retry-delay", "10", "-A", "research-client/1.0", "-o", str(tmp), URL.format(y=y)], check=True)
    try:
        d = pd.read_csv(tmp, header=None, usecols=[2, 3, 4, 7, 8, 9, 10, 11, 14], names=["date", "pc", "ptype", "paon", "saon", "street", "locality", "town", "cat"], dtype=str, keep_default_na=False)
    finally:
        tmp.unlink(missing_ok=True)
    d = d[(d.cat == "A") & (d.ptype != "O") & (d.pc.str.len() >= 5)].sort_values("date", kind="stable")
    for c in ("pc", "paon", "saon", "street", "locality", "town"):
        d[c] = d[c].str.strip().str.upper()
    k = d.pc + "|" + d.paon + "|" + d.saon                                                       # the key of build_dataset.py
    d["key"] = pd.util.hash_array(k.to_numpy(dtype=object)).astype("int64"); d = d.drop_duplicates("key", keep="last")
    loc = d.locality.where((d.locality != d.town) & (d.locality != d.street), "")
    own = np.where(d.saon != "", d.saon + ", " + d.paon, d.paon); line = d.street + ", " + loc + ", " + d.town
    line = line.str.replace(", , ", ", ", regex=False).str.strip(", ")
    c = pd.factorize(line); line = np.array([proper(v) for v in c[1]], dtype=object)[c[0]]
    c = pd.factorize(own); own = np.array([proper(v) for v in c[1]], dtype=object)[c[0]]
    pd.DataFrame({"key": d.key.to_numpy(), "own": pd.Categorical(own), "line": pd.Categorical(line)}).to_parquet(OUT / f"pp-{y}.parquet", index=False)
    print(f"{y}: {len(d):,} homes", flush=True)


def find(keys):
    """own and line for each key, from the home's latest sale."""
    keys = np.asarray(keys); o = np.argsort(keys); s = keys[o]; own, line = np.full(len(keys), "", object), np.full(len(keys), "", object); left = np.ones(len(keys), bool)
    for f in sorted(OUT.glob("pp-*.parquet"), reverse=True):
        t = pd.read_parquet(f); i = np.minimum(np.searchsorted(s, t.key.to_numpy()), len(s) - 1); i[s[i] != t.key.to_numpy()] = -1
        ok = i >= 0; r = o[i[ok]]; ok2 = left[r]; r = r[ok2]
        own[r] = t.own.astype(object).to_numpy()[ok][ok2]; line[r] = t.line.astype(object).to_numpy()[ok][ok2]; left[r] = False
    return own, line


def main():
    OUT.mkdir(parents=True, exist_ok=True); f = OUT / "read.json"; have = json.load(open(f)) if f.exists() else {}; this = dt.date.today().year; todo = {}
    for y in range(1995, this + 1):
        old = have.get(str(y)) if (OUT / f"pp-{y}.parquet").exists() else None
        if old is None or y >= this - 1:
            h = head(y)
            if h and h != old:
                todo[y] = h
    with Pool(3) as p:
        p.map(read, list(todo), chunksize=1)
    have.update({str(y): h for y, h in todo.items()}); json.dump(have, open(f, "w"), indent=1); print(f"{len(todo)} years read")


if __name__ == "__main__":
    main()
