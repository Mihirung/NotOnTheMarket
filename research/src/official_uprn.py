"""The Land Registry's own answer to which property a sale was, for sales it has published one for.

From 28 August 2026 HM Land Registry publishes, beside each month's Price Paid Data, a table of transaction to UPRN
(OGL; UPRNs contain OS data). This joins every month on offer to the yearly sale files and keeps our property key and
the UPRN: no address is written.

Writes research/data/uprn/official.parquet: key, uprn, ptype.      Usage: python research/src/official_uprn.py
"""
import datetime as dt
import io
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HOST = "https://price-paid-data.publicdata.landregistry.gov.uk/"
OUT = Path("research/data/uprn/official.parquet")
MONTHS = [("jan",), ("feb",), ("mar",), ("apr",), ("may",), ("jun", "june"), ("jul", "july"), ("aug",), ("sep", "sept"), ("oct",), ("nov",), ("dec",)]


def fetch(name):
    try:
        with urllib.request.urlopen(urllib.request.Request(HOST + name, headers={"User-Agent": "research-client/1.0"}), timeout=300) as r:
            return r.read()
    except urllib.error.HTTPError:
        return None


def main():
    today = dt.date.today(); U = []
    y, m = 2026, 8
    while (y, m) <= (today.year, today.month):
        for n in MONTHS[m - 1]:
            b = fetch(f"pp-uprn-lookup-{n}-{y}.csv")
            if b:
                U.append(pd.read_csv(io.BytesIO(b), header=None, names=["id", "uprn"], dtype={"id": str, "uprn": "Int64"})); break
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)
    if not U:
        print("no lookup could be read; keeping what is on disk"); return
    U = pd.concat(U).dropna().drop_duplicates("id"); parts = []
    for y in (today.year - 1, today.year):
        b = fetch(f"pp-{y}.csv")
        if b:
            d = pd.read_csv(io.BytesIO(b), header=None, usecols=[0, 3, 4, 7, 8, 14], names=["id", "pc", "ptype", "paon", "saon", "cat"], dtype=str, keep_default_na=False)
            parts.append(d[d.id.isin(U.id) & (d.cat == "A") & (d.ptype != "O")])
    P = pd.concat(parts).merge(U, on="id")
    k = P.pc.str.strip().str.upper() + "|" + P.paon.str.strip().str.upper() + "|" + P.saon.str.strip().str.upper()      # the key of build_dataset.py
    P = pd.DataFrame({"key": pd.util.hash_array(k.to_numpy(dtype=object)).astype("int64"), "uprn": P.uprn.astype("int64").to_numpy(), "ptype": P.ptype.to_numpy()})
    if OUT.exists():
        P = pd.concat([pd.read_parquet(OUT), P])
    P = P.drop_duplicates("key", keep="last"); P = P[~P.uprn.duplicated(keep=False)]
    OUT.parent.mkdir(parents=True, exist_ok=True); P.to_parquet(OUT, index=False); print(f"{len(P):,} homes with an official property number")


if __name__ == "__main__":
    main()
