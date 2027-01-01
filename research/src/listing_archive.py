"""Homes that were on the market, from the web addresses of estate agents' own pages.

Nobody gives away listing history, but many agents name a property's page after its address (.../property/12-high-street-ab1-2cd/),
and Common Crawl, a public archive of the web, keeps an index of every page it saw and when. So the index alone, without opening a
page, says that an agent had this home on its site on that day. Nothing is asked of any agent's site or property portal: portals are
left out, because their terms and their rights in their databases do not allow it. Only the page's address, its site and the date are read.

It sees a small share of listings, those whose address is in the page's address and that the archive happened to visit. A page can stay
up after a sale, and a page may be about a letting where its address does not say so.

    python listing_archive.py homes <folder>                    every home's address as a page would write it (3 minutes, once per new sales)
    python listing_archive.py match <folder> <folder of crawls> which home each page is about: <folder>/seen.parquet
    python listing_archive_index.py <folder of crawls> <crawl> ...   first: reads the index itself, one file per crawl

Everything it writes is home-level and stays out of git. Common Crawl's terms leave the rights of the sites it copied with those sites
and advise legal advice before commercial use; they also bar using the service to send unsolicited mail. PYTHONPATH=research/src.
"""
import glob
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

T0 = time.time(); SHORT = {"rd": "road", "ave": "avenue", "av": "avenue", "cres": "crescent", "gdns": "gardens", "gdn": "gardens", "cl": "close", "dr": "drive", "ln": "lane", "terr": "terrace", "sq": "square", "pl": "place"}
LET = r"(?i)to-?let|to-?rent|for-?rent|letting|/rent|-rent[-/]|/let/|rental|student|short-?let|per-month|pcm"; TRADE = r"(?i)commercial|retail|office|industrial|warehouse|business|land-for|garage|parking|hotel|holiday|cottages/|restaurant|planning|company|companies|charity|school|sold-prices|house-?prices|epc|council-?tax|street-?check"
PART = {"flat", "apartment", "apt", "unit", "studio", "suite", "room", "plot", "floor", "penthouse", "maisonette", "annexe", "annex", "block"}
COMMON = {"street", "sale", "road", "property", "new", "house", "for", "to", "let", "hill", "green"}                # also the names of towns: Street in Somerset, Sale in Trafford
PC = re.compile(r"(?<![a-z0-9])([a-z]{1,2}[0-9][0-9a-z]?)[ ]?([0-9][a-z]{2})(?![a-z0-9])")


# sites about past prices, areas or lettings, not homes for sale
NOT_AGENTS = {"housemetric.co.uk", "need2view.co.uk", "allprices.co.uk", "housepricehistory.co.uk", "housepricesintheuk.co.uk", "bricksandlogic.co.uk", "readylet.co.uk", "roomslocal.co.uk", "rooms4u.co.uk", "acres.co.uk", "postcodearea.co.uk", "streetcheck.co.uk",
              "mynextoffice.co.uk", "fish4accommodation.co.uk", "rentright.co.uk", "thedulwichestate.org.uk", "propertyforecaster.co.uk", "unihomes.co.uk", "lincolndigs.co.uk", "completelyretail.co.uk", "historicengland.org.uk", "britishlistedbuildings.co.uk",
              "www.gov.uk", "service.gov.uk", "movehut.co.uk", "propertyinsightsuk.co.uk", "swarb.co.uk", "dogfriendlycottages.co.uk", "levliverpool.co.uk", "lpoc.co.uk", "nestledin.co.uk", "ashdownjones.co.uk", "zestate.co.uk", "houser.co.uk", "swiftbunny.co.uk"}


def say(*a):
    print(f"{time.time() - T0:4.0f} s", *a, flush=True)


def words(s):
    """St John's Rd. to ['st', 'johns', 'road']."""
    s = re.sub(r"[^a-z0-9]+", " ", re.sub(r"['\u2019`]", "", s.lower().replace("&", " and "))); s = re.sub(r"(?<=[a-z]{2}) s(?= )", "s", s + " "); return [SHORT.get(w, w) for w in s.split()]


def code(v):
    return pd.util.hash_array(np.asarray(v, dtype=object)).astype("int64")


def homes(D):
    parts, seen, D = [], None, Path(D)                                             # a file a year, so that little is held at once
    for f in sorted(glob.glob("research/data/live/addresses/pp-*.parquet"), reverse=True):                    # the latest form of each address
        d = pd.read_parquet(f).drop_duplicates("key")
        if seen is not None:
            d = d[~np.isin(d.key.to_numpy(), seen)]
        own = np.array([" ".join(words(str(c))) for c in d.own.astype("category").cat.categories], dtype=object); o = d.own.astype("category").cat.codes.to_numpy(); C = d.line.astype("category"); line = [str(c).split(", ") for c in C.cat.categories]; l = C.cat.codes.to_numpy()
        street = np.array([" ".join(words(x[0])) for x in line], dtype=object); a = own[o] + " " + street[l]; ok = (own[o] != "") & (street[l] != "")
        p = D / f"homes_{f[-12:-8]}.parquet"; pd.DataFrame({"h": code(a[ok]), "key": d.key.to_numpy()[ok], "line": pd.Categorical.from_codes(l[ok], C.cat.categories)}).to_parquet(p, index=False); parts.append(p); seen = d.key.to_numpy() if seen is None else np.concatenate([seen, d.key.to_numpy()]); say(f[-12:-8], len(d)); del a, own, street, d, C, o, l
    names = sorted(set().union(*[pq.read_table(p, columns=["line"])["line"].combine_chunks().dictionary.to_pylist() for p in parts])); ix = pd.Index(names); h, k, l = [], [], []
    for p in parts:
        t = pq.read_table(p); c = t["line"].combine_chunks(); h.append(t["h"].to_numpy()); k.append(t["key"].to_numpy()); l.append(ix.get_indexer(c.dictionary.to_pylist())[c.indices.to_numpy()].astype("int32")); p.unlink()
    h = np.concatenate(h); o = np.argsort(h); pd.DataFrame({"h": h[o], "key": np.concatenate(k)[o], "line": np.concatenate(l)[o]}).to_parquet(D / "homes.parquet", index=False); pd.DataFrame({"line": names}).to_parquet(D / "lines.parquet", index=False); say(f"{len(h):,} homes")


def pages(f):
    """The pages that could be a home for sale: who, when, the words of the address, and its postcode if it has one."""
    d = pd.read_parquet(f, columns=["url_host_registered_domain", "url", "fetch_time"]); d.columns = ["agent", "url", "at"]; d["let"] = d.url.str.contains(LET, regex=True); d = d[~d.url.str.contains(TRADE, regex=True) & ~d.agent.isin(NOT_AGENTS)].drop_duplicates("url")
    p = [unquote(u.split("://", 1)[-1].split("/", 1)[-1]).split("#")[0] for u in d.url]; d["w"] = [words(x)[:60] for x in p]; d["pc"] = [next((f"{m[0]} {m[1]}".upper() for m in reversed(PC.findall(" ".join(w)))), "") for w in d.w]; d["at"] = pd.to_datetime(d["at"]).dt.year * 12 + pd.to_datetime(d["at"]).dt.month - 1; return d.reset_index(drop=True)


def match(D, G):
    D = Path(D); H = pq.read_table(D / "homes.parquet", columns=["h", "key"]); hh, hk = H["h"].to_numpy(), H["key"].to_numpy(); lc = pq.read_table(D / "homes.parquet", columns=["line"])["line"].to_numpy(); L = [[v for v in (frozenset(words(v)) for v in c.split(", ")[1:]) if v - COMMON] for c in pd.read_parquet(D / "lines.parquet").line]; del H
    t = pd.read_parquet("research/data/live/transactions.parquet", columns=["key", "postcode"]).drop_duplicates("key", keep="last"); o = np.argsort(t.key.to_numpy()); tk = t.key.to_numpy()[o]; pcs = t.postcode.astype("category"); tp = pcs.cat.codes.to_numpy()[o]; names = pcs.cat.categories.astype(str); area = [v.split(" ")[0].lower() if len(v.split(" ")[0]) > 2 else "-" for v in names]; del t; say("homes read"); out = []
    for f in sorted(glob.glob(f"{G}/*.parquet")):
        keep = D / "matched" / Path(f).name; keep.parent.mkdir(exist_ok=True)
        if keep.exists():
            out.append(pd.read_parquet(keep)); continue
        d = pages(f); s, i, n0 = [], [], []                                                                 # every run of two to nine words that could be "12a high street"
        for r, w in enumerate(d.w):
            for a in range(len(w)):
                if w[a] in ("for", "sale", "property", "in", "bedroom", "bed"):
                    continue
                for n in range(2, min(9, len(w) - a) + 1):
                    s.append(" ".join(w[a:a + n])); i.append(r); n0.append((a << 8) + n)
        h = code(s); i, n0 = np.array(i), np.array(n0); lo = np.searchsorted(hh, h); hi = np.searchsorted(hh, h, "right"); k = np.flatnonzero((hi > lo) & (hi - lo < 4000)); c = (hi - lo)[k]; j = np.repeat(k, c); at = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c) + np.repeat(lo[k], c); x = pd.DataFrame({"r": i[j], "a": n0[j] >> 8, "n": n0[j] & 255, "row": at, "key": hk[at]}); del s, h
        x["pc"] = tp[np.minimum(np.searchsorted(tk, x.key.to_numpy()), len(tk) - 1)]; want = pd.Index(names).get_indexer(d.pc)[x.r]; has = (d.pc != "").to_numpy()[x.r]; same = want == x.pc.to_numpy(); R = {q: set(d.w[i[q]][:n0[q] >> 8] + d.w[i[q]][(n0[q] >> 8) + (n0[q] & 255):]) for q in k.tolist()}      # the address without the number and street: "65 high street tranent" is not in the town of Street
        near = np.fromiter((area[p] in R[q] or any(v <= R[q] for v in L[l]) for l, q, p in zip(lc[at], j.tolist(), x.pc)), bool, len(x))
        part = np.fromiter((any(v in PART for v in d.w[r][max(0, a - 3):a]) for r, a in zip(x.r, x.a)), bool, len(x)); x["exact"] = has & same; x = x[(x.exact | (~has & near)) & ~part]
        x = x.sort_values(["r", "exact", "n"], ascending=[True, False, False]); b = x.groupby("r").n.transform("first"); x = x[x.n == b].drop_duplicates(["r", "key"]); x = x[~x.r.duplicated(keep=False)]                 # the longest run, and only one home that it could be
        y = d.loc[x.r, ["agent", "url", "at", "let"]].reset_index(drop=True); y["key"], y["exact"] = x.key.to_numpy(), x.exact.to_numpy(); y.to_parquet(keep, index=False); out.append(y); say(Path(f).stem, f"{len(d):,} pages, {len(y):,} a known home ({y.exact.mean():.0%} by postcode), {int((~y['let']).sum()):,} not lettings")
    s = pd.concat(out, ignore_index=True); s[~s.agent.isin(NOT_AGENTS)].to_parquet(D / "seen.parquet", index=False)


if __name__ == "__main__":
    a = sys.argv; {"homes": lambda: homes(a[2]), "match": lambda: match(a[2], a[3])}[a[1]]()
