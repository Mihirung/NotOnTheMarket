"""The second step of listing_archive.py: the pages themselves, for the asking price, whether the home was under offer, and the agent.

The index says where in the archive each page is kept, so each is one small read from Common Crawl. Nothing is asked of any agent's
site, and property portals were left out at the first step. What is kept is the page's plain text around the address, in a scratch
folder that never reaches git; listing_archive_facts.py turns it into a price and a status, and only counts and rates are reported.

One connection, one request every four seconds and at most 4,000 a run, one run a day: at twice that speed it refused us after about 5,000. Common Crawl asks anyone it has blocked to wait 24 hours (commoncrawl.org/faq), so at the
first refusal this stops and will not start again until then. It never tries another way in.

    python listing_archive_pages.py plan <folder> <folder of crawls>      which pages, most useful first: <folder>/plan.parquet
    python listing_archive_pages.py carry <folder> <older folder>         keeps the pages read under an older plan: <folder>/have.parquet
    python listing_archive_pages.py read <folder> [how many]              reads on from where it stopped: <folder>/text/NNNN.parquet
"""
import gzip
import html
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from listing_archive_index import GAP, allowed, refused

BASE = "https://data.commoncrawl.org/"; BATCH = 250; MOST = 4000; HOUSE = r"(?:\u00a3|&pound;|\\u00a3|price\"?\s*:\s*\"?)\s?(?:[3-9]\d|\d{3}),?\d{3}(?!\d)|\u00a3\s?\d,\d{3},\d{3}"
AUCTION = r"auction|hammer|suttonkersh|strettons|sdlp|bidx|pattinson"; SALE = r"(?i)for-?sale|/sales?/|propert(?:y|ies)|/buy|residential|listing|details"


def plan(D, G):
    """Pages of homes for sale at least six months after the owner bought: the first and last sighting of each home on each site, then those between."""
    from failed_listing import before, sales
    D = Path(D); S = pd.read_parquet(D / "seen.parquet"); S = S[~S["let"]].reset_index(drop=True); k, ym, _ = sales(); S["bought"], S["sold"] = -1, 10 ** 6
    for a, g in S.groupby("at"):
        i, q, hi = before(g.key.to_numpy(), k, ym, a + 1); S.loc[g.index, "bought"] = np.where(q > 0, ym[np.maximum(i, 0)], -1); S.loc[g.index, "sold"] = np.where(i + 1 < hi, ym[np.minimum(i + 1, len(ym) - 1)], 10 ** 6)
    S = S[(S.bought > 0) & (S["at"] >= S.bought + 6)].drop_duplicates(["agent", "key", "at", "url"]); S["auction"] = S.agent.str.contains(AUCTION)
    w = pd.concat([pq.read_table(f, columns=["url", "fetch_time", "warc_filename", "warc_record_offset", "warc_record_length"]).to_pandas() for f in sorted(Path(G).glob("*.parquet"))]); w = w[w.url.isin(set(S.url))]; w["at"] = w.fetch_time.dt.year * 12 + w.fetch_time.dt.month - 1
    S = S.merge(w, on=["url", "at"]).drop_duplicates(["url", "warc_filename"]); g = S.groupby(["key", "bought"]); S["months"] = g["at"].transform("nunique"); S["agents"] = g.agent.transform("nunique"); S["last"] = g["at"].transform("max")
    h = S.sort_values("fetch_time").groupby(["key", "bought", "agent"]).cumcount(); r = S.sort_values("fetch_time", ascending=False).groupby(["key", "bought", "agent"]).cumcount(); S["edge"] = (h.reindex(S.index) == 0) | (r.reindex(S.index) == 0); end = int(ym.max())
    far = S["last"] + 12 <= end; S["turn"] = np.select([S.auction, (S.agents > 1) & S.edge, far & (S.months > 1) & S.edge, far & S.edge, (S.months > 1) & S.edge, S.edge], [9, 0, 1, 2, 3, 4], 5)
    S["mix"] = pd.util.hash_array((S.key * 31 + S.bought).to_numpy("int64")); S["turn"] = np.where(S.auction, 9, S.groupby(["key", "bought"]).turn.transform("min") + np.where(S.edge, 0, 5)); n = S.groupby("agent").key.transform("nunique"); S.loc[(n <= 20) & ~S.url.str.contains(SALE), "turn"] = 10           # a small site whose addresses do not speak of property: a society, a cottage, an architect
    S = S.sort_values(["turn", "mix", "agent", "fetch_time"]).reset_index(drop=True); S.to_parquet(D / "plan.parquet", index=False); print(S.groupby("turn").agg(pages=("url", "size"), homes=("key", "nunique"), sites=("agent", "nunique"), kb=("warc_record_length", lambda v: round(v.mean() / 1000))).to_string())


def tidy(b):
    """A page as text: its title and description, the prices it gives to search engines, then the words a reader sees."""
    s = b.decode("utf-8", "replace"); head = s.split("\r\n\r\n", 2); s = head[-1] if len(head) > 2 else s; status = re.search(r"HTTP/[\d.]+ (\d+)", head[1] if len(head) > 1 else ""); meta = []
    for m in re.finditer(r"(?is)<title[^>]*>(.*?)</title>|<meta[^>]+?(?:name|property)=[\"'](?:og:title|description|og:description|og:price:amount|product:price:amount)[\"'][^>]*>", s[:200000]):
        c = m.group(1) or (re.search(r"(?is)content=\"([^\"]*)\"|content='([^']*)'", m.group(0)) or [""])[0]; meta.append(re.sub(r"\s+", " ", html.unescape(re.sub(r"^content=", "", c)))[:400])
    ld = [m[:80] for m in re.findall(r"(?is)\"(?:price|lowPrice|availability|datePosted|dateModified|priceQualifier|status)\"\s*:\s*\"?[^\",}]{1,60}", s)][:20]
    t = re.sub(r"(?is)<(script|style|noscript|svg|select|nav|footer)\b.*?</\1>", " ", s); t = re.sub(r"(?s)<!--.*?-->", " ", t); alt = " ".join(re.findall(r"(?i)(?:alt|title)=\"([^\"]*(?:sold|offer|stc|reduced)[^\"]{0,60})\"", t)[:4]); t = re.sub(r"(?i)<(h1)[^>]*>", " \u00a7 ", t); t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " | ", t))); t = re.sub(r"(\| )+", "| ", t)
    return int(status[1]) if status else 0, " \u00b6 ".join(dict.fromkeys(meta))[:1200], " ; ".join(dict.fromkeys(ld))[:800], alt[:300], t


def cut(t, words):
    """The first 1,500 characters from the main heading, and up to 2,500 around the first time the address is given."""
    a = max(t.find("\u00a7"), 0); m = re.search(words, t) if words else None; b = m.start() if m else a; lo, hi = max(min(a, b) - 600, 0), max(a + 1500, b + 1900); return t[lo:min(hi, lo + 5000)]


def carry(D, old):
    """Nothing is asked for twice: pages read under an older plan are kept by where they lie in the archive."""
    P = pd.read_parquet(Path(old) / "plan.parquet", columns=["warc_filename", "warc_record_offset"]); T = [pd.read_parquet(f) for f in sorted((Path(old) / "text").glob("*.parquet"))]; H = Path(old) / "have.parquet"
    d = P.join(pd.concat(T).set_index("row"), how="inner"); d = pd.concat([d, pd.read_parquet(H)]) if H.exists() else d; d.drop_duplicates(["warc_filename", "warc_record_offset"]).to_parquet(Path(D) / "have.parquet", index=False); print(f"{len(d):,} pages kept")


def read(D, most=10 ** 9):
    D = Path(D); P = pd.read_parquet(D / "plan.parquet"); (D / "text").mkdir(exist_ok=True); web = requests.Session(); web.headers["User-Agent"] = "research-client/1.0"; allowed(); last, t0, n, asked = 0., time.time(), 0, 0; seen, sells = Counter(), Counter(); H = D / "have.parquet"; have = {(r[0], r[1]): r[2:] for r in pd.read_parquet(H).itertuples(index=False, name=None)} if H.exists() else {}

    def learn(d):                                                                                   # a site with no house price on its first eight pages is not selling homes
        for a, ok in zip(P.agent.iloc[d.row], (d.text + d.ld + d.meta).str.contains(HOUSE)):
            seen[a] += 1; sells[a] += ok
    for b in range(0, len(P), BATCH):
        to = D / "text" / f"{b // BATCH:04d}.parquet"
        if to.exists():
            learn(pd.read_parquet(to)); continue
        if n >= most or asked + BATCH > MOST:
            print(f"{asked:,} asked for: enough for one day"); break
        out = []
        for r in P.iloc[b:b + BATCH].itertuples():
            if seen[r.agent] >= 8 and not sells[r.agent]:
                continue
            if (r.warc_filename, r.warc_record_offset) in have:
                out.append((r.Index, *have[r.warc_filename, r.warc_record_offset])); continue
            for k in range(6):
                time.sleep(max(0, last + GAP - time.time())); last = time.time(); asked += 1
                try:
                    q = web.get(BASE + r.warc_filename, headers={"Range": f"bytes={r.warc_record_offset}-{r.warc_record_offset + r.warc_record_length - 1}"}, timeout=60); c = q.status_code
                except requests.RequestException:
                    c = 0
                if c == 206 or c in (404, 416):
                    break
                if c in (403, 429):
                    refused(c)
                time.sleep(15 * 2 ** k)                                                              # 503 is "slow down", anything else a fault on the way
            if c == 206:
                w = re.search(r"[/_-](\d{1,4}[a-z]?)[-_+]([a-z']{3,})", r.url.lower()); s, meta, ld, alt, t = tidy(gzip.decompress(q.content)); out.append((r.Index, s, meta, ld, alt, cut(t, rf"(?i)\b{w[1]}\b[ ,|]+{re.escape(w[2])}" if w else None)))
        d = pd.DataFrame(out, columns=["row", "status", "meta", "ld", "alt", "text"]); learn(d); d.to_parquet(str(to) + ".tmp", compression="zstd"); os.replace(str(to) + ".tmp", to); n += len(P.iloc[b:b + BATCH]); print(f"{b + BATCH:,} of {len(P):,}, {len(out)} read, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    a = sys.argv; {"plan": lambda: plan(a[2], a[3]), "carry": lambda: carry(a[2], a[3]), "read": lambda: read(a[2], *map(int, a[3:]))}[a[1]]()
