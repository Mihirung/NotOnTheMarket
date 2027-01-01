"""The first step of listing_archive.py: which pages of UK sites have a home's address in their own web address, and when each was seen.

Common Crawl keeps an index of every page it copied, sorted by site. This reads only the parts that hold UK sites, over the web and
without storing them, and keeps the address, the site and the date. It opens no page and asks nothing of the sites. Property portals
are left out: their terms and their rights in their databases do not allow it.

One request at a time, four seconds apart (two was refused after about 5,000 on 1 January 2027). Common Crawl asks anyone it has blocked to wait 24 hours (commoncrawl.org/faq), so at the first
refusal this stops and will not start again until then. The six crawls from
September 2022 to October 2023 hold no .co.uk sites (commoncrawl.org/errata/co-uk-cctld-not-included), and those before 2019 have no
order to search by.

    python listing_archive_index.py <folder> CC-MAIN-2026-51 CC-MAIN-2026-43 ...      writes <folder>/<crawl>.parquet, about 3 MB each
"""
import gzip
import io
import os
import sys
import time
import urllib.request

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BASE = "https://data.commoncrawl.org/"; GAP = 4.; LAST = [0.]; HOLD = "research/data/live/archive_wait_until.txt"; COLS = ["url_host_registered_domain", "url", "fetch_time", "warc_filename", "warc_record_offset", "warc_record_length"]
PORTAL = ['rightmove.co.uk','zoopla.co.uk','onthemarket.com','primelocation.com','boomin.com','nestoria.co.uk','gumtree.com','home.co.uk','placebuzz.com','mitula.co.uk','trovit.co.uk','nethouseprices.com','mouseprice.com','findaproperty.com','globrix.com','zoomf.com','newhomesforsale.co.uk','propertypal.com','s1homes.com','propertyheads.com','themovemarket.com','openrent.co.uk','spareroom.co.uk','propertynews.com','espc.com','propertylink.net','placestudio.com','thehouseshop.com','onedome.com','purplebricks.co.uk']
POSTCODE = r'(?i)[^a-z0-9][a-z]{1,2}[0-9][0-9a-z]?[-_+%20]{0,3}[0-9][a-z]{2}([^a-z0-9]|$)'
STREET = r'(?i)[/_-][0-9]{1,4}[a-z]?[-_+](?:[a-z\']+[-_+]){1,4}(road|street|avenue|close|lane|drive|way|crescent|gardens|grove|court|place|terrace|hill|walk|park|view|mews|green|square|row|rise|parade|croft|mead|meadow|meadows|vale|gate|yard|wharf|quay|common|end|fields?|villas|cottages|mount|bank|orchard|rd|st|ave)([^a-z0-9]|$)'
WORD = r'(?i)(propert|for-?sale|/sale|/buy|listing|detail|house|flat|apartment|bungalow|bedroom|residential|lettings?|to-?let|/rent)'


def allowed():
    """Stop here if the archive refused us in the past 24 hours."""
    if os.path.exists(HOLD) and time.time() < float(open(HOLD).read()):
        raise SystemExit(f"refused in the past day: not before {time.strftime('%d %b %H:%M UTC', time.gmtime(float(open(HOLD).read())))}")


def refused(code):
    open(HOLD, "w").write(str(time.time() + 24.25 * 3600)); raise SystemExit(f"the archive refused ({code}): stopped for 24 hours")


def get(path, a=None, b=None):
    for k in range(6):
        time.sleep(max(0, LAST[0] + GAP - time.time()))
        try:
            r = urllib.request.Request(BASE + path, headers={"User-Agent": "research-client/1.0", **({} if a is None else {"Range": f"bytes={a}-{b}"})})
            with urllib.request.urlopen(r, timeout=60) as f:
                d = f.read(), f.headers; LAST[0] = time.time(); return d
        except Exception as e:
            c = getattr(e, "code", 0); err = e; LAST[0] = time.time()
            if c in (403, 429):
                refused(c)
            if c in (404, 416):
                raise
            time.sleep(15 * 2 ** k)
    raise err


class Far(io.RawIOBase):
    """A file on the archive, read a piece at a time."""
    def __init__(self, path):
        self.path, self.p = path, 0; self.n = int(get(path, 0, 0)[1]["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else self.p + o if w == 1 else self.n + o; return self.p

    def read(self, k=-1):
        k = self.n - self.p if k is None or k < 0 else min(k, self.n - self.p); d = get(self.path, self.p, self.p + k - 1)[0] if k > 0 else b""; self.p += len(d); return d

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def parts(crawl):
    """The pieces of the index that hold sites ending in .uk."""
    out = []
    for path in gzip.decompress(get(f"crawl-data/{crawl}/cc-index-table.paths.gz")[0]).decode().split():
        if "subset=warc" in path:
            f = pq.ParquetFile(Far(path)); m = f.metadata; i = f.schema_arrow.names.index("url_surtkey")
            for g in range(m.num_row_groups):
                s = m.row_group(g).column(i).statistics
                if s is not None and s.has_min_max and s.max >= "uk," and s.min < "uk-":
                    out.append((path, g))
    return out


def pages(path, g):
    f = pq.ParquetFile(Far(path)); out = [f.schema_arrow.empty_table().select(COLS)]
    for r in f.iter_batches(batch_size=60000, row_groups=[g], columns=COLS, use_threads=False):
        t = pa.Table.from_batches([r]); u = t["url"]; k = pc.and_(pc.or_(pc.match_substring_regex(u, POSTCODE), pc.match_substring_regex(u, STREET)), pc.match_substring_regex(u, WORD))
        out.append(t.filter(pc.and_(k, pc.invert(pc.is_in(t["url_host_registered_domain"], value_set=pa.array(sorted(PORTAL)))))).combine_chunks())
    return pa.concat_tables(out)


if __name__ == "__main__":
    allowed()
    for c in sys.argv[2:]:
        to = f"{sys.argv[1]}/{c}.parquet"
        if not os.path.exists(to):
            t0 = time.time(); t = pa.concat_tables([pages(*p) for p in parts(c)]); pq.write_table(t, to + ".tmp", compression="zstd"); os.replace(to + ".tmp", to); print(c, f"{t.num_rows:,} pages, {time.time() - t0:.0f} s", flush=True)
