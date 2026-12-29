"""Make the folder that is published: the site's files and the homes map's, compressed.

One version of the page may hold 256 MB and 512 files, so everything large is gzipped under the same name with .bin
(unpacked by getz() in template_v5.html and homes.html), and the small per-area travel files are bundled. pack.json tells the
main page which files are which. Files are left as they are where the page reads them before anything else.

    python web/pack.py research/outputs/site5 research/outputs/homes_map research/outputs/site5_live

Run after web/build.py has written index.html into the site's folder. The folder it writes is an exact copy of what to
publish: anything else in it is removed.
"""
import gzip
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

PLAIN = {"homes.json", "streets.json", "plots.json"}           # of the map's files
BUNDLE = 480_000                                               # bytes, compressed: a travel bundle is closed once it is this big


def one(job):
    src, dst, squeeze = job; dst.parent.mkdir(parents=True, exist_ok=True)
    if squeeze:
        dst.write_bytes(gzip.compress(src.read_bytes(), 9, mtime=0))      # no time stamp: the same data gives the same file
    else:
        shutil.copyfile(src, dst)
    return dst.stat().st_size


def bundles(files, out):
    """Area files joined, in order, as one object each: {area: file}. Returns area -> bundle."""
    where, group, size = {}, [], 0; out.mkdir(parents=True, exist_ok=True)

    def close():
        body = "{" + ",".join(f'"{f.stem}":{f.read_text().strip()}' for f in group) + "}"; (out / f"{group[0].stem}.bin").write_bytes(gzip.compress(body.encode(), 9, mtime=0))
        where.update({f.stem: group[0].stem for f in group})
    for f in files:
        n = len(gzip.compress(f.read_bytes(), 6))
        if group and size + n > BUNDLE:
            close(); group, size = [], 0
        group.append(f); size += n
    close(); return where


def main(site, maps, out):
    site, maps, out = map(Path, (site, maps, out)); jobs = []; out.mkdir(parents=True, exist_ok=True)
    for f in sorted(x for x in site.rglob("*") if x.is_file()):
        r = f.relative_to(site); top = r.parts[0]
        if str(r) == "site_data.json" or top in ("pc", "h", "t", "p") or (f.suffix == ".bin" and top not in ("ride", "roads.bin", "pt.bin")) or f.name in ("homes.json", "streets.json", "plots.json", "homes.html"):
            continue                                           # built into the page; bundled below; the map's own
        z = top == "areas" or r.parts[:2] == ("base", "sq") or str(r) == "places.json"; jobs.append((f, out / (r.with_suffix(".bin") if z else r), z))
    for f in sorted(maps.rglob("*")):
        if f.is_file():
            r = f.relative_to(maps); z = f.suffix == ".json" and f.name not in PLAIN; jobs.append((f, out / (r.with_suffix(".bin") if z else r), z))
    jobs.append((Path(__file__).parent / "homes.html", out / "homes.html", False))
    pc = bundles(sorted((site / "pc").glob("*.json")), out / "pc"); json.dump({"pc": pc}, open(out / "pack.json", "w"), separators=(",", ":"))
    with Pool(4) as pool:
        pool.map(one, jobs, chunksize=4)
    keep = {j[1] for j in jobs} | {out / "pack.json"} | {out / "pc" / f"{b}.bin" for b in set(pc.values())}
    for f in [x for x in out.rglob("*") if x.is_file() and x not in keep]:
        f.unlink()
    have = [x.stat().st_size for x in out.rglob("*") if x.is_file()]; mb = sum(have) / 2**20
    print(f"{len(have)} files (limit 512), {mb:.1f} MB (limit 256), {len(set(pc.values()))} travel bundles"); assert len(have) <= 512 and mb < 256, "too big to publish"


if __name__ == "__main__":
    main(*sys.argv[1:4])
