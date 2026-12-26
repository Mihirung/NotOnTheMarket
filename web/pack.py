"""Compress the homes map's data into the site's folder: one version of the page may hold 256 MB in all.

Reads the .json files the exports wrote (export_homes.py, export_streets.py, export_plots.py) and writes each as gzip
under the same name with .bin, which homes.html unpacks as it loads. The small index files stay as .json.

Usage: python web/pack.py research/outputs/homes_map research/outputs/site5
"""
import gzip
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

PLAIN = {"homes.json", "streets.json", "plots.json"}


def one(job):
    src, dst = job
    if src.name in PLAIN:
        shutil.copyfile(src, dst); return dst.stat().st_size
    dst.write_bytes(gzip.compress(src.read_bytes(), 9, mtime=0)); return dst.stat().st_size      # no time stamp: the same data gives the same file


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:3]); jobs = []
    for f in sorted(src.rglob("*.json")):
        r = f.relative_to(src); (dst / r).parent.mkdir(parents=True, exist_ok=True)
        jobs.append((f, dst / (r if f.name in PLAIN else r.with_suffix(".bin"))))
    for d in ("h", "t", "p"):                                      # nothing left over from an earlier export
        for f in (dst / d).glob("*"):
            if f not in {j[1] for j in jobs}:
                f.unlink()
    with Pool(4) as pool:
        print(f"{len(jobs)} files, {sum(pool.map(one, jobs)) / 1e6:.1f} MB")
