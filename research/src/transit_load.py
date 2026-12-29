"""One ordinary weekday morning of public transport, from the timetables themselves.

  python research/src/transit_load.py bus <region> ...     Bus Open Data Service (GTFS by region, Open Government Licence)
  python research/src/transit_load.py rail <zip>            a rail timetable in GTFS

Each writes research/data/travel/morning_<name>.npz: every hop between two stops from 5:00 to 11:00 on DAY (from, to, leaves,
arrives, trip), with the stops' names and places. The downloads themselves are not kept."""
import csv
import io
import os
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

D = "research/data/travel/"
DAY = "20270119"                                              # a Tuesday in term time
FROM, TO = 5 * 3600, 11 * 3600
URL = "https://data.bus-data.dft.gov.uk/timetable/download/gtfs-file/%s/"


def running(z):
    """The services that run on DAY."""
    day = pd.Timestamp(DAY).day_name().lower(); names = set(z.namelist()); on = set()
    if "calendar.txt" in names:
        c = pd.read_csv(z.open("calendar.txt"), dtype=str); on = set(c.service_id[(c[day] == "1") & (c.start_date <= DAY) & (c.end_date >= DAY)])
    if "calendar_dates.txt" in names:
        x = pd.read_csv(z.open("calendar_dates.txt"), dtype=str); x = x[x.date == DAY]; on = (on | set(x.service_id[x.exception_type == "1"])) - set(x.service_id[x.exception_type == "2"])
    return on


def secs(s):
    """hh:mm:ss as seconds, quickly."""
    p = s.str.split(":", expand=True).astype("float32"); return (p[0] * 3600 + p[1] * 60 + p[2]).to_numpy()


def morning(path, name):
    t = time.time(); z = zipfile.ZipFile(path); on = running(z); tr = pd.read_csv(z.open("trips.txt"), dtype=str, usecols=["route_id", "service_id", "trip_id"]); al = len(tr); tr = tr[tr.service_id.isin(on)]
    rt = pd.read_csv(z.open("routes.txt"), dtype=str, usecols=["route_id", "route_type"]).drop_duplicates("route_id").set_index("route_id").route_type; tr["kind"] = tr.route_id.map(rt).fillna("3").astype(int)
    ids = pd.Index(tr.trip_id.unique()); st = pd.read_csv(z.open("stops.txt"), dtype=str, usecols=lambda c: c in ("stop_id", "stop_name", "stop_lat", "stop_lon", "stop_code", "parent_station")).drop_duplicates("stop_id"); sid = pd.Index(st.stop_id); out = []
    cols = ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"]; extra = set(pd.read_csv(z.open("stop_times.txt"), nrows=0).columns) & {"pickup_type", "drop_off_type"}
    for c in pd.read_csv(z.open("stop_times.txt"), dtype=str, usecols=cols + sorted(extra), chunksize=2_000_000):
        k = ids.get_indexer(c.trip_id); c = c[k >= 0]; k = k[k >= 0]
        if len(c):
            a, d = secs(c.arrival_time.fillna(c.departure_time)), secs(c.departure_time.fillna(c.arrival_time)); ok = (d >= FROM) & (a <= TO)
            out.append((k[ok].astype("int32"), sid.get_indexer(c.stop_id)[ok].astype("int32"), a[ok].astype("int32"), d[ok].astype("int32"), pd.to_numeric(c.stop_sequence)[ok].to_numpy("int32"), (c.pickup_type.to_numpy()[ok] != "1") if "pickup_type" in c else np.ones(ok.sum(), bool), (c.drop_off_type.to_numpy()[ok] != "1") if "drop_off_type" in c else np.ones(ok.sum(), bool)))
    k, s, a, d, q, up, dn = (np.concatenate([o[i] for o in out]) for i in range(7)); o = np.lexsort((q, k)); k, s, a, d, up, dn = k[o], s[o], a[o], d[o], up[o], dn[o]
    j = np.flatnonzero((k[:-1] == k[1:]) & (s[:-1] >= 0) & (s[1:] >= 0)); used = np.unique(np.concatenate([s[j], s[j + 1]])); new = np.full(len(st), -1, "int32"); new[used] = np.arange(len(used)); st = st.iloc[used]
    kind = tr.drop_duplicates("trip_id").set_index("trip_id").kind.reindex(ids).to_numpy("int16")
    np.savez_compressed(D + f"morning_{name}.npz", a=new[s[j]], b=new[s[j + 1]], dep=d[j], arr=np.maximum(a[j + 1], d[j]), trip=k[j], up=up[j], dn=dn[j + 1], kind=kind, stop=st.stop_id.to_numpy(dtype="U20"), name=st.stop_name.fillna("").to_numpy(dtype="U60"), code=(st.stop_code if "stop_code" in st else st.stop_id).fillna("").to_numpy(dtype="U12"), lat=pd.to_numeric(st.stop_lat).to_numpy(), lon=pd.to_numeric(st.stop_lon).to_numpy())
    print(f"{name}: {len(tr):,} of {al:,} trips run on the day; {len(j):,} hops between {len(used):,} stops, by kind {dict(zip(*np.unique(kind, return_counts=True)))} ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "bus":
        for r in sys.argv[2:]:
            p = D + f"gtfs_{r}.zip"
            for wait in (0, 20, 60, 120):                      # the service sometimes answers with an error page
                time.sleep(wait); subprocess.run(["curl", "-sS", "-L", "--fail", "-A", "research-client/1.0", "-o", p, URL % r]); good = os.path.exists(p) and zipfile.is_zipfile(p)
                if good: break
            if not good: print(r, "not available: the last one we have is kept", flush=True); continue
            print(r, os.path.getsize(p) // 10**6, "MB", flush=True); morning(p, r); os.remove(p)
    else:
        morning(sys.argv[2], "rail")
