"""The government's own journey times, to learn road speeds and train times from and to test against (Journey Time Statistics, 2015
morning peak, Open Government Licence): from every neighbourhood in England to 79 named stations by car (JTS0926) and by public
transport (JTS0925), and to the nearest city centre (JTS0930, for testing only).

  python research/src/jts_load.py      -> research/data/travel/obs_car.npz, obs_pt.npz, city.npz, stations79.json, cities.json"""
import json
import os
import subprocess
import xml.etree.ElementTree as E
import zipfile

import numpy as np

D = "research/data/travel/"; URL = "https://assets.publishing.service.gov.uk/media/"
FILES = dict(jts0925="5bc4458840f0b6386a796b7f", jts0926="5bc44588e5274a3611919fff", jts0930="5ca1ce33e5274a77e39d4b0a")
STATIONS = dict(BHM='Birmingham New Street',LIV='Liverpool Lime Street',MAN='Manchester Piccadilly',BRI='Bristol Temple Meads',CRE='Crewe',DON='Doncaster',GTW='Gatwick Airport',LDS='Leeds',NCL='Newcastle',PRE='Preston',RDG='Reading',SPT='Stockport',YRK='York',BFR='London Blackfriars',LBG='London Bridge',CST='London Cannon Street',CHX='London Charing Cross',EUS='London Euston',FST='London Fenchurch Street',KGX='London Kings Cross',LST='London Liverpool Street',MYB='London Marylebone',PAD='London Paddington',SPL='London St Pancras',VIC='London Victoria',WAT='London Waterloo',BMO='Birmingham Moor Street',MCV='Manchester Victoria',ASI='Ashford International',BSK='Basingstoke',BIC='Billericay',BHI='Birmingham International',BTN='Brighton',BPW='Bristol Parkway',CBG='Cambridge',CAR='Carlisle',CHM='Chelmsford',COL='Colchester',COV='Coventry',DAR='Darlington',DID='Didcot Parkway',EBF='Ebbsfleet International',GRA='Grantham',GLD='Guildford',HHE='Haywards Heath',HUD='Huddersfield',HUL='Hull',IPS='Ipswich',LAN='Lancaster',LPY='Liverpool South Parkway',MIA='Manchester Airport',MKC='Milton Keynes Central',NNG='Newark North Gate',NRW='Norwich',NOT='Nottingham',OXF='Oxford',PBO='Peterborough',SEV='Sevenoaks',SHF='Sheffield',SOU='Southampton Central',SSD='Stansted Airport',TON='Tonbridge',WKF='Wakefield Westgate',WBQ='Warrington Bank Quay',WFJ='Watford Junction',WGN='Wigan North Western',WIN='Winchester',WOK='Woking',WVH='Wolverhampton',CLJ='Clapham Junction',SRA='Stratford (London)',BKG='Barking',BMS='Bromley South',ECR='East Croydon',RMD='Richmond',RMF='Romford',WIM='Wimbledon',WAE='London Waterloo East',VXH='Vauxhall')
CITIES = """Bath,Birmingham,Bradford,Brighton,Bristol,Cambridge,Canterbury,Carlisle,Chelmsford,Chester,Chichester,Coventry,Derby,Durham,Ely,Exeter,Gloucester,Hereford,Hull,Lancaster,Leeds,Leicester,Lichfield,Lincoln,
Liverpool,Manchester,Newcastle,Norwich,Nottingham,Oxford,Peterborough,Plymouth,Portsmouth,Preston,Ripon,Salford,Salisbury,Sheffield,Southampton,St Albans,Stoke,Sunderland,Truro,Wakefield,Wells,Winchester,Wolverhampton,Worcester,York,City of London,London""".replace("\n", "").split(",")
T, X, O = ("{urn:oasis:names:tc:opendocument:xmlns:%s:1.0}" % k for k in ("table", "text", "office"))


def rows(name, sheet):
    """The rows of one sheet of an .ods file, read as it streams (the largest is 370 MB unpacked)."""
    f = D + f"dft/{name}.ods"; os.makedirs(D + "dft", exist_ok=True)
    if not os.path.exists(f): subprocess.run(["curl", "-sS", "--fail", "-A", "research-client/1.0", "-o", f, URL + f"{FILES[name]}/{name}.ods"], check=True)
    now = tab = None
    for ev, el in E.iterparse(zipfile.ZipFile(f).open("content.xml"), events=("start", "end")):
        if ev == "start":
            if el.tag == T + "table": now, tab = el.get(T + "name"), el
        elif el.tag == T + "table-row":
            if now == sheet:
                r = []
                for c in el:
                    if c.tag == T + "table-cell":
                        n = int(c.get(T + "number-columns-repeated", "1")); v = c.get(O + "value"); v = float(v) if v else " ".join("".join(x.itertext()) for x in c.iter(X + "p")) or None; r += [v] * (n if v is not None else min(n, 5))
                if any(v is not None for v in r): yield r
            el.clear(); tab.clear()


def numbers(v, n):
    return [x if isinstance(x, float) else np.nan for x in (v + [None] * n)[:n]]


def main():
    code = None
    for name, out in (("jts0926", "obs_car"), ("jts0925", "obs_pt")):
        h, ls, A = None, [], []
        for r in rows(name, name.upper() + "_Selected"):
            if r[0] == "LSOA Code": h = [x for x in r[6:] if x]
            elif isinstance(r[0], str) and r[0].startswith("E01"): ls.append(r[0]); A.append(numbers(r[6:], len(h)))
        assert code in (None, h); code = h; np.savez(D + out + ".npz", A=np.array(A, "float32"), ls=np.array(ls)); print(name, len(ls), "neighbourhoods,", len(h), "stations", flush=True)
    c = [r for r in rows("jts0930", "JTS0930_LSOA") if isinstance(r[0], str) and r[0].startswith("E01")]; v = np.array([numbers(r[4:], 2) for r in c], "float32"); np.savez(D + "city.npz", ls=np.array([r[0] for r in c]), pt=v[:, 0], car=v[:, 1])
    st = {}
    for s in json.load(open("research/outputs/site5/stations.json")):
        if s[3] == 1: st.setdefault(s[0].lower(), s)
    find = lambda n: st.get(n) or st.get(n.replace("london ", "")) or next(v for k, v in st.items() if k.startswith(n))
    json.dump([[k, *find(STATIONS[k].lower())[1:3], find(STATIONS[k].lower())[0]] for k in code], open(D + "stations79.json", "w"))
    at = {}
    for p in json.load(open("research/outputs/site5/places.json")): at.setdefault(p[0].split(" (")[0], p)
    json.dump([[k, *at[k][1:]] for k in CITIES], open(D + "cities.json", "w")); print(len(code), "stations and", len(CITIES), "cities placed")


if __name__ == "__main__":
    main()
