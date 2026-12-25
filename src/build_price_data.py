"""Rebuild data/prices/ from local clones of the two source repositories.

    git clone https://github.com/yasminshawani/DATA6000
    git clone https://github.com/Vidthya/uk-battery-storage
    python src/build_price_data.py DATA6000 uk-battery-storage

Needs pandas (not required by anything else here).
"""
import gzip, sys, zipfile
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "prices"


def save(frame, name):
    with gzip.GzipFile(OUT / name, "wb", mtime=0) as f:
        f.write(frame.to_csv(float_format="%.6g", lineterminator="\n").encode())


def australia(repo):
    parts = []
    for path in sorted(Path(repo).glob("Clean_PriceDemand_FY*.zip")):
        z = zipfile.ZipFile(path)
        parts.append(pd.read_csv(z.open(z.namelist()[0]), usecols=["Region", "SETTLEMENTDATE", "RRP"], parse_dates=["SETTLEMENTDATE"]))
    d = pd.concat(parts, ignore_index=True); start = d.SETTLEMENTDATE - pd.Timedelta(minutes=5)  # stamps mark the interval end
    d = d[start >= "2021-10-01"].assign(hh=start.dt.floor("30min"))
    g = d.groupby(["hh", "Region"]).RRP.agg(["mean", "size"]); assert (g["size"] == 6).all()
    p = g["mean"].unstack("Region").round(6); p.columns = [c + "1" for c in p.columns]; p.index.name = "interval_start_aest"
    save(p, "nem_halfhourly_rrp.csv.gz")


def britain(repo):
    d = pd.concat([pd.read_csv(f) for f in sorted((Path(repo) / "mid_cache").glob("*.csv")) if f.name[:8] >= "20210901"], ignore_index=True)
    d = d[d.dataProvider == "APXMIDP"]
    d = d.assign(t=pd.to_datetime(d.startTime, utc=True).dt.tz_localize(None))
    d = d.drop_duplicates("t").set_index("t").reindex(pd.date_range("2021-10-01", "2025-12-31 23:30", freq="30min"))
    bad = d.price.isna() | (d.volume <= 0); x = d.price.where(~bad)
    run = bad.groupby((~bad).cumsum()).transform("sum")
    p = x.where(~bad, x.interpolate(limit_area="inside").where(run <= 2, x.shift(48))); assert p.notna().all()
    p = pd.DataFrame({"GB": p}); p.index.name = "interval_start_utc"
    save(p, "gb_halfhourly_mid.csv.gz")


if __name__ == "__main__":
    australia(sys.argv[1]); britain(sys.argv[2])
