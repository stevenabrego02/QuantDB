"""Download free daily history used by the holding-period study.

Writes ``<out>/<NAME>.csv`` (date,open,high,low,close,volume) for:
SPY (unadjusted prices), ^VIX (30-day implied vol), ^VIX9D (9-day implied vol, 2011+),
^IRX (13-week T-bill yield, percent).

Source: Yahoo Finance chart API (free, no key). Run it on a machine whose network can
reach query1.finance.yahoo.com:

    python -m quantdb.research.fetch_data --out data
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

TICKERS = {"SPY": "SPY", "VIX": "^VIX", "VIX9D": "^VIX9D", "IRX": "^IRX"}
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{t}?period1=0&period2={now}&interval=1d&events=div"


def fetch(ticker: str) -> list[dict]:
    url = URL.format(t=urllib.parse.quote(ticker), now=int(time.time()))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        js = json.load(r)
    res = js["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    rows = []
    for i, ts in enumerate(res["timestamp"]):
        vals = [q[k][i] for k in ("open", "high", "low", "close")]
        if any(v is None for v in vals):
            continue
        d = datetime.fromtimestamp(ts + res["meta"].get("gmtoffset", 0), tz=timezone.utc).date()
        rows.append({"date": d.isoformat(), "open": vals[0], "high": vals[1], "low": vals[2],
                     "close": vals[3], "volume": q["volume"][i] or 0})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in TICKERS.items():
        rows = fetch(t)
        with open(out / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["date", "open", "high", "low", "close", "volume"])
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {len(rows)} rows {rows[0]['date']} .. {rows[-1]['date']}")


if __name__ == "__main__":
    main()
