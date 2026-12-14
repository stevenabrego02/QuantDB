"""Check the holding-period study's option-price model against real SPY quotes from DoltHub.

For a sample of dates (2019+) it pulls SPY end-of-day bid/ask from the free DoltHub
``post-no-preference/options`` database and compares, per expiry bucket:

* real ATM implied vol vs. VIX (the model uses ATM IV = ATM_VIX_RATIO x VIX);
* real bid/ask spread vs. the model's ``half_spread``;
* real mid price vs. the model's Black-Scholes price for the same strike and expiry.

    python -m quantdb.research.calibrate --data data --out calibration.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import holding_period as hp

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master?q="


def q(sql: str) -> list[dict]:
    req = urllib.request.Request(API + urllib.parse.quote(sql), headers={"User-Agent": "quantdb-research"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                js = json.load(r)
            return js.get("rows", [])
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    return []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="calibration.json")
    ap.add_argument("--n-dates", type=int, default=40)
    a = ap.parse_args(argv)
    mkt = hp.load_market(a.data)
    mkt = mkt[mkt.index >= "2019-03-01"]
    rng = np.random.default_rng(3)
    dates = sorted(rng.choice(mkt.index, size=min(a.n_dates, len(mkt)), replace=False))
    out = []
    for d in dates:
        row = mkt.loc[d]
        s = row["close"]
        ds = pd.Timestamp(d).strftime("%Y-%m-%d")
        rows = q("SELECT expiration, strike, call_put, bid, ask, vol FROM option_chain "
                 f"WHERE act_symbol='SPY' AND date='{ds}' AND strike BETWEEN {s*0.9:.0f} AND {s*1.1:.0f}")
        for r in rows:
            try:
                bid, ask, k = float(r["bid"]), float(r["ask"]), float(r["strike"])
            except (TypeError, ValueError):
                continue
            if ask <= 0 or bid <= 0:
                continue
            dte = (pd.Timestamp(r["expiration"]) - pd.Timestamp(d)).days
            if dte < 1 or dte > 120:
                continue
            call = r["call_put"].lower().startswith("c")
            t = dte / 365
            mid = (bid + ask) / 2
            model = hp.bs(s, k, t, row["rate"], hp.DIV_YIELD, hp.skewed_iv(hp.atm_iv(row, dte), s, k, t), call)
            out.append({"date": ds, "dte": dte, "k_over_s": k / s, "call": call, "mid": mid,
                        "spread": ask - bid, "model_mid": model, "model_spread": 2 * hp.half_spread(model, dte),
                        "real_iv": float(r["vol"]) if r.get("vol") not in (None, "") else None,
                        "vix": row["vix"], "vix9d": row["vix9d"]})
        print(ds, len(rows), flush=True)
    df = pd.DataFrame(out)
    summary = {}
    if len(df):
        df["bucket"] = pd.cut(df["dte"], [0, 10, 25, 50, 120], labels=["1-10d", "11-25d", "26-50d", "51-120d"])
        atm = df[(df["k_over_s"] - 1).abs() < 0.01]
        for b, g in df.groupby("bucket", observed=True):
            ga = atm[atm["bucket"] == b]
            summary[str(b)] = {
                "n": int(len(g)),
                "median_spread_real": float(g["spread"].median()),
                "median_spread_model": float(g["model_spread"].median()),
                "median_rel_err_mid": float(((g["model_mid"] - g["mid"]) / g["mid"]).median()),
                "atm_median_rel_err_mid": float(((ga["model_mid"] - ga["mid"]) / ga["mid"]).median()) if len(ga) else None,
                "atm_iv_over_vix": float((ga["real_iv"] / (ga["vix"] / 100)).median()) if ga["real_iv"].notna().any() else None,
            }
    Path(a.out).write_text(json.dumps({"summary": summary, "n_quotes": len(df), "dates": [str(pd.Timestamp(x).date()) for x in dates]}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
