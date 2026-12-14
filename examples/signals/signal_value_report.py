"""Do news / event / regime signals add out-of-sample value? The honest-test template.

Synthetic mode (default) uses a world with planted effects plus a placebo news stream, so you can
see the tests find what is real and reject what is not:
    python examples/signals/signal_value_report.py

Real mode, on your PC after `python -m quantdb.signals backfill --start 2015-01-01`:
    python examples/signals/signal_value_report.py --real --symbol SPY
(needs yfinance for prices; Yahoo is blocked in the cloud sandbox).
"""
import argparse

import pandas as pd

from quantdb.optimize.rl import make_features
from quantdb.signals import FeatureBuilder
from quantdb.signals.evaluate import event_study, forward_realized_vol, forward_return, incremental_value

ap = argparse.ArgumentParser()
ap.add_argument("--real", action="store_true")
ap.add_argument("--symbol", default="SPY")
ap.add_argument("--start", default="2019-01-01")
ap.add_argument("--end", default="2026-11-30")
ap.add_argument("--placebos", type=int, default=30)
a = ap.parse_args()

placebo_store = None
if a.real:
    import yfinance as yf

    from quantdb.signals import SQLiteSignalStore

    px = yf.download(a.symbol, start=a.start, end=a.end, auto_adjust=True, progress=False)["Close"].squeeze()
    mkt = pd.DataFrame({"close": px})
    store = SQLiteSignalStore()
else:
    from quantdb.signals.synthetic import synthetic_event_world

    mkt, store, placebo_store = synthetic_event_world(a.start, a.end)

fb = FeatureBuilder(store)
feats = fb.build(mkt.index, entity=a.symbol)
base = make_features(mkt[["close"]])  # price-only features: what the signal must beat
pd.set_option("display.width", 160)

print("== 1. event study: mean |return| on event days vs all days ==")
for ev in ("event.fomc", "event.cpi", "event.jobs", "event.opex"):
    t = event_study(mkt["close"], list(store.iter_all(ev)), window=1, name=ev)
    print(t.round(4).to_string(index=False))

groups = {
    "calendar": [c for c in feats if c.endswith(("_days_to", "_days_since")) or c.startswith("macro_event")],
    "regime (VIX, term structure)": [c for c in feats if c.startswith(("vix", "hy_", "curve", "epu", "gpr"))],
    "global events (GDELT)": [c for c in feats if c.startswith("global_")],
    "market news": [c for c in feats if c.startswith("mkt_news")],
}
if placebo_store is not None:
    groups["PLACEBO news (pure noise)"] = FeatureBuilder(placebo_store).news_features(
        feats.index, [pd.Timestamp(d).to_pydatetime().replace(hour=16) for d in feats.index], "MARKET", "mkt_news").columns
    placebo = FeatureBuilder(placebo_store).build(mkt.index, groups=("news",))

print("\n== 2. walk-forward incremental value (ridge, expanding window, purged) ==")
for target in (forward_realized_vol(mkt["close"], 5), forward_return(mkt["close"], 5)):
    print(f"\ntarget {target.name}  (base = price-only features)")
    for g, cols in groups.items():
        src = placebo if g.startswith("PLACEBO") else feats
        cols = [c for c in cols if c in src]
        if not cols:
            print(f"  {g:32s} no data in the store")
            continue
        res = incremental_value(target, base, src[cols], n_placebo=a.placebos)
        print(f"  {g:32s} {res}")
