"""python -m quantdb.signals backfill | collect | show

backfill  one-off history: market calendar, CBOE VIX family, FRED credit/curve/EPU, optional GDELT
          daily files and SEC filings/earnings for your tickers.
Scope: SPY and QQQ by default. For index ETFs the useful signals are macro events, regime and
market/global news; per-company filings and earnings are off unless you pass --filings.

collect   run once a day (e.g. Windows Task Scheduler at 17:00 ET): appends today's headlines (RSS),
          VIX closes, filings. Each run grows the point-in-time history you can backtest later.
show      print what is known at a moment (default: now) for a ticker.

Everything goes to ~/.quantdb/signals.db unless --db is given. Failures of one source are
reported and skipped so the rest still runs.
"""
from __future__ import annotations

import argparse
import traceback
from datetime import date, datetime, timedelta

from . import sources as src
from .calendar import market_calendar
from .news import FinBertScorer, LexiconScorer, news_signals
from .regime import series_signals
from .store import MARKET, SQLiteSignalStore

CBOE = {"regime.vix": "VIX", "regime.vix3m": "VIX3M", "regime.vix9d": "VIX9D", "regime.vvix": "VVIX"}
FRED = {"macro.hy_oas": "BAMLH0A0HYM2", "macro.t10y2y": "T10Y2Y", "macro.epu": "USEPUINDXD"}


def _step(label, fn):
    try:
        n = fn()
        print(f"  {label}: {n} new rows")
    except Exception as e:  # keep going; one dead feed should not stop the rest
        print(f"  {label}: FAILED {type(e).__name__}: {e}")
        if __debug__ and isinstance(e, (TypeError, KeyError, AttributeError)):
            traceback.print_exc(limit=2)


UNIVERSE = "SPY,QQQ"


def backfill(store, start: date, tickers: list[str], gdelt_days: int, lead_days: int, filings: bool = False) -> None:
    end = date(date.today().year + 1, 12, 31)
    _step("calendar (FOMC, OPEX, CPI*, jobs*)", lambda: store.add_many(market_calendar(start, end)))
    for rel in ("cpi", "jobs"):
        _step(f"exact {rel} dates (FRED)", lambda rel=rel: store.add_many(src.fred_release_dates(rel)))
    for name, sym in CBOE.items():
        _step(f"CBOE {sym}", lambda name=name, sym=sym: store.add_many(series_signals(name, src.cboe_index_history(sym), source="cboe")))
    for name, sid in FRED.items():
        _step(f"FRED {sid}", lambda name=name, sid=sid: store.add_many(series_signals(name, src.fred_series(sid), source="fred")))
    _step("GPR daily", lambda: store.add_many(series_signals("macro.gpr", src.gpr_daily(), source="gpr")))
    for t in tickers if filings else []:
        _step(f"EDGAR filings {t}", lambda t=t: store.add_many(src.edgar_filings(t)))
        _step(f"EDGAR earnings {t}", lambda t=t: store.add_many(src.edgar_earnings(t, lead_days)))
    if gdelt_days:
        def gd():
            rows = []
            for k in range(gdelt_days, 0, -1):
                d = date.today() - timedelta(days=k)
                s = src.gdelt_daily_summary(d)
                if s:
                    rows.append({"day": d.isoformat(), **s})
            return store.add_many(src.gdelt_summary_signals(rows))
        _step(f"GDELT last {gdelt_days} days", gd)


def collect(store, tickers: list[str], scorer, filings: bool = False) -> None:
    for name, sym in CBOE.items():
        _step(f"CBOE {sym}", lambda name=name, sym=sym: store.add_many(series_signals(name, src.cboe_index_history(sym).tail(10), source="cboe")))
    for feed in ("fed_press", "cnbc_top", "cnbc_world", "marketwatch_top", "bls_releases"):
        _step(f"RSS {feed}", lambda feed=feed: store.add_many(news_signals(src.fetch_rss(feed), scorer)))
    for t in tickers:
        _step(f"RSS yahoo {t}", lambda t=t: store.add_many(news_signals(src.fetch_rss("yahoo_ticker", t), scorer)))
        if filings:
            _step(f"EDGAR {t}", lambda t=t: store.add_many(src.edgar_filings(t)))
    y = date.today() - timedelta(days=1)
    _step("GDELT yesterday", lambda: store.add_many(src.gdelt_summary_signals([{"day": y.isoformat(), **src.gdelt_daily_summary(y)}])))


def show(store, when: datetime, ticker: str | None) -> None:
    from .features import SignalView

    v = SignalView(store, when)
    print(f"known at {when:%Y-%m-%d %H:%M} ET")
    for ev in ("event.fomc", "event.cpi", "event.jobs", "event.opex"):
        nxt = v.next_event(ev)
        print(f"  next {ev[6:]:6s} {nxt.event_time:%Y-%m-%d %H:%M}  ({v.days_until(ev)} trading days)" if nxt else f"  next {ev[6:]}: unknown")
    if ticker:
        nxt = v.next_event("event.earnings", ticker)
        print(f"  next {ticker} earnings: {nxt.event_time:%Y-%m-%d} ({nxt.payload.get('when')})" if nxt else f"  next {ticker} earnings: unknown")
    for name in ("regime.vix", "regime.vix3m", "macro.hy_oas", "macro.epu"):
        print(f"  {name:14s} {v.value(name)}")
    items = v.news(24) + (v.news(24, ticker) if ticker else [])
    print(f"  {len(items)} headlines in the last 24h")
    for s in sorted(items, key=lambda s: s.value or 0)[:5]:
        print(f"    {s.value:+.2f}  {s.payload.get('headline', '')[:100]}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m quantdb.signals")
    ap.add_argument("--db", help="SQLite file (default ~/.quantdb/signals.db)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--start", type=date.fromisoformat, default=date(2015, 1, 1))
    b.add_argument("--tickers", default=UNIVERSE)
    b.add_argument("--filings", action="store_true", help="also SEC filings/earnings (single stocks only)")
    b.add_argument("--gdelt-days", type=int, default=0, help="download this many recent GDELT daily files (~10 MB each)")
    b.add_argument("--earnings-lead-days", type=int, default=14)
    c = sub.add_parser("collect")
    c.add_argument("--tickers", default=UNIVERSE)
    c.add_argument("--filings", action="store_true", help="also SEC filings (single stocks only)")
    c.add_argument("--finbert", action="store_true", help="score with FinBERT (pip install transformers torch)")
    s = sub.add_parser("show")
    s.add_argument("--at", type=datetime.fromisoformat, default=None)
    s.add_argument("--ticker")
    a = ap.parse_args(argv)
    store = SQLiteSignalStore(a.db)
    if a.cmd == "backfill":
        backfill(store, a.start, [t for t in a.tickers.split(",") if t], a.gdelt_days, a.earnings_lead_days, a.filings)
    elif a.cmd == "collect":
        collect(store, [t for t in a.tickers.split(",") if t], FinBertScorer() if a.finbert else LexiconScorer(), a.filings)
    else:
        show(store, a.at or datetime.now(), a.ticker)
    print(f"store: {store.path} ({len(store)} rows)")


if __name__ == "__main__":
    main()
