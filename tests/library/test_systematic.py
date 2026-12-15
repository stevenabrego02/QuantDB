"""Systematic long-premium strategies, the engine's open session and the VIX-model chain."""
import csv
import datetime as dt
import math
import random

import pytest

import quantdb.library as L
from quantdb import run_backtest
from quantdb.algorithm import Algorithm
from quantdb.data.sources import CSVSource
from quantdb.data.vix_chain import VixChainSource
from quantdb.library.strategies.systematic import Seasonality, fomc_days, rsi
from quantdb.signals.calendar import is_trading_day

NEW = ["momentum", "mean_reversion", "overnight_drift", "calendar_spread", "dealer_gamma", "tail_hedge",
       "vix_regime", "seasonality", "spy_qqq_stat_arb"]


@pytest.fixture(scope="module")
def market(tmp_path_factory):
    """Two years of GBM SPY/QQQ (QQQ = SPY^1.2 with noise) plus flat-ish vol indexes."""
    folder = tmp_path_factory.mktemp("mkt")
    rng = random.Random(3)
    d, s, q, v = dt.date(2021, 1, 4), 380.0, 310.0, 18.0
    rows = {k: [] for k in ("SPY", "QQQ", "VIX", "VIX9D", "VXN")}
    while d <= dt.date(2023, 6, 30):
        if is_trading_day(d):
            z, e = rng.gauss(0, 1), rng.gauss(0, 1)
            gap = rng.gauss(0.0003, 0.004)
            so = s * math.exp(gap)
            s2 = so * math.exp(0.012 * z)
            qo = q * math.exp(1.2 * gap)
            q2 = qo * math.exp(0.012 * 1.2 * z + 0.004 * e)
            v = max(10.0, min(45.0, v + rng.gauss(0, 1.0) - 0.05 * (v - 18)))
            for k, o, c in (("SPY", so, s2), ("QQQ", qo, q2)):
                rows[k].append([d.isoformat(), round(o, 2), round(max(o, c) * 1.003, 2), round(min(o, c) * 0.997, 2), round(c, 2), 1e6])
            for k, x in (("VIX", v), ("VIX9D", v * rng.uniform(0.85, 1.12)), ("VXN", v * 1.2)):
                rows[k].append([d.isoformat(), round(x * 1.01, 2), round(x * 1.05, 2), round(x * 0.95, 2), round(x, 2), 0])
            s, q = s2, q2
        d += dt.timedelta(days=1)
    for k, rs in rows.items():
        with open(folder / f"{k}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["date", "open", "high", "low", "close", "volume"])
            w.writerows(rs)
    return folder


def run(cls, market, start=dt.date(2021, 1, 4), end=dt.date(2023, 6, 30), cash=100_000, **kw):
    lo, hi = cls().option_window()
    return run_backtest(cls, start=start, end=end, cash=cash, slippage=1.0,
                        data=CSVSource(market), chains=VixChainSource(market, max_days=hi + 5), **kw)


def opens(r):
    return [l["message"] for l in r.logs if " OPEN " in l["message"]]


# ------------------------------------------------------------------ registry / contract

def test_new_strategies_registered_long_premium():
    for n in NEW:
        cls = L.REGISTRY[n]
        assert cls.PREMIUM == "long" and cls.IN_SCOPE
        assert cls.param_space()["premium_mode"]["default"] in ("debit_only", "long_only")
    assert set(NEW) <= {s["name"] for s in L.list_strategies(premium="long")}


# ------------------------------------------------------------------ engine open session

def test_open_session_sees_only_open_prices(market):
    seen = []

    class Probe(Algorithm):
        def initialize(self):
            self.set_start_date(2021, 3, 1)
            self.set_end_date(2021, 3, 10)
            self.add_equity("SPY")
            self.trade_at_open = True

        def on_data(self, data):
            b = data.bars["SPY"]
            seen.append((data.session, data.time, b.open, b.close))

    run_backtest(Probe, data=CSVSource(market))
    sessions = [s for s, *_ in seen]
    assert sessions[:4] == ["open", "close", "open", "close"]
    for (s1, t1, o1, c1), (s2, t2, o2, c2) in zip(seen[::2], seen[1::2]):
        assert t1.date() == t2.date() and t1.hour == 9 and t2.hour == 16
        assert c1 == o1 == o2          # open step: no later prices


def test_default_algorithms_get_no_open_session(market):
    sessions = []

    class Probe(Algorithm):
        def initialize(self):
            self.set_start_date(2021, 3, 1)
            self.set_end_date(2021, 3, 5)
            self.add_equity("SPY")

        def on_data(self, data):
            sessions.append(data.session)

    run_backtest(Probe, data=CSVSource(market))
    assert sessions and set(sessions) == {"close"}


# ------------------------------------------------------------------ VIX-model chain

def test_vix_chain_prices_and_expiries(market):
    src = VixChainSource(market, max_days=60)
    d = dt.datetime(2022, 3, 2, 16)
    vix = next(float(r["close"]) for r in csv.DictReader(open(market / "VIX.csv")) if r["date"] == "2022-03-02")
    ch = src.option_chain("SPY", d, 400.0)
    exps = sorted({q.contract.expiry for q in ch.quotes})
    assert all(is_trading_day(e) for e in exps)
    # before daily expiries existed: Mon/Wed/Fri only in the first week
    assert all(e.weekday() in (0, 2, 4) for e in exps if (e - d.date()).days <= 7)
    e30 = min(exps, key=lambda e: abs((e - d.date()).days - 30))
    atm = min((q for q in ch.quotes if q.contract.expiry == e30 and q.contract.is_call), key=lambda q: abs(q.contract.strike - 400))
    assert atm.iv == pytest.approx(0.85 * vix / 100, rel=0.08)
    assert all(q.ask >= q.bid >= 0 for q in ch.quotes)
    # daily expiries after Nov 2022, including today (0DTE) at the open
    ch2 = src.option_chain("SPY", dt.datetime(2023, 3, 7, 9, 30), 400.0)
    near = sorted({q.contract.expiry for q in ch2.quotes})[:3]
    assert near[0] == dt.date(2023, 3, 7) and near[1] == dt.date(2023, 3, 8)


# ------------------------------------------------------------------ strategies

@pytest.mark.parametrize("name", NEW)
def test_new_strategy_runs_and_only_buys(name, market):
    cls = L.REGISTRY[name]
    if name == "tail_hedge":
        cls = cls.with_params(max_iv_pct=1.0)
    r = run(cls, market)
    assert not [l for l in r.logs if l["level"] == "error"]
    assert opens(r), name
    assert not [m for m in opens(r) if "premium=-" in m]       # never a net credit


def test_overnight_drift_holds_close_to_open(market):
    r = run(L.OvernightDrift.with_params(trend_ma=0), market, end=dt.date(2021, 9, 30))
    fills = sorted((f.time, f.quantity) for o in r.orders for f in (o.fills or []))
    assert fills
    buys = [t for t, q in fills if q > 0]
    sells = [t for t, q in fills if q < 0]
    assert all(t.hour == 16 for t in buys) and all(t.hour == 9 for t in sells)
    for b in buys[:-1]:
        nxt = min(s for s in sells if s > b)
        assert (nxt.date() - b.date()).days == 1   # weekends skipped: always the next morning


def test_dealer_gamma_is_same_day(market):
    r = run(L.DealerGamma.with_params(mode="follow", min_gap=0.002), market, start=dt.date(2022, 11, 14))
    assert r.trades
    for t in r.trades:
        assert t.entry_time.date() == t.exit_time.date() and t.entry_time.hour == 9


def test_stat_arb_trades_both_legs_together(market):
    r = run(L.SpyQqqStatArb.with_params(entry_z=1.5), market)
    by_tag = {}
    for t in r.trades:
        by_tag.setdefault(t.tag, []).append(t)
    assert by_tag
    for tag, legs in by_tag.items():
        assert "#" in tag and len(legs) == 2
        unders = {("QQQ" if "QQQ" in sym else "SPY") for t in legs for sym in t.symbols}
        assert unders == {"SPY", "QQQ"}
        assert legs[0].exit_time == legs[1].exit_time


def test_seasonality_windows():
    s = Seasonality.with_params()()
    s.p = s.resolve_params()
    s.fomc = fomc_days()
    s.today = dt.date(2024, 1, 30)          # last-but-one... Jan 31 2024 is the last trading day
    assert [w[0] for w in s._active_windows()] == ["pre_fomc"]          # FOMC on Jan 31
    s.today = dt.date(2024, 1, 31)
    w = {n: (x, sess) for n, x, sess in s._active_windows()}
    assert w["month_end"][0] == dt.date(2024, 2, 5)                     # 3rd trading day of Feb
    s.today = dt.date(2024, 3, 8)                                       # Friday before OPEX week (Mar 15)
    assert ("opex", dt.date(2024, 3, 15), "close") in s._active_windows()
    assert dt.date(2017, 3, 15) in fomc_days() and dt.date(2026, 12, 9) in fomc_days()


def test_rsi_extremes():
    assert rsi([100 - i for i in range(30)]) < 5
    assert rsi([100 + i for i in range(30)]) > 95


def test_extract_trades_merges_pairs(market):
    from quantdb.research.strategy_backtest import extract_trades
    r = run(L.SpyQqqStatArb.with_params(entry_z=1.5), market)
    tr = extract_trades(r)
    assert tr and all(t["legs"] >= 2 for t in tr)
    assert all(t["basis"] > 0 and t["ret"] >= -1.01 for t in tr)
