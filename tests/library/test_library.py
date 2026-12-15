import datetime as dt
import json
import math
import random

import pytest

import quantdb.library as L
from quantdb import GBMSource, SyntheticChainSource, run_backtest
from quantdb.library import signals as S
from quantdb.library.strategies.cross_asset import parse_event_dates

START, END = dt.date(2022, 1, 3), dt.date(2022, 12, 30)


def run(cls, start=START, end=END, **kw):
    return run_backtest(cls, start=start, end=end, cash=100_000, **kw)


def opens(result):
    return [l for l in result.logs if " OPEN " in str(l)]


# ------------------------------------------------------------ parameter contract

def test_registry_and_param_space_are_json():
    listing = L.list_strategies(include_out_of_scope=True)
    assert len(listing) == len(L.ALL_STRATEGIES) == 24
    json.dumps(listing)
    for cls in L.ALL_STRATEGIES.values():
        for name, spec in cls.param_space().items():
            assert set(spec) >= {"default", "low", "high", "kind", "choices", "log_scale", "description"}
            if spec["kind"] in ("int", "float") and spec["low"] is not None:
                assert spec["low"] <= spec["default"] <= spec["high"], (cls.NAME, name)
            if spec["kind"] == "choice":
                assert spec["default"] in spec["choices"], (cls.NAME, name)


def test_with_params_validates_and_bakes_in():
    cls = L.VolRiskPremium.with_params(put_delta=-0.25, target_dte="40")
    assert cls()._OVERRIDES == {"put_delta": -0.25, "target_dte": 40}
    with pytest.raises(KeyError):
        L.VolRiskPremium.with_params(nope=1)
    with pytest.raises(ValueError):
        L.VolRiskPremium.with_params(put_delta=0.5)
    with pytest.raises(ValueError):
        L.VolRiskPremium.with_params(structure="butterfly")
    # chained overrides keep earlier values
    cls2 = cls.with_params(call_delta=0.2)
    assert cls2._OVERRIDES["put_delta"] == -0.25 and cls2._OVERRIDES["call_delta"] == 0.2


def test_engine_parameters_reach_strategy():
    seen = {}

    class Probe(L.IronCondor):
        def maybe_enter(self, data):
            seen.update(self.p.as_dict())
            return False

    run(Probe, end=dt.date(2022, 1, 20), parameters={"put_delta": -0.3, "wing_pct": 0.05})
    assert seen["put_delta"] == -0.3 and seen["wing_pct"] == 0.05


# ------------------------------------------------------------ every strategy runs

@pytest.mark.parametrize("name", sorted(L.ALL_STRATEGIES))
def test_strategy_runs_on_synthetic(name):
    r = run(L.ALL_STRATEGIES[name], end=dt.date(2022, 9, 30))
    assert r.stats is not None


@pytest.mark.parametrize("name", ["vol_risk_premium", "delta_hedged_straddle", "implied_vs_realized",
                                  "skew_trade", "iron_condor", "iron_butterfly", "credit_spread",
                                  "wheel", "covered_call"])
def test_strategy_trades(name):
    assert opens(run(L.REGISTRY[name])), name


def test_short_vol_earns_premium_when_iv_exceeds_rv():
    # Synthetic chains price IV at 1.15x trailing realized vol on a constant-vol GBM,
    # so a delta-hedged short straddle should make money before costs.
    r = run(L.DeltaHedgedStraddle, start=dt.date(2021, 1, 4), end=dt.date(2023, 12, 29), fees=0, slippage=0)
    assert r.stats["total_return"] > 0


def test_delta_hedge_keeps_book_near_flat():
    deltas = []

    class Probe(L.DeltaHedgedStraddle):
        def on_data(self, data):
            super().on_data(data)
            if self.book:
                gross = sum(abs(l.qty) for p in self.book for l in p.legs) * 100 * 0.5
                band = max(10.0, self.p.hedge_band * gross)
                deltas.append(abs(self.portfolio_greeks()["delta"]) / band)

    run(Probe, end=dt.date(2022, 6, 30))
    # engine-side net delta stays inside the re-hedge band (small slack for greeks drift)
    assert deltas and max(deltas) <= 1.5


# ------------------------------------------------------------ surfaces with structure

class ShapedChains(SyntheticChainSource):
    """Synthetic chains with a term-structure slope and earnings-style event bumps."""

    def __init__(self, slope=0.0, events=None, move=0.0, **kw):
        super().__init__(**kw)
        self.slope, self.events, self.move = slope, events or {}, move

    def iv_for(self, symbol, d, spot, strike, t):
        iv = super().iv_for(symbol, d, spot, strike, t)
        iv *= 1 + self.slope * (min(t * 365, 180) / 90 - 1 / 3)
        for ev in self.events.get(symbol, []):
            exp = d + dt.timedelta(days=round(t * 365))
            if d <= ev < exp and t > 0:
                iv = math.sqrt(iv * iv + self.move ** 2 / t)
        return iv


def test_term_structure_trades_contango():
    chains = ShapedChains(slope=0.25, max_days=200)
    r = run(L.TermStructure, data=GBMSource(s0=400, sigma=0.18), chains=chains)
    o = opens(r)
    assert o and all("term_structure" in str(x) for x in o)


def test_term_structure_idle_on_flat_curve():
    r = run(L.TermStructure.with_params(contango_entry=0.05), data=GBMSource(s0=400, sigma=0.18),
            chains=ShapedChains(slope=0.0, max_days=200))
    assert not opens(r)


def _fridays_after(start, n, gap_weeks=13):
    d = start + dt.timedelta(days=(3 - start.weekday()) % 7)  # Thursdays
    return [d + dt.timedelta(weeks=gap_weeks * i) for i in range(n)]


def test_earnings_with_given_dates():
    evs = _fridays_after(dt.date(2022, 2, 1), 4)
    chains = ShapedChains(events={"AAPL": evs}, move=0.05)
    spec = "AAPL:" + ",".join(d.isoformat() for d in evs)
    r = run(L.EarningsVol.with_params(event_dates=spec, min_ratio=0.5),
            data=GBMSource(s0=150, sigma=0.25), chains=chains)
    o = opens(r)
    assert len(o) == len(evs)
    closes = [l for l in r.logs if "CLOSE earnings_vol (post_event)" in str(l)]
    assert len(closes) == len(evs)


def test_earnings_infer_mode_fires_near_events():
    evs = _fridays_after(dt.date(2022, 2, 1), 4)
    chains = ShapedChains(events={"AAPL": evs}, move=0.06)
    r = run(L.EarningsVol, data=GBMSource(s0=150, sigma=0.25), chains=chains)
    assert opens(r)


def test_parse_event_dates():
    out = parse_event_dates("aapl:2023-02-02,2023-05-04; MSFT:2023-01-24")
    assert out["AAPL"] == [dt.date(2023, 2, 2), dt.date(2023, 5, 4)]
    assert out["MSFT"] == [dt.date(2023, 1, 24)]


# ------------------------------------------------------------ signal math

def _gbm(n=600, sigma=0.2, seed=1):
    rnd = random.Random(seed)
    o, h, l, c = [], [], [], []
    p = 100.0
    for _ in range(n):
        op = p
        path = [op]
        for _ in range(390):  # minute path for H/L (range estimators are biased low on coarse paths)
            path.append(path[-1] * math.exp(rnd.gauss(0, sigma / math.sqrt(252 * 390))))
        p = path[-1]
        o.append(op); h.append(max(path)); l.append(min(path)); c.append(p)
    return o, h, l, c


def test_realized_vol_estimators_recover_sigma():
    o, h, l, c = _gbm()
    assert S.close_to_close(c, 500) == pytest.approx(0.2, rel=0.1)
    assert S.yang_zhang(o, h, l, c, 500) == pytest.approx(0.2, rel=0.15)
    assert S.har_forecast(c, 21) == pytest.approx(0.2, rel=0.3)


def test_constant_maturity_interpolates_total_variance():
    pts = [(30, 0.20), (90, 0.20)]
    assert S.constant_maturity(pts, 60) == pytest.approx(0.20)
    v = S.constant_maturity([(30, 0.30), (90, 0.20)], 60)
    assert 0.20 < v < 0.30
    assert v == pytest.approx(math.sqrt((0.09 * 30 + (0.04 * 90 - 0.09 * 30) * 0.5) / 60))


def test_implied_correlation_bounds():
    assert S.implied_correlation(0.2, [0.2, 0.2, 0.2], [1, 1, 1]) == pytest.approx(1.0)
    # uncorrelated equal-weight basket of 4 names at 20% vol -> index vol 10%
    assert S.implied_correlation(0.1, [0.2] * 4, [1] * 4) == pytest.approx(0.0, abs=1e-9)


def test_event_variance_recovers_move():
    sd, move = 0.25, 0.05
    t1, t2 = 10, 38
    iv1 = math.sqrt(sd ** 2 + move ** 2 / (t1 / 365))
    iv2 = math.sqrt(sd ** 2 + move ** 2 / (t2 / 365))
    assert math.sqrt(S.event_variance(iv1, t1, iv2, t2)) == pytest.approx(move, rel=1e-6)


def test_bs_fallback_matches_engine():
    from quantdb import bs_greeks as eng
    ours = S.bs_greeks(100, 105, 0.25, 0.3, r=0.03, call=True)
    theirs = eng(100, 105, 0.25, 0.03, 0.3, True)
    assert ours["delta"] == pytest.approx(theirs.delta, rel=1e-6)
    assert ours["gamma"] == pytest.approx(theirs.gamma, rel=1e-6)


# ------------------------------------------------------------ small accounts / long premium

def test_premium_mode_guard_rails():
    class Probe(L.IronCondor):
        def maybe_enter(self, data):
            ch = self.chain(); exp = self.expiry()
            if exp is None:
                return False
            c = self.atm(ch, exp, True); p = self.atm(ch, exp, False)
            far = self.by_strike(ch, exp, self.spot() * 1.05, True)
            out["naked"] = self.allowed_structure([(c, -1), (p, -1)])
            out["long"] = self.allowed_structure([(c, 1), (p, 1)])
            out["bull_call"] = self.allowed_structure([(c, 1), (far, -1)])
            return False

    out = {}
    run(Probe.with_params(premium_mode="debit_only"), end=dt.date(2022, 1, 10))
    assert out["naked"] and out["long"] is None and out["bull_call"] is None
    out.clear()
    run(Probe.with_params(premium_mode="long_only"), end=dt.date(2022, 1, 10))
    assert out["naked"] and out["long"] is None and out["bull_call"]


def _only_long_or_debit(result):
    return [str(l) for l in result.logs if " OPEN " in str(l) and "premium=-" in str(l)]


@pytest.mark.parametrize("name", ["long_straddle", "debit_spread"])
def test_long_premium_strategies_trade_on_5k(name):
    r5 = run_backtest(L.REGISTRY[name], start=dt.date(2021, 1, 4), end=dt.date(2023, 12, 29), cash=5_000)
    assert opens(r5), name
    assert not _only_long_or_debit(r5)            # never a net credit
    assert not [l for l in r5.logs if "rejected" in str(l)]


@pytest.mark.parametrize("name", ["vol_risk_premium", "iron_condor", "delta_hedged_straddle"])
def test_small_account_blocks_short_premium(name):
    r = run_backtest(L.small_account(L.REGISTRY[name]), start=dt.date(2021, 1, 4), end=dt.date(2022, 12, 30), cash=5_000)
    assert not opens(r)


def test_small_account_mixed_strategy_only_buys():
    r = run_backtest(L.small_account(L.ImpliedVsRealized), start=dt.date(2021, 1, 4), end=dt.date(2022, 12, 30), cash=5_000)
    assert opens(r) and not _only_long_or_debit(r)
    assert not [l for l in r.logs if "rejected" in str(l)]


def test_pre_earnings_runup_exits_before_event():
    evs = _fridays_after(dt.date(2022, 2, 1), 4)
    spec = "AAPL:" + ",".join(d.isoformat() for d in evs)
    r = run_backtest(L.PreEarningsRunup.with_params(event_dates=spec), start=START, end=END, cash=5_000,
                     data=GBMSource(s0=150, sigma=0.25), chains=ShapedChains(events={"AAPL": evs}, move=0.05))
    assert opens(r)
    held_over = []
    book_open = {}
    for l in r.logs:
        m = str(l["message"] if isinstance(l, dict) else l)
        day = dt.date.fromisoformat(m[:10]) if m[:4].isdigit() else None
        if " OPEN " in m:
            book_open["x"] = day
        elif " CLOSE " in m:
            book_open.pop("x", None)
        for ev in evs:
            if day and day >= ev and "x" in book_open and book_open["x"] < ev:
                held_over.append((m, ev))
    assert not held_over


def test_list_strategies_filters_by_premium():
    longs = {s["name"] for s in L.list_strategies(premium="long", include_out_of_scope=True)}
    assert longs == {"long_straddle", "debit_spread", "pre_earnings_runup", "momentum", "mean_reversion",
                     "overnight_drift", "calendar_spread", "dealer_gamma", "tail_hedge", "vix_regime",
                     "seasonality", "spy_qqq_stat_arb"}


def test_universe_is_spy_and_qqq():
    out = {"dispersion", "earnings_vol", "pre_earnings_runup"}
    assert set(L.ALL_STRATEGIES) - set(L.REGISTRY) == out
    assert {s["name"] for s in L.list_strategies()} == set(L.REGISTRY)
    for cls in L.REGISTRY.values():
        want = ["SPY,QQQ"] if cls.NAME == "spy_qqq_stat_arb" else ["SPY", "QQQ"]
        assert cls.param_space()["symbol"]["choices"] == want
    with pytest.raises(ValueError):
        L.IronCondor.with_params(symbol="AAPL")


def test_runs_on_qqq():
    r = run(L.IronCondor.with_params(symbol="QQQ"), data=GBMSource(s0=350, sigma=0.22))
    assert opens(r) and all("QQQ" in str(o) or "iron_condor" in str(o) for o in opens(r))
