import math
from datetime import date, datetime

import pytest

from quantdb import (Algorithm, BacktestEngine, CommissionModel, FillModel, GBMSource, OptionContract, OptionRight,
                     OptionStrategies, SyntheticChainSource, bs_greeks, bs_price, implied_vol)
from quantdb.data.models import Bar, OptionChain, OptionQuote, Slice
from quantdb.orders import Fill
from quantdb.portfolio import Portfolio
from quantdb.runner import load_algorithm_class, run_backtest


# ---------------------------------------------------------------- pricing

def test_bs_known_value_and_parity():
    # Hull example: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    c = bs_price(42, 40, 0.5, 0.1, 0.2, True)
    p = bs_price(42, 40, 0.5, 0.1, 0.2, False)
    assert c == pytest.approx(4.76, abs=0.01)
    assert p == pytest.approx(0.81, abs=0.01)
    assert c - p == pytest.approx(42 - 40 * math.exp(-0.05), abs=1e-9)


def test_greeks_match_finite_differences():
    s, k, t, r, v = 100, 105, 0.25, 0.03, 0.3
    g = bs_greeks(s, k, t, r, v, True)
    h = 0.01
    assert g.delta == pytest.approx((bs_price(s + h, k, t, r, v, True) - bs_price(s - h, k, t, r, v, True)) / (2 * h), rel=1e-4)
    assert g.gamma == pytest.approx((bs_price(s + h, k, t, r, v, True) - 2 * g.price + bs_price(s - h, k, t, r, v, True)) / h ** 2, rel=1e-3)
    assert g.vega == pytest.approx((bs_price(s, k, t, r, v + 0.005, True) - bs_price(s, k, t, r, v - 0.005, True)) / 0.01 / 100, rel=1e-4)
    assert g.theta == pytest.approx(-(bs_price(s, k, t, r, v, True) - bs_price(s, k, t - 1 / 365, r, v, True)), rel=1e-2)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8, 2.0])
def test_implied_vol_roundtrip(is_call, vol):
    price = bs_price(100, 90, 0.4, 0.02, vol, is_call)
    assert implied_vol(price, 100, 90, 0.4, 0.02, is_call) == pytest.approx(vol, abs=1e-4)


def test_implied_vol_rejects_arbitrage():
    assert implied_vol(0.01, 100, 50, 0.5, 0.0, True) is None  # below intrinsic


# ---------------------------------------------------------------- portfolio, fills, margin

T0 = datetime(2024, 1, 2, 16)
C = OptionContract("XYZ", date(2024, 2, 16), 100.0, OptionRight.CALL)
P = OptionContract("XYZ", date(2024, 2, 16), 95.0, OptionRight.PUT)


def test_fill_cash_and_realized_pnl():
    pf = Portfolio(10_000)
    pf.apply_fill(Fill(T0, C, 2, 3.0, 1.3, 1))
    assert pf.cash == pytest.approx(10_000 - 600 - 1.3)
    pf.apply_fill(Fill(T0, C, -2, 4.0, 1.3, 2))
    assert pf.realized_pnl == pytest.approx(200)
    assert not pf.invested
    assert len(pf.trades) == 1 and pf.trades[0].pnl == pytest.approx(200 - 2.6)


def test_fill_model_slippage():
    q = OptionQuote(C, 1.00, 1.20, 100, T0)
    assert FillModel(slippage=0).option_price(q, 1) == pytest.approx(1.10)
    assert FillModel(slippage=1).option_price(q, 1) == pytest.approx(1.20)
    assert FillModel(slippage=1).option_price(q, -1) == pytest.approx(1.00)
    assert FillModel(slippage=0.5).option_price(q, -1) == pytest.approx(1.05)
    assert CommissionModel(per_contract=0.65).fee(C, -3) == pytest.approx(1.95)


def test_margin_requirements():
    pf = Portfolio(100_000)
    pf.marks["XYZ"] = 100
    assert pf.margin_requirement([(P, -1)]) == pytest.approx(9_500)  # cash-secured put
    lp = OptionContract("XYZ", P.expiry, 90.0, OptionRight.PUT)
    assert pf.margin_requirement([(P, -1), (lp, 1)]) == pytest.approx(500)  # spread width
    assert pf.margin_requirement([("XYZ", 100), (C, -1)]) == pytest.approx(0)  # covered call
    assert pf.margin_requirement([(C, -1)]) > 9_000  # naked call charged at a 2x move


# ---------------------------------------------------------------- engine


def flat_source(prices):
    class Src(GBMSource):
        def underlying_bars(self, symbol, start, end):
            out, d, i = [], start, 0
            from datetime import timedelta
            while d <= end and i < len(prices):
                if d.weekday() < 5:
                    p = prices[i]
                    out.append(Bar(datetime.combine(d, datetime.min.time()).replace(hour=16), p, p, p, p, 1))
                    i += 1
                d += timedelta(days=1)
            return out
    return Src()


def test_short_put_assigned_physically():
    class A(Algorithm):
        def initialize(self):
            self.set_start_date(2024, 1, 2); self.set_end_date(2024, 1, 31); self.set_cash(50_000)
            self.add_option("XYZ")
            self.set_settlement("physical")
            self.set_commission_model(CommissionModel(per_contract=0.65))
            self.assigned = []

        def on_data(self, data):
            if self.time.date() == date(2024, 1, 2):
                chain = data.chains["XYZ"]
                exp = chain.expiry_nearest_dte(10)  # Friday 2024-01-12
                self.market_order(chain.nearest_strike(100, OptionRight.PUT, exp).contract, -1)

        def on_assignment(self, contract, quantity):
            self.assigned.append((contract, quantity))

    prices = [100] * 5 + [95] * 20  # ends below the strike
    algo = A()
    res = BacktestEngine(algo, flat_source(prices), SyntheticChainSource()).run()
    assert algo.assigned and algo.assigned[0][1] == -1
    assert algo.portfolio["XYZ"].quantity == 100
    # equity ~= start + premium - fees - (100 - 95)*100
    prem = res.orders[0].fills[0].price * 100
    assert res.equity[-1] == pytest.approx(50_000 + prem - 0.65 - 500, abs=1)


def test_iron_condor_expires_worthless_keeps_credit():
    class A(Algorithm):
        def initialize(self):
            self.set_start_date(2024, 1, 2); self.set_end_date(2024, 2, 20); self.set_cash(20_000)
            self.add_option("XYZ")
            self.set_settlement("cash")
            self.set_commission_model(CommissionModel(per_contract=0.65))

        def on_data(self, data):
            if not self.portfolio.invested and self.time.date() == date(2024, 1, 2):
                ch = data.chains["XYZ"]
                exp = ch.expiry_nearest_dte(30)
                self.buy(OptionStrategies.iron_condor(ch, exp, put_strike=90, call_strike=110, wing=5), 1)

    algo = A()
    res = BacktestEngine(algo, flat_source([100] * 40), SyntheticChainSource()).run()
    o = res.orders[0]
    assert o.status.value == "filled" and len(o.fills) == 4
    credit = -sum(f.price * f.quantity for f in o.fills) * 100
    assert credit > 0
    assert not algo.portfolio.invested
    assert len(res.trades) == 1 and res.trades[0].pnl == pytest.approx(credit - 4 * 0.65, abs=0.01)
    assert res.equity[-1] == pytest.approx(20_000 + credit - 2.6, abs=0.01)


def test_limit_order_waits_for_price():
    class A(Algorithm):
        def initialize(self):
            self.set_start_date(2024, 1, 2); self.set_end_date(2024, 1, 20)
            self.add_equity("XYZ")

        def on_data(self, data):
            if self.time.date() == date(2024, 1, 2):
                self.limit_order("XYZ", 10, 95)

    algo = A()
    algo.fill_model = FillModel(equity_slippage_bps=0)
    res = BacktestEngine(algo, flat_source([100, 99, 97, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94]), None).run()
    assert res.orders[0].status.value == "filled"
    assert res.orders[0].fills[0].time.date() == date(2024, 1, 5)


def test_buying_power_rejects_oversized_order():
    class A(Algorithm):
        def initialize(self):
            self.set_start_date(2024, 1, 2); self.set_end_date(2024, 1, 10); self.set_cash(5_000)
            self.add_option("XYZ")

        def on_data(self, data):
            if self.time.date() == date(2024, 1, 2):
                ch = data.chains["XYZ"]
                self.market_order(ch.atm(OptionRight.PUT, ch.expiry_nearest_dte(30)).contract, -5)

    res = BacktestEngine(A(), flat_source([100] * 10), SyntheticChainSource()).run()
    assert res.orders[0].status.value == "invalid"


def test_examples_run_and_serialize(tmp_path):
    import json
    import pathlib
    for f in sorted(pathlib.Path(__file__).parent.parent.joinpath("examples").glob("*.py")):
        res = run_backtest(f, start=date(2023, 1, 1), end=date(2023, 6, 30))
        d = json.loads(res.to_json())
        assert d["equity"] and "sharpe" in d["stats"]
        assert "<svg" in res.to_html(tmp_path / "r.html")


def test_load_algorithm_class():
    cls = load_algorithm_class("from quantdb import Algorithm\nclass Foo(Algorithm):\n    pass\n")
    assert cls.__name__ == "Foo"
    with pytest.raises(ValueError):
        load_algorithm_class("x = 1")


def test_close_mode_never_exercises():
    class A(Algorithm):
        def initialize(self):
            self.set_start_date(2024, 1, 2); self.set_end_date(2024, 1, 31)
            self.add_option("XYZ")  # default settlement: close before expiry

        def on_data(self, data):
            if self.time.date() == date(2024, 1, 2):
                ch = data.chains["XYZ"]
                exp = ch.expiry_nearest_dte(10)
                self.buy(OptionStrategies.straddle(ch, exp, 100), 1)  # one leg ends deep ITM

    algo = A()
    res = BacktestEngine(algo, flat_source([100] * 5 + [120] * 20), SyntheticChainSource()).run()
    assert not algo.portfolio.invested and algo.portfolio["XYZ"].quantity == 0
    closes = [o for o in res.orders if o.tag == "close before expiry"]
    assert len(closes) == 1 and closes[0].status.value == "filled"
    assert closes[0].fills[0].time.date() == date(2024, 1, 12)
    assert len(res.trades) == 1
    assert not any("assigned" in l["message"] or "exercised" in l["message"] for l in res.logs)


def test_schwab_fees():
    m = CommissionModel.schwab()
    assert m.fee(C, 1, 2.00) == pytest.approx(0.65 + 0.002)
    # selling: + FINRA TAF + SEC fee on $200 of proceeds
    assert m.fee(C, -1, 2.00) == pytest.approx(0.65 + 0.002 + 0.00279 + 200 * 20.60 / 1e6, abs=1e-4)
    assert m.fee(C, 2, 0.05, closing=True) == pytest.approx(2 * 0.002)  # buy-to-close waiver
    assert m.fee("XYZ", 100, 50.0) == 0.0


def test_portfolio_margin_is_looser_and_allows_hedges():
    pf = Portfolio(100_000)
    pf.marks["XYZ"] = 100
    pf.as_of = T0
    pf.ivs[C] = 0.3
    cash_req = pf.margin_requirement([(C, -1)])
    pf.margin_mode = "portfolio"
    pm_req = pf.margin_requirement([(C, -1)])
    assert 0 < pm_req < cash_req
    # short call hedged with 50 shares needs less than the naked call
    assert pf.margin_requirement([(C, -1), ("XYZ", 50)]) < pm_req
    # short stock: loss on a 15% rally
    assert pf.margin_requirement([("XYZ", -100)]) == pytest.approx(1500)


def test_dolthub_store_and_symbol_limit(tmp_path):
    from quantdb.data.sources import DoltHubOptionsSource

    calls = []

    class Fake(DoltHubOptionsSource):
        def _query(self, sql):
            calls.append(sql)
            return [{"date": "2024-01-02", "act_symbol": "SPY", "expiration": "2024-01-19", "strike": 470,
                     "call_put": "Call", "bid": 5.1, "ask": 5.3, "vol": 0.13, "delta": 0.52, "gamma": 0.03,
                     "theta": -0.2, "vega": 0.3, "rho": 0.1}]

    src = Fake(store=tmp_path / "o.sqlite")
    t = datetime(2024, 1, 2, 16)
    ch = src.option_chain("SPY", t, 472.0)
    assert len(ch) == 1 and ch.quotes[0].contract.is_call and ch.quotes[0].delta == 0.52
    src.option_chain("SPY", t, 472.0)
    assert len(calls) == 1  # second read comes from the local store
    with pytest.raises(ValueError):
        src.option_chain("AAPL", t, 190.0)
