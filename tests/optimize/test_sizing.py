import math

import numpy as np
import pytest

pytest.importorskip("scipy")
from quantdb.optimize.sizing import (LegSpec, TradeSpec, TradeStats, binary_kelly, drawdown_probability,
                                     ev_calibration, evaluate_trade, kelly_fraction, lognormal_terminal)


def put_spread():
    return TradeSpec([LegSpec(480, "P", -1, 1.60), LegSpec(475, "P", 1, 0.50)], underlying=500, dte=30,
                     fee_per_contract=0.0)


def test_payoff_geometry():
    s = put_spread()
    assert s.net_premium == pytest.approx(110)
    assert s.max_gain == pytest.approx(110)
    assert s.max_loss == pytest.approx(390)
    assert s.breakevens == [pytest.approx(478.9, abs=0.01)]
    naked_call = TradeSpec([LegSpec(520, "C", -1, 2.0)], 500, 30)
    assert math.isinf(naked_call.max_loss)


def test_kelly_matches_closed_form():
    p, w, l = 0.6, 1.0, 1.0
    r = np.array([w] * 60 + [-l] * 40, dtype=float)
    assert kelly_fraction(r) == pytest.approx(binary_kelly(p, w, l), abs=1e-3) == pytest.approx(0.2, abs=1e-3)
    assert kelly_fraction(np.array([1.0, -1.0, -1.0])) == 0.0  # negative EV -> no bet


def test_drawdown_rule():
    assert drawdown_probability(1.0, 0.5) == pytest.approx(0.5)
    assert drawdown_probability(0.5, 0.5) == pytest.approx(0.125)


def test_fair_price_has_zero_ev_and_is_skipped():
    # price the legs at their risk-neutral value -> EV ~ 0 before fees -> no trade after fees
    st = lognormal_terminal(500, 30, 0.2, drift=0.0, n=400_000)
    fair = lambda k: float(np.maximum(k - st, 0).mean())
    spec = TradeSpec([LegSpec(480, "P", -1, fair(480)), LegSpec(475, "P", 1, fair(475))], 500, 30)
    d = evaluate_trade(spec, 100_000, st, st)
    assert abs(d.ev + spec.fees) < 2.0
    assert d.contracts == 0


def test_positive_edge_is_sized_and_capped():
    spec = put_spread()
    real = lognormal_terminal(500, 30, 0.12, drift=0.04)
    d = evaluate_trade(spec, 100_000, real, kelly_multiple=0.5, max_risk_pct=0.02)
    assert d.ev > 0 and d.kelly > 0
    assert d.risk_dollars <= 0.02 * 100_000 + 1e-6
    assert d.contracts == int(0.02 * 100_000 // spec.max_loss)
    assert "Kelly" in d.explain()


def test_trade_stats_and_calibration():
    rng = np.random.default_rng(0)
    pnl = np.where(rng.random(400) < 0.85, 100.0, -300.0)  # EV = +40
    ts = TradeStats(pnl, np.full(400, 10_000.0))
    s = ts.summary()
    assert s["expectancy"] == pytest.approx(pnl.mean())
    assert 0 < s["kelly_multiplier_lcb"] <= s["kelly_multiplier"]
    mc = ts.monte_carlo(n_trades=50, n_paths=500)
    assert 0 <= mc["p_loss"] <= 1
    cal = ev_calibration([50.0] * 400, pnl)
    assert cal["shortfall_mean"] < 0 and cal["p_model_too_optimistic"] > 0.9
