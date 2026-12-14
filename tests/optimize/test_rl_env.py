import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env

from quantdb.optimize import synthetic as syn
from quantdb.optimize.rl import (StrategyAllocationEnv, baselines, evaluate, make_features, rollout, time_splits,
                                 train_cem)

MKT = syn.synthetic_market("2015-01-01", "2020-12-31", seed=5)
FEATS = make_features(MKT)
SLEEVES = pd.DataFrame({"short_vol": syn.short_vol_sleeve(MKT, {}), "trend": syn.trend_sleeve(MKT, {}),
                        "buy_hold": syn.buy_hold_sleeve(MKT)})


def env(**kw):
    return StrategyAllocationEnv(SLEEVES, FEATS, episode_len=60, seed=0, **kw)


def test_passes_gymnasium_checker():
    check_env(env(), skip_render_check=True)
    check_env(env(discrete=True), skip_render_check=True)


def test_no_lookahead_action_earns_next_day():
    e = env(cost_bps=0, cash_rate=0)
    e.reset(options={"full": True})
    _, _, _, _, info = e.step(np.array([10.0, -10, -10, -10]))  # all-in short_vol
    assert info["date"] == SLEEVES.index.intersection(FEATS.index)[1]
    assert info["ret"] == pytest.approx(SLEEVES.loc[info["date"], "short_vol"], abs=1e-6)


def test_costs_charged_on_turnover():
    e = env(cost_bps=100, cash_rate=0)
    e.reset(options={"full": True})
    _, _, _, _, info = e.step(np.array([-10.0, -10, -10, 10]))  # stay in cash
    assert info["ret"] == pytest.approx(0.0, abs=1e-6)
    _, _, _, _, info = e.step(np.array([10.0, -10, -10, -10]))  # move all to short_vol: turnover 2
    assert info["ret"] == pytest.approx(SLEEVES.loc[info["date"], "short_vol"] - 0.02, abs=1e-6)


def test_drawdown_stop_terminates():
    bad = SLEEVES.copy()
    bad["short_vol"] = -0.05
    e = StrategyAllocationEnv(bad, FEATS, episode_len=None, max_drawdown_stop=0.2)
    e.reset(options={"full": True})
    term = False
    for _ in range(10):
        *_, term, _, _ = e.step(np.array([10.0, -10, -10, -10]))
        if term:
            break
    assert term


def test_cem_trains_and_evaluates():
    sp = time_splits(FEATS.index[200:], 0.6, 0.2)
    tr = StrategyAllocationEnv(SLEEVES, FEATS, *sp["train"], episode_len=126, seed=0)
    va = StrategyAllocationEnv(SLEEVES, FEATS, *sp["val"], scaler=tr.scaler)
    te = StrategyAllocationEnv(SLEEVES, FEATS, *sp["test"], scaler=tr.scaler)
    pol, hist = train_cem(tr, va, iterations=4, population=12, episodes_per_eval=2)
    assert len(hist) == 4
    table = evaluate(te, {"rl": pol, **baselines(te, SLEEVES.loc[sp["train"][0]:sp["train"][1]])})
    assert "rl" in table.index and "equal_weight" in table.index
    assert sp["train"][1] < sp["val"][0] < sp["val"][1] < sp["test"][0]
    ro = rollout(te, pol)
    assert np.allclose(ro["weights"].sum(axis=1), 1.0)
