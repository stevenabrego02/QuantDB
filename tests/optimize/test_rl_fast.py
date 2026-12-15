import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")
from quantdb.optimize import synthetic as syn
from quantdb.optimize.rl import StrategyAllocationEnv, make_features
from quantdb.optimize.rl.fast import DiscreteSim, train_cem_fast

MKT = syn.synthetic_market("2015-01-01", "2019-12-31", seed=11)
FEATS = make_features(MKT)
SLEEVES = pd.DataFrame({"short_vol": syn.short_vol_sleeve(MKT, {}), "trend": syn.trend_sleeve(MKT, {}),
                        "buy_hold": syn.buy_hold_sleeve(MKT)})


@pytest.mark.parametrize("every", [1, 5])
def test_fast_sim_matches_gym_env(every):
    env = StrategyAllocationEnv(SLEEVES, FEATS, episode_len=None, discrete=True, include_cash=False,
                                cost_bps=75, decision_every=every, max_drawdown_stop=1.0)
    F = env.F.astype(float)
    sim = DiscreteSim(F, env.R, cost=0.0075, decision_every=every)
    theta = np.random.default_rng(0).normal(0, 1, sim.dim)
    W, b = sim.split(theta[None])
    obs, _ = env.reset(options={"full": True})
    total, done = 0.0, False
    while not done:
        a = int(np.argmax(obs @ W[0] + b[0]))
        obs, r, term, trunc, _ = env.step(a)
        total += r
        done = term or trunc
    fast = sim.run(theta[None], 0, len(env.dates) - 1)[0]
    assert fast == pytest.approx(total, rel=1e-6, abs=1e-9)


def test_fast_cem_learns_to_avoid_a_losing_sleeve():
    T = 600
    R = np.column_stack([np.full(T, -0.002), np.full(T, 0.001)])
    F = np.random.default_rng(0).normal(size=(T, 3))
    sim = DiscreteSim(F, R, cost=0.0, decision_every=1)
    theta, hist = train_cem_fast(sim, (0, 400), (400, 599), iterations=10, population=32, episodes=3)
    _, rets, acts = sim.run(theta[None], 400, 599, record=True)
    assert (acts[:, 0] == 1).mean() > 0.95
