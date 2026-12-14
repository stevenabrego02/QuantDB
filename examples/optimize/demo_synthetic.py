"""End-to-end optimization demo on the synthetic market (runs in about a minute).

1. random-search the short-vol sleeve's parameters on 2015-2020
2. walk-forward the same search across 2015-2024
3. run the overfitting guards
4. train an RL allocator over short-vol / trend / tail-hedge / buy-and-hold
   sleeves and compare it with baselines on a held-out test window

python examples/optimize/demo_synthetic.py
"""
from functools import partial

import pandas as pd

from quantdb.optimize import FunctionRunner, SearchSpace, guard_report, random_search, walk_forward
from quantdb.optimize import synthetic as syn
from quantdb.optimize.rl import (StrategyAllocationEnv, baselines, evaluate, make_features, time_splits, train_cem)

pd.set_option("display.width", 160)
mkt = syn.synthetic_market("2012-01-01", "2024-12-31", seed=7)


def short_vol(params, start, end):  # top-level so it can run in worker processes
    return syn.short_vol_sleeve(mkt, params, start, end)


runner = FunctionRunner(short_vol, "short_vol")
space = SearchSpace.from_dict(syn.SHORT_VOL_SPACE)

print("== 1. random search, 2013-2018, objective = log growth ==")
sw = random_search(runner, None, space, "2013-01-01", "2018-12-31", objective="log_growth", n_trials=80)
print(sw.table.sort_values("score", ascending=False).head(5)[["iv_rank_min", "size", "rv_stop", "score", "sharpe", "max_drawdown"]])

print("\n== 2. walk-forward: 2y train, 30d purge, 6m test, robust plateau pick ==")
wf = walk_forward(runner, None, space, "2013-01-01", "2024-12-31", objective="log_growth", n_trials=40)
print(wf.report().round(3).to_string())
print("stitched OOS:", {k: round(v, 3) for k, v in wf.oos_stats.items()})
print("walk-forward efficiency:", round(wf.efficiency, 3))

print("\n== 3. overfitting guards ==")
print(guard_report(sweep=sw, walk_forward=wf))

print("\n== 4. RL allocator ==")
feats = make_features(mkt)
splits = time_splits(feats.index[260:], train=0.6, val=0.2)  # skip a year of feature warm-up
tr0, tr1 = splits["train"]
# sleeve params chosen on TRAIN only, so the test window stays unseen
sv_params = random_search(runner, None, space, tr0, tr1, objective="log_growth", n_trials=60).best_params
sleeves = pd.DataFrame({
    "short_vol": syn.short_vol_sleeve(mkt, sv_params),
    "trend": syn.trend_sleeve(mkt, {"fast": 20, "slow": 100}),
    "tail_hedge": syn.tail_hedge_sleeve(mkt, {"iv_rank_max": 0.2, "size": 0.5}),
    "buy_hold": syn.buy_hold_sleeve(mkt),
})
mk = partial(StrategyAllocationEnv, sleeves, feats, reward="log", cost_bps=10, max_leverage=1.0)
train_env = mk(start=tr0, end=tr1, episode_len=252, seed=0)
val_env = mk(*splits["val"], scaler=train_env.scaler)
test_env = mk(*splits["test"], scaler=train_env.scaler)
policy, hist = train_cem(train_env, val_env, iterations=25, population=40)
print(f"trained; best val reward {hist['val'].max():.4f}")
pols = {"rl_cem": policy, **baselines(test_env, sleeves.loc[tr0:tr1])}
print(f"test window {splits['test'][0].date()}..{splits['test'][1].date()}")
print(evaluate(test_env, pols).round(3).to_string())
