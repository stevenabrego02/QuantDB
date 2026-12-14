# Optimization and reinforcement learning

`quantdb.optimize` searches strategy parameters honestly and trains RL agents on top of the backtester.
Install with `pip install -e .[optimize]` (add `.[rl]` for stable-baselines3/PyTorch).

## Pieces

| Module | What it does |
|---|---|
| `space` | `SearchSpace` / `Param` (float, int, bool, choice; step, log scale). `SearchSpace.from_strategy(cls)` reads a library strategy's `param_space()`. |
| `runner` | `EngineRunner` runs the real engine (`quantdb.run_backtest`), injecting params via `get_parameter` or `with_params`. `FunctionRunner` wraps any `f(params, start, end) -> daily returns` for fast vectorized research. `CostModel` holds fees ($0.65/contract) and slippage (fraction of half-spread). |
| `sweep` | `grid_search`, `random_search`, `run_trials` (parallel with `n_jobs`). Keeps every trial's returns for the guards. |
| `walkforward` | `walk_forward`: rolling or anchored folds, purge gap between train and test, `robust_pick` (choose a parameter plateau, not a spike), stitched out-of-sample curve, walk-forward efficiency. |
| `overfit` | Deflated Sharpe ratio, probability of backtest overfitting (CSCV), block-bootstrap Sharpe CI, `guard_report` pass/warn/fail. |
| `metrics` | Sharpe, Sortino, CAGR, max drawdown, Calmar, CVaR, log growth, PSR/DSR. Any of `sharpe, sortino, cagr, calmar, log_growth, total_return, mean_return` can be the objective. |
| `rl` | `StrategyAllocationEnv` (Gymnasium), `make_features`, `time_splits`, `build_sleeves`, `train_cem` (numpy, no GPU), `train_sb3` (PPO/SAC/A2C), `baselines`, `evaluate`. |

Examples: `examples/optimize/demo_synthetic.py` (all features, about 30 s) and
`examples/optimize/iron_condor_walkforward.py` (real engine, about 3 min).

## Workflow

1. Write the strategy with `self.get_parameter("name", default)` for anything tunable.
2. `walk_forward(EngineRunner(...), MyStrategy, space, start, end, objective="log_growth")`.
   Judge the stitched out-of-sample curve, never the in-sample best.
3. `print(guard_report(sweep=wf.sweeps[-1], walk_forward=wf))`. A FAIL means the edge is plausibly luck.
4. For RL: turn several validated strategies into sleeves (`build_sleeves`), build features, split
   train / val / test in time order, train on train, pick on val, report test once against baselines.

## Why the RL agent allocates across strategies

Each sleeve is a full engine backtest (fills, fees, assignment), so the agent learns *which strategy to
run and how much* given the market state (realized vol, IV rank, volatility risk premium, trend). That is
learnable from 2019+ daily data. An agent that picks individual option contracts needs far more data and a
steppable engine; that's a later upgrade.

## Objective: expected return vs expected log return

Maximizing raw expected return rewards leverage without limit: one bad day can wipe out the account
even when the average looks great. The default reward is log growth (`reward="log"`), which maximizes the
long-run compounded growth rate (Kelly). `"return"`, `"mean_var"` and `"dsr"` (differential Sharpe) are
available too, plus a drawdown penalty and a hard drawdown stop.

## Guesses to revisit

- Slippage 0.5 of half-spread and $0.65/contract match the engine defaults; raise slippage for illiquid strikes.
- Purge gap of 30 days assumes a 30-45 DTE book.
- Guard thresholds (DSR 0.95, PBO 0.25/0.5, walk-forward efficiency 0.5) are rules of thumb.
- Cash earns 4%/yr in the RL env. Search Sharpe uses rf = 0; the engine's own Sharpe subtracts its rf.
- `synthetic.py` sleeves are P&L proxies for tests and demos, not option backtests.
