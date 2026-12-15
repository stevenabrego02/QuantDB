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

## Per-trade sizing, risk and expected value (`sizing.py`)

Every trade can carry its own math. `evaluate_trade(...).explain()` prints it, and
`examples/optimize/ev_sized_put_spread.py` writes it to the backtest log for each trade.

**1. Payoff.** For legs with quantity q_i, strike K_i and fill price c_i (mid -/+ slippage x half-spread),
P&L at expiry per unit = 100 x sum_i q_i (intrinsic_i(S_T) - c_i) - fees.
Max loss, max gain and breakevens follow exactly, because the payoff is piecewise linear in S_T.
Unlimited-risk structures (naked short calls) are never sized.

**2. Expected value.** EV = E[P&L(S_T)], averaged over 200,000 simulated expiry prices.
- *Market-implied:* S_T lognormal at the option's implied vol with drift = risk-free rate. At fair prices, EV
  here is about 0 minus costs. That's what "the market has priced it" means.
- *Your real-world view:* the underlying's own past moves over the same horizon (fat tails kept), with the old
  drift removed and rescaled to your vol forecast.
- Edge = EV(real) - EV(market). For options sellers it is mostly the volatility risk premium: implied vol
  above the vol that actually happens. No view different from the price means no edge.

**3. Size (Kelly).** Let R = P&L / max loss for each simulated outcome, so R >= -1. The Kelly fraction
f* = argmax_f E[log(1 + f R)] is the share of equity to put at risk that maximizes long-run compounded growth.
For a win/lose bet it reduces to f* = p - q/b (b = win/loss). We bet k x f* (k = 1/2 by default), capped at
`max_risk_pct` of equity (5% default), and contracts = floor(that x equity / max loss per contract).
Why less than full Kelly: f* is computed from estimated inputs, and betting above the true f* hurts growth faster
than betting below it. At k x Kelly you keep k(2 - k) of the maximum growth rate, and the chance equity ever
falls to x of its peak is about x^(2/k - 1). Full Kelly gives a 50% chance of halving; half Kelly gives 75% of the
growth with a 12.5% chance of halving.
Kelly assumes trades happen one after another. Positions open at the same time on the same underlying are one
bet, so the per-trade cap should be read as a portfolio cap across correlated positions.

**4. Is the expectancy really positive?** `TradeStats` on a backtest's closed trades:
- expectancy E = p x avg win + (1 - p) x avg loss
- standard error s/sqrt(n), t = E / SE, P(EV > 0) from Student's t, and a bootstrap 95% CI
- trades needed for 95% confidence, about (1.645 s / E)^2
- the Kelly scale on the current size, and again at the CI lower bound, so you only scale up what the data supports
- a Monte Carlo of the next N trades: spread of final equity, P(loss), drawdown odds

**5. Did the model's EV come true?** `ev_calibration(predicted, realized)` pairs each trade's predicted dollar EV
with its realized P&L. A large shortfall means the EV inputs are too optimistic, so shrink them before trusting
the sizes. In the example on synthetic data, a vol forecast that used only the last 21 days predicted +$331 per
trade and realized -$220 (t = -1.8). Using the higher of 21-day and 1-year vol cut the gap but still fell short.
That is the check to run on DoltHub data before scaling.

## RL strategy-switching study (`quantdb.research.rl_sleeves`, `quantdb.research.rl_allocator`)

A purged walk-forward test of an RL agent that moves a $5K account between the systematic SPY/QQQ strategies.
`rl/fast.py` steps a whole population of policies at once, so the agent can be retrained in every fold; a test checks it
matches the Gymnasium env exactly. Results and method are in `research/rl/REPORT.md`. The verdict: it did not beat
holding a call out of sample, and the overfitting checks caught it.
