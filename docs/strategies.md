# Strategy library (`quantdb.library`)

Fifteen options strategies in the style of systematic volatility desks, written for the
QuantDB engine and **daily end-of-day data** (DoltHub `post-no-preference/options`, 2019+,
or Schwab snapshots). Every strategy exposes its knobs as typed, bounded parameters so the
optimizer can search them.

> These are public-research versions of well-known ideas, not anyone's proprietary book.
> Firms like HRT and Citadel Securities make most of their options money from market making,
> latency and order flow, which cannot be reproduced on EOD data. What *can* be studied on
> daily data are the systematic premia their vol desks also trade: variance risk premium,
> term structure, skew, correlation and event vol.

## Universe: SPY and QQQ

The project trades **SPY and QQQ only**, to keep the options database small and fast. Every
in-scope strategy takes `symbol` as a choice of `SPY` or `QQQ` (default SPY), and
`quantdb.library.REGISTRY` holds only those 12 strategies, so the optimizer sees just them.

Three strategies need single stocks and are **parked, not deleted**: `dispersion` (index vs
components), `earnings_vol` and `pre_earnings_runup` (index ETFs have no earnings). They are in
`ALL_STRATEGIES` and `list_strategies(include_out_of_scope=True)`, and still run if you pass
tickers.

## Quick use

```python
import datetime as dt
from quantdb import run_backtest
from quantdb.library import REGISTRY, list_strategies

cls = REGISTRY["vol_risk_premium"].with_params(structure="iron_condor", put_delta=-0.20)
res = run_backtest(cls, start=dt.date(2020, 1, 2), end=dt.date(2024, 12, 31), dataset="dolthub")
print(res.stats)
```

From the web UI / `POST /api/backtests`, paste:

```python
from quantdb.library import DeltaHedgedStraddle
class MyStrategy(DeltaHedgedStraddle):
    pass
```

and pass parameter overrides in `parameters` (read through `get_parameter`).

## Parameter contract (for the optimizer)

* `Strategy.param_space()` returns `{name: {default, low, high, kind, choices, log_scale, step?, description, tunable}}`, all plain JSON.
  `kind` is `float | int | bool | choice | str`. `tunable: false` marks identity settings (ticker, cash, event dates) that a search should leave alone.
* `Strategy.with_params(**overrides)` validates and returns a subclass the engine instantiates with no arguments; chaining keeps earlier overrides.
* Inside a strategy, values are on `self.p.<name>`. Engine `parameters={...}` also apply (overrides from `with_params` win).
* `quantdb.library.list_strategies()` lists every strategy with style, description, feasibility note and parameters.

Shared parameters (all strategies): `risk_per_trade` (max-loss budget for defined-risk trades), `margin_per_trade` (budget for undefined-risk trades, using a 20%-of-notional Reg-T style proxy), `max_positions`, `entry_every_days`, `exit_dte`, `profit_take`, `stop_loss`, `max_spread_pct`, `hedge_band`. Sizing is also capped by the engine's own buying-power model, and hedged books keep half the buying power free for the stock hedge. Multi-leg entries and exits go out as one combo order, so a position is either fully on or not on at all.

## Small accounts and buy-to-open trading

Most of what vol desks harvest is *selling* premium, which needs margin and more capital than
a ~$5K account that buys to open and sells to close. Three guard rails make the library safe
for that style:

* `premium_mode` on every strategy: `any` (default), `debit_only` (net-debit trades whose short
  legs are covered: debit spreads, calendars, long options) or `long_only` (bought options only).
  Anything that breaks the mode is skipped and logged, never sent.
* `allow_hedge=False` turns off stock delta hedges a small account cannot fund.
* `min_one_max_pct` lets a strategy take one contract when its risk is at most that share of
  equity, so $5K accounts are not sized to zero.

`quantdb.library.small_account(cls)` applies all three (debit_only, no hedges, 35% one-contract
cap). `list_strategies(premium="long")` lists the strategies built for this style:

| Name | Idea | Main knobs |
| --- | --- | --- |
| `long_straddle` | Buy an ATM straddle or cheaper strangle when IV is cheap vs a realized-vol forecast and low in its 1-year range | `max_vrp`, `max_iv_rank`, `structure`, `leg_delta`, `target_dte`, `exit_dte` |
| `debit_spread` | Bull call / bear put vertical in the direction of a moving-average trend or breakout, skipping expensive-IV days; exits on signal flip | `signal`, `fast`, `slow`, `direction`, `long_delta`, `width_pct`, `max_iv_rank` |
| `pre_earnings_runup` *(parked: needs single stocks)* | Buy a straddle some days before earnings and sell before the announcement, trading the IV run-up without holding the crush | `entry_days_before`, `exit_days_before`, `max_entry_iv_premium`, `min_dte_after_event` (+ `event_dates`) |

Mixed strategies work in `debit_only` too: `implied_vs_realized` then only takes its long-vol
side, `term_structure` its debit calendars, `skew_trade` its covered put structures. Pure
short-premium strategies open nothing in these modes, by design.

On a $5K account one SPY straddle costs $1,500 to $2,000, so position counts are small and
results lumpy. QQQ straddles cost a bit less than SPY's at similar vol.

## The strategies

| Name | Style | Idea | Main knobs |
| --- | --- | --- | --- |
| `vol_risk_premium` | short vol | Sell puts / strangles / condors when IV30 exceeds a realized-vol forecast; IV-rank gate; skip during vol spikes | `structure`, `put_delta`, `call_delta`, `wing_delta`, `min_vrp`, `min_iv_rank`, `spike_mult`, `target_dte`, `delta_hedge` |
| `delta_hedged_straddle` | short vol, delta-neutral | Short ATM straddle hedged daily; P&L ≈ ½ Γ S² (σ²implied − σ²realized) | `min_vrp`, `hedge_band`, `target_dte`, `profit_take`, `stop_loss` |
| `implied_vs_realized` | long/short vol | Z-score of IV30 minus RV forecast; short rich vol, buy cheap vol and gamma-scalp; exit on mean reversion | `z_entry`, `z_exit`, `allow_long`, `allow_short`, `rv_forecast` |
| `term_structure` | relative value | Calendar straddles on the 30d/90d IV slope: carry in contango, optional reverse calendar when inverted | `front_dte`, `back_dte`, `contango_entry`, `backwardation_entry`, `allow_reverse`, `vega_neutral` |
| `skew_trade` | relative value | Z-score of normalized 25Δ skew; sell rich puts vs calls (risk reversal) or a 1x2 put ratio, delta-hedged | `z_entry`, `z_exit`, `leg_delta`, `structure`, `allow_long_skew` |
| `dispersion` *(parked: needs single stocks)* | correlation | Short index straddle, long vega-weighted component straddles when implied correlation exceeds realized | `min_spread`, `exit_spread`, `corr_window`, `target_dte` (+ `symbol`, `weights`) |
| `earnings_vol` *(parked: needs single stocks)* | event vol | Sell front straddle / iron fly / calendar at the close before earnings, exit next close; filter on implied vs past realized moves | `structure`, `min_ratio`, `wing_pct`, `max_front_dte` (+ `event_dates`, `timing`) |
| `iron_condor` | defined-risk short vol | Delta-targeted short strikes, fixed-width wings | `put_delta`, `call_delta`, `wing_pct`, filters |
| `iron_butterfly` | defined-risk short vol | Short ATM straddle with wings | `wing_pct`, filters |
| `credit_spread` | directional short vol | Put or call vertical with optional moving-average trend filter | `side`, `short_delta`, `wing_pct`, `trend_filter` |
| `covered_call` | income | Buy-write, rolling the short call | `call_delta`, `stock_fraction`, `exit_dte` |
| `wheel` | income | Cash-secured puts, then covered calls after assignment (switches the engine to physical settlement) | `put_delta`, `call_delta`, `profit_take` |

Signals live in `quantdb/library/signals.py`: close-to-close, Parkinson, Yang-Zhang and EWMA realized vol; a HAR-style forecast; constant-maturity ATM IV (total-variance interpolation); 25Δ skew; implied event variance from a term-structure kink; CBOE-style implied and realized correlation. All pure Python, like the engine. Signals need about 60 trading days of history before most strategies trade, so start backtests a quarter before the period you care about.

## What EOD data can and cannot do

**Works on daily data**
* Variance risk premium, IV vs RV, term structure, skew: the signals are daily anyway, and the published research on them uses daily closes.
* Earnings vol: US earnings come out between two closes, so "sell at the close before, buy back at the next close" is exactly what EOD data can test. You do need the dates.
* Classic spreads, condors, wheel, covered calls.

**Works, with caveats**
* Delta hedging is once a day at the close. Desks hedge intraday; daily hedging adds hedging error (noise) but keeps the expected P&L sign. Long-gamma scalping captures only close-to-close moves, so the long-vol side of `implied_vs_realized` is weaker than it would be live.
* Stops are checked at the close only. A crash day shows the closing loss, not the intraday low, so **tail losses of short-vol strategies are understated**.
* Dispersion is limited to a handful of components (DoltHub has the large caps); the basket is a proxy for the index and leaves basis risk. Desks use hundreds of names and variance swaps.
* Earnings `infer` mode guesses event dates from a front-month IV kink. It misses some events and fires on others; pass real dates for serious tests.
* HAR coefficients are fixed textbook-sized values (marked GUESS), not refit; daily squared returns stand in for intraday realized variance.

**Not feasible without intraday or order-book data**
* Market making, quoting the spread, order-flow internalization (how HRT and Citadel Securities mostly earn).
* Intraday gamma scalping, 0DTE strategies, trading the announcement minute.
* Realistic fills for illiquid strikes: fills are mid plus a fraction of the quoted EOD spread.

Upgrade path for intraday: Databento OPRA or ThetaData.

## Results on synthetic data

`dataset="synthetic"` prices options off a constant-vol GBM with IV set to 1.15× trailing realized vol and a flat term structure, so it only checks that strategies run and that the short-vol sign is right (a delta-hedged short straddle earns money before costs; that is a test). The numbers say nothing about real markets. `term_structure` and `earnings_vol` do not trade on it because the synthetic surface has no slope and no events; the tests use a shaped surface for them. Run on `dolthub` for real evaluation.

## Marked guesses to revisit

* `margin_model` (`engine`, `cash`, `portfolio`) sets the engine's margin model; `portfolio` suits delta-hedged books.
* `margin_proxy` 20% of notional for naked shorts (Reg-T style); the engine's own cash-account margin model is stricter and caps sizes further.
* Default thresholds (`min_vrp`, `z_entry`, `contango_entry`, `min_spread`, `infer_kink`) are starting points for the optimizer, not fitted values.
* Dispersion default weights are rough top-of-SPY sizes; supply real weights for your period.
