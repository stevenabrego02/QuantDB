# QuantDB

An open source, event-driven **options backtesting engine** in Python, aiming at the core of
what QuantConnect does, for free. No required dependencies (pure Python); optional
`yfinance` for prices and `fastapi` for the HTTP API.

## What's in v0.1

| Area | What it does |
| --- | --- |
| Event loop | Daily `on_data(slice)` loop with bars + option chains, resting limit orders, expiry settlement, equity / drawdown / Greeks recorded every step |
| Option chains | Filter by DTE, strikes around ATM, delta, expiry; IV and Greeks computed from mid when a source lacks them |
| Pricing | Black-Scholes-Merton price, delta, gamma, theta, vega, rho; implied vol (Newton + bisection) |
| Orders | Market, limit, multi-leg combo market/limit (net debit/credit), liquidate, cancel |
| Fills | Mid + configurable fraction of the half-spread (`slippage` 0..1); equity slippage in bps |
| Costs | Broker presets (default **Charles Schwab / thinkorswim**: $0.65/contract, buy-to-close waiver at $0.05 or less, plus ORF, FINRA TAF and SEC fees); IBKR, tastytrade and zero-fee presets |
| Expiration | Default: never exercise, options still held are sold/bought back on expiry day (or N days before). Optional OCC-style exercise/assignment into shares, or cash settlement |
| Margin | `cash` (default, no leverage: worst loss at expiry over a price grid) or `portfolio` (approximate portfolio margin: largest loss on a ±15% move, Black-Scholes revaluation) |
| Strategies | `OptionStrategies`: covered call, protective put, straddle, strangle, vertical spreads, iron condor, iron butterfly, butterflies, calendar, custom |
| Reports | Sharpe, Sortino, CAGR, max drawdown, Calmar, win rate, profit factor, alpha/beta vs benchmark, trade log, JSON export, self-contained HTML report |
| Data | Yahoo prices, DoltHub free historical chains, your own CSVs, or modeled (synthetic) chains |
| API | FastAPI server for the web UI (`python -m quantdb serve`), see `docs/api.md` |

## Quick start

```bash
pip install -e ".[all,dev]"
python -m quantdb run examples/iron_condor.py --html report.html          # offline, synthetic data
python -m quantdb run examples/wheel.py --dataset yahoo --start 2022-01-01  # real SPY prices, modeled chains
python -m quantdb run examples/iron_condor.py --dataset dolthub            # real EOD chains (slow first run, cached)
python -m quantdb run examples/iron_condor.py --param symbol=QQQ            # same strategy on QQQ
python -m quantdb fetch --start 2020-01-01                                  # preload SPY/QQQ chains from DoltHub
python -m quantdb serve                                                     # HTTP API on 127.0.0.1:8000
pytest
```

## Writing a strategy

```python
from quantdb import Algorithm, OptionStrategies, OptionRight

class ShortPut(Algorithm):
    def initialize(self):
        self.set_start_date(2023, 1, 1)
        self.set_end_date(2023, 12, 31)
        self.set_cash(100_000)
        self.spy = self.add_option("SPY", lambda c: c.dte_between(20, 45).strikes_around(20))

    def on_data(self, data):
        if self.portfolio.invested:
            return
        chain = data.chains[self.spy]
        put = chain.nearest_delta(-0.25, OptionRight.PUT, chain.expiry_nearest_dte(30))
        self.market_order(put.contract, -1)
```

Run it from Python with `run_backtest(ShortPut, start=..., end=..., parameters={...})`;
read parameters inside the strategy with `self.get_parameter("name", default)`.

## Data sources (all free)

* **synthetic**: GBM prices + modeled chains. Offline; for tests and demos.
* **yahoo**: real daily prices from Yahoo Finance via `yfinance`, with chains modeled by
  Black-Scholes using trailing realized vol x a premium plus put skew. Yahoo has no
  historical option chains, so these are a model, not market quotes.
* **dolthub**: real end-of-day chains (bid/ask/IV/Greeks) from the public DoltHub
  `post-no-preference/options` database, roughly 2019 onward. Stored in one SQLite file
  (`~/.quantdb/options.sqlite`); preload with `python -m quantdb fetch --start 2020-01-01`.

The platform focuses on **SPY and QQQ**: real-data loaders and the API only serve those two
(override with `QUANTDB_SYMBOLS=SPY,QQQ,IWM`). Examples take `--param symbol=QQQ`.
* **csv**: bring your own: `<dir>/SPY.csv` (date, open, high, low, close, volume) and
  `<dir>/SPY_options.csv` (date, expiration, strike, right, bid, ask, optional iv/Greeks).

## News, events and regime signals

`quantdb.signals` adds what a discretionary or quant desk watches besides price: scheduled events
(FOMC, CPI, jobs report, OPEX, earnings), VIX level and term structure, credit and policy
uncertainty, global events (GDELT, geopolitical risk) and headline sentiment. Everything is stored
point-in-time, read in strategies as `self.signals`, fed to the optimizer/RL allocator as features,
and tested for out-of-sample value. See [docs/signals.md](docs/signals.md).

## Assumptions to review (marked GUESS in the code)

* Decisions and fills both use end-of-day quotes (standard for EOD data).
* European Black-Scholes is used for Greeks/IV on American options; early exercise is not modeled.
* Default costs: Schwab schedule as of December 2026; fills at mid + half of the half-spread.
* Early assignment of short options is not modeled.
* Margin is a simplified risk-based model, not a broker's Reg-T or portfolio margin.
* Options ITM by $0.01 or more at expiry are exercised/assigned.
* DoltHub table/column names are taken from its public docs and were not reachable from the build environment.

## Live trading (Schwab / thinkorswim)

Dry-run by default; see [docs/live-trading.md](docs/live-trading.md).

```bash
python -m quantdb live login                          # browser login, repeat every 7 days
python -m quantdb live buy SPY270115C00500000 1 1.25  # buy to open at a $1.25 limit
python -m quantdb live watch --take-profit 0.5        # auto-close before expiry + exits
python -m quantdb live kill --flatten                 # stop everything
```

## Layout

```
quantdb/
  algorithm.py   Algorithm base class (QuantConnect-style API)
  engine.py      event loop, order handling, expiry settlement
  greeks.py      Black-Scholes, Greeks, implied vol
  data/          Bar, OptionQuote, OptionChain, Slice; data sources
  execution.py   fill/slippage and commission models
  portfolio.py   cash, positions, trade grouping, margin
  strategies.py  multi-leg builders
  results.py     statistics, JSON and HTML reports
  runner.py      run_backtest(), dataset selection
  server.py      FastAPI HTTP API
  optimize/      parameter search, walk-forward, overfitting guards, RL allocation
  signals/       point-in-time news, events and regime signals (docs/signals.md)
  live/          Schwab live trading: OAuth, orders, tracking, safety layer (dry-run by default)
examples/        iron condor, wheel, long straddle
tests/
```

## Strategy library

`quantdb.library` ships 15 tunable options strategies (variance risk
premium, delta-hedged straddles, implied vs realized, term structure, skew, dispersion,
earnings vol, condors, spreads, covered calls, the wheel, plus long straddles, debit spreads and pre-earnings run-ups for small buy-to-open accounts). See [docs/strategies.md](docs/strategies.md).
