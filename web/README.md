# QuantDB web UI

A browser front end for the QuantDB options backtesting engine, in the spirit of
QuantConnect's research and backtest views. React + TypeScript + Vite, with the Monaco
editor (bundled locally, works offline) and Recharts.

## Run it

```bash
cd web
npm install
npm run dev            # http://localhost:5173
```

With no engine running, the UI uses a **built-in stub** that makes up synthetic prices,
chains and backtests in the browser (a yellow banner says so). To use the real engine:

```bash
pip install -e '.[server]'      # from the repo root
python -m quantdb serve         # http://127.0.0.1:8000
```

then open **Settings** and set the engine URL to `/` (the dev server proxies `/api` to
port 8000) or to `http://127.0.0.1:8000`. Set `QUANTDB_API` to proxy elsewhere.
`npm run build` writes a static site to `web/dist/`.

## Pages

- **Strategy Lab**: Python editor with autocomplete for the `quantdb.Algorithm` API,
  starter templates (iron condor, covered call, wheel, long straddle), backtest settings
  (dates, cash, data source, fees, slippage). Ctrl+S saves, Ctrl+Enter runs.
- **Backtest results**: KPIs (return, CAGR, Sharpe, Sortino, drawdown, win rate, profit
  factor…), equity vs. benchmark, drawdown, monthly returns heatmap, trade P&L histogram,
  trade log and order log (filter, sort, CSV export), portfolio Greeks over time, custom
  `self.plot()` charts, logs, the code as it ran, and a link to the engine's HTML report.
- **Backtests**: history with sorting and filtering; tick up to three runs to compare them.
- **Option chain**: any symbol and date, expiry chips, calls/puts side by side with IV and
  Greeks, in-the-money shading, volatility smile, open interest by strike, and a
  **position builder**: click bids and asks to add legs and see net premium, max
  profit/loss, breakevens, net Greeks and a payoff chart (at expiry and today).
- **Data**: datasets and their status, symbol search, price history with stats and CSV export.
- **Settings**: engine URL with a connection test, defaults, reset local data.

Strategies are saved in the browser's local storage for now.

## Code map

- `src/api/types.ts`: the API types (the contract is `docs/api.md`)
- `src/api/client.ts`: picks the stub or the HTTP client; `normalize.ts` adapts engine responses
- `src/api/mock.ts`: the stub API
- `src/pages/*`: one file per page; `src/components/*`: charts, tables, editor
