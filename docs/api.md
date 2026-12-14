# QuantDB HTTP API

The contract between the web UI (`web/`) and the Python engine (`quantdb/server.py`).
JSON over HTTP, all routes under `/api`. Start the server with `python -m quantdb serve`
(binds 127.0.0.1:8000). Dates are ISO `YYYY-MM-DD`; times are ISO datetimes.
Returns and rates are fractions (0.05 = 5%).

The UI reads responses through `web/src/api/normalize.ts`, so small naming differences
(noted below as "engine sends") are tolerated. Change this file first when the contract changes.

> **Security:** `POST /api/backtests` runs the submitted Python. Keep the server on localhost.

## Market data

| Route | Returns |
|---|---|
| `GET /api/health` | `{ok: true, version, engine}` |
| `GET /api/datasets` | `Dataset[]` |
| `GET /api/brokers` | `{id, description}[]`: fee presets `schwab`, `ibkr`, `tastytrade`, `zero` |
| `GET /api/symbols?q=` | `SymbolInfo[]` (engine sends `string[]`) |
| `GET /api/bars?symbol=&start=&end=&dataset=` | `Bar[]` |
| `GET /api/expiries?symbol=&date=&dataset=` | `string[]` of expiry dates listed on `date` |
| `GET /api/chain?symbol=&date=&expiry=&dataset=` | `OptionChain` |

```ts
Dataset    { id, name, description, kind?: 'options'|'equities'|'mixed', source?, start?, end?,
             symbols?: number, status?: 'ready'|'not_configured'|'syncing'|'error', notes? }
SymbolInfo { symbol, name, has_options, datasets: string[] }
Bar        { t, open, high, low, close, volume }
OptionChain{ symbol, date, underlying_price, expiry, rows: OptionQuote[] }
OptionQuote{ contract /* engine sends `symbol` */, expiry, strike, type: 'call'|'put',
             bid, ask, mid?, last, volume, open_interest, iv, delta, gamma, theta, vega }
```

Greeks are per one contract unit (not times 100): theta per calendar day, vega per 1 vol point.
Any of `iv`, the Greeks or `last` may be `null`; the UI shows a dash.

Dataset ids: `synthetic` (Black-Scholes chains over simulated prices), `yahoo` (Yahoo prices,
modeled chains), `dolthub` (real end-of-day chains from DoltHub `post-no-preference/options`),
`csv` (your own files in `QUANTDB_DATA_DIR`).

## Backtests

| Route | Body / returns |
|---|---|
| `POST /api/backtests` | `BacktestRequest` → `{id}` |
| `GET /api/backtests` | `BacktestSummary[]`, newest first |
| `GET /api/backtests/{id}` | `Backtest` (poll while `status` is `running`) |
| `GET /api/backtests/{id}/stream` | SSE of `{status, progress, error}` until done |
| `GET /api/backtests/{id}/report` | Standalone HTML report |
| `POST /api/backtests/{id}/cancel` | Stop a running backtest; returns its summary. Ends as `cancelled` within one simulated day. No-op if finished, 404 if unknown. |
| `DELETE /api/backtests/{id}` | Delete |

```ts
BacktestRequest { name, code /* Python defining one Algorithm subclass */, start, end, cash,
                  symbols: string[], dataset, fees /* $ per contract */,
                  slippage /* 0 = mid, 1 = far side of spread */, benchmark?, parameters?: {},
                  broker? /* fee preset, default 'schwab'; `fees` overrides the per-contract rate */,
                  settlement? /* 'close' (default): options are closed on expiry day, never exercised
                                 (those orders are tagged "close before expiry"); 'physical'; 'cash' */,
                  margin? /* 'cash' (default) | 'portfolio' (approximate portfolio margin) */ }
BacktestSummary { id, name, status: 'queued'|'running'|'completed'|'failed'|'cancelled',
                  progress /* 0..1 */, created_at, finished_at?, start, end, dataset,
                  stats: Stats | null, error? }
Backtest = BacktestSummary & {
  code, traceback?, runtime_seconds?,
  equity:  { t, equity, cash?, benchmark, drawdown /* <= 0 */ }[],
  greeks:  { t, delta, gamma, theta, vega }[],          // portfolio totals in $ terms
  trades:  { group?, symbols: string[] /* or symbol */, entry_time, exit_time, pnl, fees, tag }[],
  orders:  { id, time, type, status, quantity?, limit_price?, tag, message?, fee,
             legs: { symbol, quantity, price }[] }[],
  logs:    { time /* or t */, level, message /* or msg */ }[],
  charts:  { [chart]: { series: { [name]: { t, value }[] } } },   // from self.plot()
  open_positions?: [],
}
Stats { start_equity, final_equity, total_return, cagr, volatility, sharpe, sortino,
        max_drawdown, calmar, longest_drawdown_days, trades, win_rate, avg_win, avg_loss,
        profit_factor /* null when there are no losses */, expectancy, fees,
        benchmark_return, alpha, beta }
```

## CSV dataset format

Set `QUANTDB_DATA_DIR` to a folder holding:

- `<SYMBOL>.csv`: `date, open, high, low, close, volume` (optional `adj close`)
- `<SYMBOL>_options.csv`, one file for all dates: `date, expiration, strike, right` (`C`/`P` or
  `call`/`put`), `bid, ask`, optional `last, volume, open_interest, iv, delta, gamma, theta, vega, rho`

Headers are case-insensitive. Dates may be `YYYY-MM-DD`, `MM/DD/YYYY` or `YYYYMMDD`.
Missing IV and Greeks are computed from the mid price.
