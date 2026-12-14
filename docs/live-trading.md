# Live trading through the Schwab API

`quantdb.live` places, tracks and closes option trades in a Schwab (thinkorswim) account through
the Schwab Trader API. Orders placed through the API show up in thinkorswim like any other order.

**Dry-run is the default.** Nothing reaches Schwab unless both of these are set:

```bash
QUANTDB_LIVE_MODE=live
QUANTDB_LIVE_CONFIRM=I_ACCEPT_REAL_ORDERS
```

In dry-run every order runs through the same safety checks, is written to the journal
(`~/.quantdb/live_journal.jsonl`) and "fills" at its limit price in a local paper book
(`~/.quantdb/paper_book.json`). With Schwab credentials set, dry-run still reads real quotes.

## Setup (Windows PowerShell)

1. At developer.schwab.com, open your app and set its callback URL to `https://127.0.0.1:8182`
   (any https URL works; it must match exactly). Order limit: 120/minute is the most Schwab allows.
2. Set credentials as environment variables, never in the repo:

   ```powershell
   setx SCHWAB_APP_KEY "your app key"
   setx SCHWAB_APP_SECRET "your app secret"
   setx SCHWAB_CALLBACK_URL "https://127.0.0.1:8182"
   ```

   Open a new terminal afterwards. Install with `pip install -e ".[live]"` (adds `tzdata`, which
   Windows needs for US Eastern time).
3. `python -m quantdb live login`: open the printed link, sign in, approve, and paste back the
   address the browser lands on (an error page at 127.0.0.1 is expected). Tokens are saved in
   `~/.quantdb/schwab_token.json`. **Schwab makes you repeat this every 7 days.**
4. `python -m quantdb live status` and `python -m quantdb live positions` to check.

## Commands

| Command | What it does |
| --- | --- |
| `live buy SYMBOL QTY PRICE` | buy to open at a limit, e.g. `live buy SPY270115C00500000 1 1.25` |
| `live sell SYMBOL QTY PRICE` | sell to close at a limit |
| `live close SYMBOL [PRICE]` | close the whole position (at the bid if no price given) |
| `live positions` / `live orders` | option positions with P&L / working orders |
| `live autoclose` | close anything inside the expiry window now |
| `live watch --take-profit 0.5 --stop-loss 0.5` | loop every 30 s: auto-close before expiry, exits, daily loss kill |
| `live kill [--flatten]` / `live unkill` | engage the kill switch, cancel working orders, optionally close all |
| `live fees` | broker round-trip fee comparison |

In live mode, `buy`, `sell` and `close` ask you to type YES before sending (`--yes` skips it).

From Python, multi-leg orders reuse the backtester's builders:

```python
from quantdb.live import LiveTrader, from_strategy
t = LiveTrader()
order = from_strategy(OptionStrategies.bull_call_spread(chain, expiry, 500, 505), quantity=1, limit_price=2.05)
t.place(order)          # vertical, NET_DEBIT 2.05
```

## Safety layer

Every limit lives in `RiskLimits` (`quantdb/live/config.py`); override any of them with a JSON
file named by `QUANTDB_LIVE_CONFIG`, e.g. `{"limits": {"daily_loss_limit": 300}}`. The file may
not contain secrets.

| Limit | Default (GUESS, size to your account) |
| --- | --- |
| max contracts per order / per underlying | 5 / 10 |
| max open positions | 10 |
| max cost of one order (debit x 100 + fees) | $750 |
| max total premium at risk in open longs | $2,500 (half of a $5K account) |
| daily loss limit (blocks new opening orders; `watch` also trips the kill switch) | $250 (5% of $5K) |
| orders per minute | 30 |
| market orders | off: limit orders only |
| selling to open uncovered options | off |
| widest bid/ask allowed on open | 25% of mid |
| auto-close | from 15:30 ET the day before expiry |

Closing orders can never be larger than the position (no accidental flips). The kill switch is
the file `~/.quantdb/KILL`: while it exists only flatten/auto-close orders go out.

## Never exercised

Every option is closed before expiry: from `auto_close_after_time` (15:30 ET) on the day that is
`auto_close_days_before_expiry` (1) days before expiry, and immediately if one is found on expiry
day. Closes use marketable limit orders (sell at the bid). Run `live watch` during market hours,
or `live autoclose` from Task Scheduler at 15:35 ET, for this to happen.

## Caveats (marked GUESS in the code)

* Endpoints and order JSON follow schwab-py, which tracks Schwab's spec; Schwab's portal needs a
  login, so they were not checked against it directly. Test with dry-run, then one 1-lot live order.
* Daily P&L in live mode = current minus start-of-day liquidation value; deposits distort it.
* Schwab's regulatory "Industry Fee" is estimated at about $0.03/contract.
* No price-tick rounding: penny-pilot vs nickel increments are left to you; Schwab rejects bad ticks.
* Only options legs are supported (no stock legs, no conditional/OCO orders yet).
