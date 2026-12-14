# News, events and regime signals

`quantdb.signals` brings "what is going on in the world" into backtests and live decisions without
leaking the future. Install with `pip install -e .[signals]` (add `.[nlp]` for FinBERT).

## Scope: SPY and QQQ

The default universe is SPY and QQQ, to keep the database small and fast. For index ETFs the signals
that matter are macro events (FOMC, CPI, jobs, OPEX), the volatility regime, and market and global
news. Per-company SEC filings and earnings are off by default (`--filings` turns them on for single
stocks). The store has about 700 calendar rows plus about 4 rows per day per series, so years of
history stay at a few MB.

## The one rule: point-in-time

Every row in the signal store has an `event_time` (when it happened or is scheduled) and an
`available_at` (when you could first have known it). Strategies, features and tests only ever see
rows with `available_at <=` the decision time (16:00 ET, the engine's bar time). Examples:

| Signal | event_time | available_at |
|---|---|---|
| FOMC statement | 14:00 on decision day | ~a year earlier (schedule published) |
| Unscheduled cut (Mar 2020) | announcement | the same moment |
| VIX close | 16:00 | 16:15, so first usable at the next day's decision |
| HY credit spread (FRED) | the day | 09:00 next day |
| Headline | publish time | publish time + 5 min (fetch and score) |
| GDELT daily global tone | the day | 23:59 ET, usable next day |
| 8-K filing | EDGAR acceptance time | the same moment |
| Earnings date | the report | 14 days earlier (GUESS) |

Revisions are new rows with a later `available_at`, never overwrites. A test checks that adding
data dated after day *d* never changes any feature on day *d*.

## What is in it

| Module | Contents |
|---|---|
| `store` | `Signal`, in-memory `SignalStore`, persistent `SQLiteSignalStore` (`~/.quantdb/signals.db`) |
| `calendar` | NYSE holidays; FOMC 2019-2027 (SEP flag, unscheduled 2020 cuts); monthly OPEX, quad witching, VIX expiry; CPI and jobs report by rule (approximate) or exact from FRED; earnings from CSV or SEC 8-K Item 2.02 |
| `regime` | VIX, VIX3M, VIX9D, VVIX; term-structure ratio and backwardation flag; VIX z-score, percentile, regime bucket; HY OAS, 10y-2y curve; policy uncertainty (EPU) and geopolitical risk (GPR) z-scores |
| `news` | `NewsItem`; `LexiconScorer` (default, offline) or `FinBertScorer`; global-event topic tags (geopolitics, trade, central bank, inflation, labor, energy, credit, politics, health, disaster) |
| `sources` | CBOE, FRED, GPR, GDELT (daily files, BigQuery SQL, DOC API), SEC EDGAR, RSS feeds |
| `features` | `FeatureBuilder` (dated feature frame for the optimizer and RL), `SignalView` (what strategies see) |
| `evaluate` | `event_study`, `incremental_value` (walk-forward + Diebold-Mariano + placebo), `gate_test` |
| `synthetic` | a world with planted event/news effects and a placebo stream, for tests and demos |

## Building the history (on your PC)

The cloud sandbox can't reach CBOE, FRED, SEC, GDELT or Yahoo, so the fetchers were tested
against saved file formats only. On your machine:

```
set SEC_USER_AGENT=Your Name your-email          (only with --filings; SEC requires contact info)
set FRED_API_KEY=...                              (free; gives exact CPI/jobs dates)
python -m quantdb.signals backfill --start 2015-01-01        (SPY and QQQ by default)
python -m quantdb.signals collect                           (daily, after the close)
python -m quantdb.signals show --ticker SPY
```

Schedule `collect` daily (Windows Task Scheduler, 17:00 ET). Headlines from RSS only cover the last
day or so, so per-ticker headline sentiment becomes backtestable only from the day you start
collecting.

## Using signals in a strategy

```python
class MyStrategy(Algorithm):
    def on_data(self, data):
        sig = self.signals                                  # point-in-time view at self.time
        if sig.event_before("event.fomc", expiry): return   # FOMC inside the trade's life
        if sig.feature("vix_term_ratio", 0.9) > 1: ...      # curve in backwardation
        for h in sig.news(hours=24, entity="SPY"): h.value, h.payload["headline"]

run_backtest(MyStrategy, signals=store, signal_features=FeatureBuilder(store).build(dates, entity="SPY"))
```

See `examples/signals/event_aware_condor.py`.

## Feeding the optimizer and the RL allocator

```python
feats = pd.concat([make_features(mkt), FeatureBuilder(store).build(mkt.index, entity="SPY")], axis=1)
env = StrategyAllocationEnv(sleeves, feats, ...)
```

The env's scaler is fitted on the training window only, so this adds no leakage.

## Does it add value? Test, don't assume

`examples/signals/signal_value_report.py` runs three tests per feature group (calendar, regime,
global events, market news):

1. **Event study**: are moves bigger on event days? This tells you whether an event matters for option
   prices; whether it is *already priced in* implied vol is a separate question.
2. **Incremental value**: walk-forward ridge forecasts of next-5-day realized vol (what drives option
   P&L) and of next-5-day return, with price-only features vs price + the group. The report shows
   out-of-sample R², a Diebold-Mariano test, and a placebo p-value from refitting with the group's
   features block-shuffled in time. "adds value" needs DM p < 0.05 **and** placebo p < 0.05.
3. **Gate test**: a rule built from the signal (for example "no new short premium with FOMC in the
   window") applied to a strategy's out-of-sample returns, with a bootstrap CI on the Sharpe change.

On the synthetic world (planted effects) the report finds the planted news and event-vol effects,
gives the placebo news stream no value, and finds no value for predicting *direction*, which is the
realistic expectation for public news at daily frequency too.

## What to expect on real data (honest priors)

- Scheduled macro events reliably raise *realized* volatility on the day; options markets know this
  and price it in (VIX9D/VIX rises into events). The edge is in sizing and timing (do not hold short
  gamma through CPI at 3 DTE; buy options before an event only when implied is cheap against the
  typical event move), not in knowing that the event exists.
- VIX level and term structure forecast near-term realized vol well; that is the most robust
  family here.
- Public headline sentiment has weak, short-lived directional value at a daily horizon in the
  literature, mostly gone within a day for large caps. News *volume/attention* is more useful for
  volatility than sentiment is for direction.
- There is no free, long, point-in-time headline archive. For history, use EPU, GPR and GDELT
  aggregates; for per-ticker news, collect going forward. Paid archives (RavenPack, Bloomberg,
  Dow Jones) are what funds use.

## Guesses to revisit

- Availability lags in `regime.DEFAULT_AVAILABILITY` and the 5-minute news delay.
- Earnings dates known 14 days ahead; EDGAR `acceptanceDateTime` treated as Eastern time.
- CPI/jobs dates by rule unless you load exact FRED dates (rule spot-checks: jobs 100% Jul-Dec 2023
  and the holiday cases; CPI 4 of 6 in H1 2024, off by one day otherwise).
- FOMC 2019-2020 dates from memory; 2021-2027 checked against the Fed's calendar on 2026-12-14
  (2027 is tentative).
- VIX regime cutoffs 15 / 20 / 30, the lexicon word lists, the 8-K item tone weights and RSS URLs.
