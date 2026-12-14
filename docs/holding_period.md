# Holding-period study: expected value of long options

`quantdb/research/` answers: if you only buy options on SPY or QQQ and always sell to close,
what is the expected return per trade intraday, over a few days, a few weeks and a month, net of
Schwab fees and the bid/ask spread, and how should a $5K account size those trades?

## Run it

```bash
python -m quantdb.research.fetch_data --out data          # needs a network that reaches Yahoo
# plus QQQ.csv and VXN.csv in the same folder for QQQ (same date,open,high,low,close format)
python -m quantdb.research.holding_period --data data --symbol SPY --out res_SPY_A.json
python -m quantdb.research.holding_period --data data --symbol SPY --swap --out res_SPY_B.json
python -m quantdb.research.report --results . --out report.html
python -m quantdb.research.calibrate --data data          # check model prices against DoltHub quotes
```

Fold A chooses each horizon's rule on 2017-03..2021 and tests it on 2022..2026; `--swap` (fold B)
does the reverse. Results from the December 2026 run are in `research/holding_period/`.

## What is real and what is modeled

* Real: SPY/QQQ daily OHLC (unadjusted), VIX, VXN, VIX9D, 13-week T-bill.
* Modeled: option prices (Black-Scholes from the day's vol index, ATM = 0.85 x VIX, skew 1.4,
  VIX9D term structure, 0DTE IV = 0.65 x VIX9D from VIX1D). Checked against 479 real SPY quotes
  from DoltHub (2019-2026, 11-100 DTE). QQQ has no free quote history; its ratios are set to give
  the same implied-over-realized premium as SPY and are less certain.
* Fills: buy at ask, sell at bid (spread model matches DoltHub's median SPY spread), Schwab $0.65
  per contract each way plus ORF, FINRA TAF and SEC fees. Never exercises.

## Sizing

`sizing()` computes the Kelly fraction (argmax E[ln(1+f r)]), its bootstrap spread, half-Kelly, and a
recommended fraction = min(half-Kelly, 25th percentile of bootstrap Kelly), zero when the 95%
interval of the mean includes zero. `account_sim()` runs a one-year Monte Carlo from $5K, with an
option to buy at least one contract while it costs at most 15% of equity.
