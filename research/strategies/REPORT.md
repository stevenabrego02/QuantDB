# New strategy backtests (SPY and QQQ)

In-sample 2018-2022 (variant chosen here), out-of-sample 2023-01-01 to 2026-12-11. Schwab fees, buy at ask / sell at bid, always sold before expiry. Option prices are modelled from real VIX/VIX9D/VXN (see quantdb/data/vix_chain.py); QQQ is less certain than SPY.

EV and max loss are per trade as a share of the premium paid; $ figures are per one unit (one contract, or one spread / calendar / pair) at the prices when traded.

| Strategy | Sym | Chosen variant | IS trades | IS EV | OOS trades | OOS EV (95% CI) | OOS win | OOS max loss | OOS EV $/unit | DSR (IS) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calendar_spread | QQQ | structure=diagonal | 275 | -0.2% | 185 | -1.0% (-5.6% to +3.4%) | +64.9% | -91.7% | $-41 | 0.11 | no edge |
| calendar_spread | SPY | structure=diagonal | 268 | +2.3% | 184 | +0.6% (-3.5% to +4.7%) | +66.8% | -81.6% | $-2 | 0.34 | positive both periods, not proven |
| dealer_gamma | QQQ | max_dte=2 | 559 | +28.6% | 415 | +0.4% (-16.3% to +18.2%) | +28.7% | -100.3% | $2 | 0.99 | positive both periods, not proven |
| dealer_gamma | SPY | max_dte=2 | 513 | +18.7% | 339 | -8.1% (-25.6% to +10.9%) | +28.0% | -100.4% | $-9 | 0.82 | no edge |
| mean_reversion | QQQ | direction=both | 56 | +5.9% | 53 | -1.1% (-13.9% to +11.6%) | +62.3% | -100.2% | $-3 | 0.17 | no edge |
| mean_reversion | SPY | direction=both | 62 | +4.3% | 55 | +3.6% (-8.1% to +15.0%) | +65.5% | -89.1% | $21 | 0.42 | positive both periods, not proven |
| momentum | QQQ | direction=long, lookback=63, skip=0 | 58 | +16.6% | 49 | +27.3% (+6.8% to +49.6%) | +53.1% | -64.4% | $396 | 0.83 | edge held OOS (check vs benchmark) |
| momentum | SPY | direction=long, lookback=63, skip=0 | 52 | +15.3% | 40 | +14.2% (-4.8% to +33.5%) | +45.0% | -61.7% | $246 | 0.87 | positive both periods, not proven |
| overnight_drift | QQQ | long_delta=0.85 | 795 | +0.6% | 555 | +0.5% (-1.0% to +1.9%) | +51.5% | -68.4% | $7 | 0.00 | positive both periods, not proven |
| overnight_drift | SPY | long_delta=0.85 | 804 | +0.9% | 570 | +0.1% (-1.3% to +1.3%) | +53.2% | -66.2% | $4 | 0.27 | positive both periods, not proven |
| seasonality | QQQ | windows=pre_fomc | 47 | +9.2% | 32 | +5.2% (-0.3% to +11.4%) | +62.5% | -42.8% | $59 | 0.95 | positive both periods, not proven |
| seasonality | SPY | windows=pre_fomc | 47 | +4.4% | 32 | +2.0% (-2.3% to +7.3%) | +56.2% | -25.6% | $18 | 0.69 | positive both periods, not proven |
| spy_qqq_stat_arb | PAIR | entry_z=1.5 | 66 | +6.5% | 39 | -4.1% (-15.5% to +8.3%) | +48.7% | -60.8% | $-156 | 0.84 | no edge |
| tail_hedge | QQQ | put_delta=0.05 | 22 | +42.6% | 17 | +4.9% (-57.7% to +77.3%) | +29.4% | -99.8% | $12 | 0.58 | positive both periods, not proven |
| tail_hedge | SPY | put_delta=0.05 | 25 | +181.2% | 19 | +138.0% (+1.1% to +317.3%) | +42.1% | -100.2% | $148 | 0.99 | positive both periods, not proven |
| vix_regime | QQQ | contango_max=0.85 | 142 | +8.3% | 96 | +6.1% (-6.2% to +19.3%) | +42.7% | -76.5% | $21 | 0.77 | positive both periods, not proven |
| vix_regime | SPY | defaults | 115 | +14.8% | 87 | +4.3% (-7.1% to +15.4%) | +40.2% | -67.1% | $46 | 0.98 | positive both periods, not proven |

## Sizing for a $5,000 account

Half-Kelly is from OOS trade returns. Recommended real-money size is 0 unless the OOS 95% interval of EV is above zero (then the smaller of half-Kelly and the 25th-percentile bootstrap Kelly).

| Strategy | Sym | One unit today | % of $5K | Kelly | Half-Kelly $ at risk | Contracts at half-Kelly | Recommended |
| --- | --- | --- | --- | --- | --- | --- | --- |
| calendar_spread | QQQ | $2,270 | 45% | 0.00 | $0 | 0 | paper trade |
| calendar_spread | SPY | $1,842 | 37% | 0.07 | $188 | 0 | paper trade |
| dealer_gamma | QQQ | $207 | 4% | 0.00 | $0 | 0 | paper trade |
| dealer_gamma | SPY | $157 | 3% | 0.00 | $0 | 0 | paper trade |
| mean_reversion | QQQ | $528 | 11% | 0.00 | $0 | 0 | paper trade |
| mean_reversion | SPY | $508 | 10% | 0.17 | $425 | 0 | paper trade |
| momentum | QQQ | $3,062 | 61% | 0.56 | $1,400 | 0 | edge held, but 1 unit is above the $1,400 size: paper trade or a cheaper variant |
| momentum | SPY | $2,496 | 50% | 0.41 | $1,013 | 0 | paper trade |
| overnight_drift | QQQ | $2,329 | 47% | 0.17 | $425 | 0 | paper trade |
| overnight_drift | SPY | $1,651 | 33% | 0.03 | $62 | 0 | paper trade |
| seasonality | QQQ | $1,466 | 29% | 1.00 | $2,500 | 1 | paper trade |
| seasonality | SPY | $1,061 | 21% | 1.00 | $2,500 | 2 | paper trade |
| spy_qqq_stat_arb | PAIR | $3,665 | 73% | 0.00 | $0 | 0 | paper trade |
| tail_hedge | QQQ | $191 | 4% | 0.03 | $62 | 0 | paper trade |
| tail_hedge | SPY | $138 | 3% | 0.31 | $775 | 5 | paper trade |
| vix_regime | QQQ | $2,175 | 43% | 0.15 | $388 | 0 | paper trade |
| vix_regime | SPY | $1,734 | 35% | 0.17 | $412 | 0 | paper trade |

## Best variant a $5K account can afford (one unit at most 35% of equity)

Chosen on in-sample growth among variants whose recent unit cost fits; out-of-sample shown.

| Strategy | Sym | Variant | One unit today | OOS trades | OOS EV (95% CI) | OOS win | OOS max loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| calendar_spread | QQQ | min_term_ratio=0.8 | $1,308 | 126 | -6.0% (-11.3% to -0.7%) | +50.8% | -94.6% |
| calendar_spread | SPY | min_term_ratio=0.8 | $1,003 | 124 | -2.7% (-7.9% to +2.1%) | +53.2% | -87.6% |
| dealer_gamma | QQQ | max_dte=2 | $207 | 415 | +0.4% (-16.3% to +18.2%) | +28.7% | -100.3% |
| dealer_gamma | SPY | max_dte=2 | $157 | 339 | -8.1% (-25.6% to +10.9%) | +28.0% | -100.4% |
| mean_reversion | QQQ | direction=both | $528 | 53 | -1.1% (-13.9% to +11.6%) | +62.3% | -100.2% |
| mean_reversion | SPY | direction=both | $508 | 55 | +3.6% (-8.1% to +15.0%) | +65.5% | -89.1% |
| momentum | QQQ | direction=long, structure=debit_spread | $1,633 | 38 | +3.4% (-13.4% to +19.5%) | +60.5% | -78.2% |
| momentum | SPY | direction=long, structure=debit_spread | $1,527 | 37 | +10.9% (-5.8% to +27.6%) | +56.8% | -65.0% |
| overnight_drift | QQQ | trend_ma=0 | $999 | 771 | +1.2% (-1.1% to +3.4%) | +49.5% | -97.1% |
| overnight_drift | SPY | long_delta=0.85 | $1,651 | 570 | +0.1% (-1.3% to +1.3%) | +53.2% | -66.2% |
| seasonality | QQQ | windows=pre_fomc | $1,466 | 32 | +5.2% (-0.3% to +11.4%) | +62.5% | -42.8% |
| seasonality | SPY | windows=pre_fomc | $1,061 | 32 | +2.0% (-2.3% to +7.3%) | +56.2% | -25.6% |
| spy_qqq_stat_arb | PAIR | structure=debit_spread | $1,701 | 26 | -2.0% (-9.2% to +4.5%) | +61.5% | -45.4% |
| tail_hedge | QQQ | put_delta=0.05 | $191 | 17 | +4.9% (-57.7% to +77.3%) | +29.4% | -99.8% |
| tail_hedge | SPY | put_delta=0.05 | $138 | 19 | +138.0% (+1.1% to +317.3%) | +42.1% | -100.2% |
| vix_regime | QQQ | structure=debit_spread | $1,417 | 80 | +0.4% (-9.5% to +10.7%) | +47.5% | -71.3% |
| vix_regime | SPY | defaults | $1,734 | 87 | +4.3% (-7.1% to +15.4%) | +40.2% | -67.1% |

## Benchmark: always hold a call (no signal)

The momentum strategy with the signal switched off (60-day, 0.60-delta call, rolled monthly). A signal only adds value if it beats this; 2023-2026 was a strong bull market.

| Sym | IS trades | IS EV | OOS trades | OOS EV (95% CI) | OOS win |
| --- | --- | --- | --- | --- | --- |
| QQQ | 74 | +18.2% | 53 | +21.0% (-0.5% to +42.0%) | +50.9% |
| SPY | 72 | +16.4% | 46 | +11.8% (-7.8% to +31.0%) | +50.0% |

## Reliability notes

* **tail_hedge**: far out-of-the-money puts (5-10 delta) are outside the model's calibration (25-50 delta), and the model scales put IV with VIX one-for-one, so it likely underprices these puts when bought and overstates their crash-day gains. Treat its returns as an upper bound until checked on real quotes.
* **dealer_gamma**: uses a moving-average/IV proxy for dealer gamma (no historical open interest) and only the open and close of each day (no intraday path, stops not modelled).
* **calendar_spread**: the model's vol curve is flat beyond 30 days, so back-month IV moves are understated.
* **QQQ**: all QQQ option prices come from VXN with SPY's calibration; no real QQQ quotes were available to check.
* **momentum, vix_regime, seasonality, overnight_drift**: all buy calls, so 2023-2026 bull-market drift helps them; compare with the always-hold-a-call benchmark.

## Every variant

| Strategy | Sym | Variant | IS n | IS EV | IS growth/yr (half-Kelly) | OOS n | OOS EV | OOS win |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calendar_spread | QQQ | defaults | 131 | -4.9% | +0.0% | 97 | -3.3% | +54.6% |
| calendar_spread | QQQ | min_term_ratio=0.8 | 193 | -2.4% | +0.0% | 126 | -6.0% | +50.8% |
| calendar_spread | QQQ | structure=diagonal (chosen) | 275 | -0.2% | +0.0% | 185 | -1.0% | +64.9% |
| calendar_spread | QQQ | option_type=put | 131 | -4.7% | +0.0% | 97 | -1.2% | +57.7% |
| calendar_spread | QQQ | min_term_ratio=1.0 | 55 | -4.0% | +0.0% | 35 | -4.5% | +48.6% |
| calendar_spread | SPY | defaults | 138 | -3.0% | +0.0% | 100 | -3.3% | +50.0% |
| calendar_spread | SPY | min_term_ratio=0.8 | 176 | -1.4% | +0.0% | 124 | -2.7% | +53.2% |
| calendar_spread | SPY | structure=diagonal (chosen) | 268 | +2.3% | +12.8% | 184 | +0.6% | +66.8% |
| calendar_spread | SPY | option_type=put | 138 | -3.0% | +0.0% | 100 | +0.9% | +57.0% |
| calendar_spread | SPY | min_term_ratio=1.0 | 52 | -5.9% | +0.0% | 28 | -6.2% | +50.0% |
| dealer_gamma | QQQ | defaults | 347 | +20.4% | +33.0% | 415 | +0.4% | +28.7% |
| dealer_gamma | QQQ | mode=follow | 552 | +12.7% | +20.4% | 605 | +6.6% | +30.9% |
| dealer_gamma | QQQ | mode=fade | 552 | +2.5% | +0.9% | 605 | +2.9% | +28.4% |
| dealer_gamma | QQQ | min_gap=0.006 | 199 | +35.6% | +55.0% | 243 | +13.3% | +31.3% |
| dealer_gamma | QQQ | max_dte=2 (chosen) | 559 | +28.6% | +137.7% | 415 | +0.4% | +28.7% |
| dealer_gamma | SPY | defaults | 312 | +9.5% | +6.7% | 339 | -8.1% | +28.0% |
| dealer_gamma | SPY | mode=follow | 465 | +0.3% | +0.0% | 481 | -8.6% | +29.5% |
| dealer_gamma | SPY | mode=fade | 465 | -8.7% | +0.0% | 481 | +7.1% | +28.1% |
| dealer_gamma | SPY | min_gap=0.006 | 152 | +16.6% | +9.0% | 153 | -5.9% | +26.8% |
| dealer_gamma | SPY | max_dte=2 (chosen) | 513 | +18.7% | +61.1% | 339 | -8.1% | +28.0% |
| mean_reversion | QQQ | defaults | 39 | -10.3% | +0.0% | 47 | -0.5% | +66.0% |
| mean_reversion | QQQ | structure=long_option | 49 | +3.7% | +1.0% | 52 | +9.5% | +55.8% |
| mean_reversion | QQQ | entry_low=5.0 | 23 | -15.8% | +0.0% | 23 | -5.0% | +65.2% |
| mean_reversion | QQQ | signal=zscore | 23 | -14.6% | +0.0% | 21 | -4.3% | +52.4% |
| mean_reversion | QQQ | direction=both (chosen) | 56 | +5.9% | +3.5% | 53 | -1.1% | +62.3% |
| mean_reversion | SPY | defaults | 43 | -5.7% | +0.0% | 50 | +7.2% | +70.0% |
| mean_reversion | SPY | structure=long_option | 45 | -4.0% | +0.0% | 51 | +10.7% | +62.7% |
| mean_reversion | SPY | entry_low=5.0 | 27 | -5.8% | +0.0% | 21 | +11.6% | +76.2% |
| mean_reversion | SPY | signal=zscore | 24 | -0.9% | +0.0% | 18 | +12.3% | +66.7% |
| mean_reversion | SPY | direction=both (chosen) | 62 | +4.3% | +2.4% | 55 | +3.6% | +65.5% |
| momentum | QQQ | defaults | 69 | +11.3% | +14.7% | 55 | +15.4% | +47.3% |
| momentum | QQQ | direction=long | 58 | +11.6% | +12.4% | 49 | +16.2% | +49.0% |
| momentum | QQQ | direction=long, lookback=126 | 55 | +16.0% | +24.1% | 49 | +6.1% | +46.9% |
| momentum | QQQ | direction=long, structure=debit_spread | 50 | -0.4% | +0.0% | 38 | +3.4% | +60.5% |
| momentum | QQQ | direction=long, lookback=63, skip=0 (chosen) | 58 | +16.6% | +27.8% | 49 | +27.3% | +53.1% |
| momentum | QQQ | direction=always_long, _baseline=True | 74 | +18.2% | +34.0% | 53 | +21.0% | +50.9% |
| momentum | SPY | defaults | 66 | -0.7% | +0.0% | 51 | +10.9% | +47.1% |
| momentum | SPY | direction=long | 56 | +10.8% | +12.4% | 46 | +14.2% | +52.2% |
| momentum | SPY | direction=long, lookback=126 | 54 | +8.5% | +8.2% | 45 | +5.7% | +44.4% |
| momentum | SPY | direction=long, structure=debit_spread | 50 | +6.6% | +6.6% | 37 | +10.9% | +56.8% |
| momentum | SPY | direction=long, lookback=63, skip=0 (chosen) | 52 | +15.3% | +31.4% | 40 | +14.2% | +45.0% |
| momentum | SPY | direction=always_long, _baseline=True | 72 | +16.4% | +31.6% | 46 | +11.8% | +50.0% |
| overnight_drift | QQQ | defaults | 795 | +0.7% | +3.9% | 555 | +1.1% | +49.9% |
| overnight_drift | QQQ | long_delta=0.85 (chosen) | 795 | +0.6% | +12.0% | 555 | +0.5% | +51.5% |
| overnight_drift | QQQ | structure=debit_spread | 795 | -3.9% | +0.0% | 555 | -2.4% | +47.9% |
| overnight_drift | QQQ | trend_ma=0 | 1183 | +0.6% | +3.9% | 771 | +1.2% | +49.5% |
| overnight_drift | QQQ | max_iv_pct=0.5 | 395 | +0.5% | +1.3% | 383 | +0.9% | +48.8% |
| overnight_drift | SPY | defaults | 804 | +0.9% | +8.4% | 570 | -0.1% | +50.0% |
| overnight_drift | SPY | long_delta=0.85 (chosen) | 804 | +0.9% | +23.2% | 570 | +0.1% | +53.2% |
| overnight_drift | SPY | structure=debit_spread | 804 | -1.9% | +0.0% | 570 | -1.9% | +50.2% |
| overnight_drift | SPY | trend_ma=0 | 1183 | +0.3% | +1.3% | 771 | +0.1% | +48.9% |
| overnight_drift | SPY | max_iv_pct=0.5 | 482 | +0.8% | +3.4% | 396 | -0.3% | +50.3% |
| seasonality | QQQ | defaults | 187 | +2.6% | +2.0% | 123 | +9.0% | +52.0% |
| seasonality | QQQ | windows=month_end | 72 | +6.7% | +5.2% | 47 | +13.5% | +57.4% |
| seasonality | QQQ | windows=opex | 72 | -6.0% | +0.0% | 47 | +6.6% | +38.3% |
| seasonality | QQQ | windows=pre_fomc (chosen) | 47 | +9.2% | +39.1% | 32 | +5.2% | +62.5% |
| seasonality | QQQ | structure=debit_spread | 170 | -6.5% | +0.0% | 123 | -5.3% | +53.7% |
| seasonality | SPY | defaults | 187 | -1.5% | +0.0% | 123 | +1.3% | +49.6% |
| seasonality | SPY | windows=month_end | 72 | +8.7% | +11.6% | 47 | +5.4% | +53.2% |
| seasonality | SPY | windows=opex | 72 | -15.6% | +0.0% | 47 | -3.3% | +40.4% |
| seasonality | SPY | windows=pre_fomc (chosen) | 47 | +4.4% | +18.5% | 32 | +2.0% | +56.2% |
| seasonality | SPY | structure=debit_spread | 187 | -4.7% | +0.0% | 123 | -4.2% | +51.2% |
| spy_qqq_stat_arb | PAIR | defaults | 44 | +6.7% | +9.1% | 27 | +4.2% | +63.0% |
| spy_qqq_stat_arb | PAIR | entry_z=1.5 (chosen) | 66 | +6.5% | +13.2% | 39 | -4.1% | +48.7% |
| spy_qqq_stat_arb | PAIR | lookback=120 | 33 | +5.4% | +3.0% | 15 | +0.7% | +46.7% |
| spy_qqq_stat_arb | PAIR | structure=debit_spread | 39 | +1.9% | +2.5% | 26 | -2.0% | +61.5% |
| tail_hedge | QQQ | defaults | 22 | +38.5% | +11.8% | 17 | -14.8% | +29.4% |
| tail_hedge | QQQ | put_delta=0.05 (chosen) | 22 | +42.6% | +12.7% | 17 | +4.9% | +29.4% |
| tail_hedge | QQQ | target_dte=60, max_iv_pct=0.5 | 45 | -18.5% | +0.0% | 36 | -10.0% | +22.2% |
| tail_hedge | QQQ | profit_take=6.0 | 22 | +3.9% | +0.2% | 17 | -14.8% | +29.4% |
| tail_hedge | SPY | defaults | 24 | +92.4% | +46.7% | 18 | +72.9% | +38.9% |
| tail_hedge | SPY | put_delta=0.05 (chosen) | 25 | +181.2% | +112.1% | 19 | +138.0% | +42.1% |
| tail_hedge | SPY | target_dte=60, max_iv_pct=0.5 | 49 | +21.7% | +6.4% | 40 | +13.5% | +22.5% |
| tail_hedge | SPY | profit_take=6.0 | 24 | +66.4% | +20.1% | 18 | +63.8% | +33.3% |
| vix_regime | QQQ | defaults | 142 | +8.3% | +21.3% | 96 | +6.1% | +42.7% |
| vix_regime | QQQ | risk_off=put | 205 | -0.5% | +0.0% | 138 | -0.7% | +35.5% |
| vix_regime | QQQ | structure=debit_spread | 119 | +1.7% | +1.4% | 80 | +0.4% | +47.5% |
| vix_regime | QQQ | contango_max=0.85 (chosen) | 142 | +8.3% | +21.3% | 96 | +6.1% | +42.7% |
| vix_regime | SPY | defaults (chosen) | 115 | +14.8% | +64.6% | 87 | +4.3% | +40.2% |
| vix_regime | SPY | risk_off=put | 183 | +7.0% | +19.1% | 130 | -1.6% | +31.5% |
| vix_regime | SPY | structure=debit_spread | 109 | +10.9% | +51.7% | 81 | +3.4% | +40.7% |
| vix_regime | SPY | contango_max=0.85 | 115 | +14.8% | +64.6% | 87 | +4.3% | +40.2% |
