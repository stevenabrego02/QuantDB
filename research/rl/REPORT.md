# Can an RL agent that switches strategies beat holding a call? (SPY/QQQ, $5K account)

**Short answer: no.** Out of sample (2021-01-04 to 2026-12-11), the RL agent turned $5,000 into
$5,276. Always holding a SPY call made $8,304, and SPY shares made $9,562.
Every overfitting check flags it: in-sample growth of +77%/yr collapsed to +1%/yr out of sample, the deflated
Sharpe is 0.48, PBO is 0.40, and a placebo agent trained on shuffled features did better.
The agent learned the training years, not a repeatable rule.

## Setup

- **Strategies (sleeves):** all 82 variants of the 9 systematic strategies (PR 12) on SPY and QQQ, plus
  always-hold-a-call and T-bill cash. Each one is a full engine backtest on real SPY/QQQ bars from 2017 to 2026, with
  option prices rebuilt from real VIX/VIX9D/VXN, Schwab fees, buying at the ask and selling at the bid, and `small_account`
  sizing from a $5,000 start: debit only, at most 10% at risk, or one contract if it costs at most 35% of equity.
- **Agent:** at each decision it puts the whole account into one sleeve, because a $5K account can't split a contract.
  The policy is linear in 5 market features: 3-month SPY return, the 50/200-day trend, VIX rank, VIX9D/VIX term
  structure and QQQ-vs-SPY momentum, plus what it currently holds. The reward is log growth (Kelly), and a switch costs
  1.5% of equity.
- **Training:** cross-entropy method, with 3 seeds averaged and L2 regularization.
- **Purged anchored walk-forward:** each fold trains from 2018 up to 21 business days before the test window, then tests on the next 6 months,
  12 folds in total. Within each training window, the last 20% is only used for early stopping. The 6 strategies the agent may use
  (best variant per strategy and symbol, ranked by training log growth) are chosen on the rest. Test data is never used for any choice.
- **Primary config:** declared before any result was seen: monthly decisions, strong L2, 5 features. Seven other configs
  (weekly decisions, weaker L2, 10 features) were run for the deflated-Sharpe and PBO counts.

## Out-of-sample results, $5,000 start

| Policy | $5K becomes | CAGR | Max drawdown | Sharpe | Log growth/yr |
|---|---|---|---|---|---|
| RL agent (primary, declared in advance) | $5,276 | +0.9% | -51% | 0.16 | +0.9% |
| Always hold a SPY call | $8,304 | +8.9% | -35% | 0.51 | +8.6% |
| Always hold a QQQ call | $7,359 | +6.7% | -47% | 0.37 | +6.5% |
| SPY shares, buy and hold | $9,562 | +11.6% | -25% | 0.73 | +11.0% |
| Best single strategy on training data | $11,473 | +15.1% | -43% | 0.61 | +14.0% |
| RL placebo (features shuffled) | $12,795 | +17.2% | -53% | 0.59 | +15.9% |
| T-bills | $6,096 | +3.4% | 0% | n/a | +3.3% |

| RL primary minus | Difference per year | 95% CI | P(RL better) |
|---|---|---|---|
| Always hold a SPY call | -7.7% | -31% to +16% | 24% |
| Always hold a QQQ call | -5.6% | -32% to +21% | 32% |
| SPY shares, buy and hold | -10.0% | -30% to +12% | 17% |
| Best single strategy on training data | -13.1% | -34% to +6% | 9% |
| RL placebo (features shuffled) | -15.0% | -40% to +11% | 13% |

## Overfitting checks

- **Walk-forward efficiency** (out-of-sample / in-sample growth): 1% for the primary, at most 13% for any config.
  Anything under about 50% means the in-sample result did not carry over.

| Config | In-sample log growth/yr | Out-of-sample log growth/yr | Kept |
|---|---|---|---|
| rl_primary | +77% | +0.7% | 1% |
| rl_monthly_lowreg_small | +85% | +11.3% | 13% |
| rl_monthly_full | +87% | +9.3% | 11% |
| rl_monthly_lowreg_full | +92% | +10.2% | 11% |
| rl_weekly_small | +87% | +10.1% | 12% |
| rl_weekly_lowreg_small | +92% | +3.1% | 3% |
| rl_weekly_full | +87% | +3.9% | 5% |
| rl_weekly_lowreg_full | +93% | +7.5% | 8% |

- **Deflated Sharpe of the primary, given 8 configs tried:** 0.48. A score of 0.95 or more is needed to rule out luck.
- **Probability of backtest overfitting (CSCV across the 8 configs plus best-strategy):** 0.40. Choosing
  the best-looking config on one half of history picks a below-median config on the other half 40% of the time.
- **Out-of-sample Sharpe, 95% block-bootstrap interval:** 0.16 [-0.57, 0.86].
- **Placebo:** the same agent trained on block-shuffled features did better (+16%/yr). The features carried no
  usable timing signal.
- **What the agent held:** dealer_gamma_QQQ_v4 59%, hold_call_SPY 8%, vix_regime_SPY_v0 7%, vix_regime_SPY_v1 6%, dealer_gamma_SPY_v4 6%, momentum_SPY_v1 4%. The 0DTE dealer-gamma strategy grew at +129%/yr in 2018-2020 and won every
  training window. Out of sample it grew about 15%/yr with big swings: the agent's account was up 75% in the first half of 2022 and down 23% in the first half of 2026.

## What this means for a $5K account

- No strategy-switching rule found here beat simply holding a call or shares out of sample after costs. The positive
  results from the other configs fall inside the noise, and none of them would have been chosen in advance.
- Trading this agent with real money is not supported by these results. Under the project's rule, size is zero until the
  out-of-sample interval is above zero.
- The useful next tests are ones that need no new tuning:
  1. Paper-trade the few strategies that were positive in both periods (pre-FOMC calls, QQQ momentum).
  2. Re-run this study once real QQQ option history is available.
  3. Add strategies with a structural edge, such as selling premium, if margin allows. Selling premium is out of scope for a debit-only $5K account.

## Caveats

- Option prices are modelled from VIX indices, not real quotes, which matters most for QQQ and for 0DTE.
- Switching into a sleeve assumes you can enter its open position at the 1.5% cost.
- SPY shares returns are price only, without dividends (about 1.3%/yr more).
- Integer contracts at $5K make every sleeve lumpy, which is realistic for this account size.

Reproduce: `python -m quantdb.research.rl_sleeves --data data` (about 15 min on 4 cores), then
`python -m quantdb.research.rl_allocator --data data` (about 10 min). Raw numbers are in `results.json` and `oos_daily_returns.csv`.
