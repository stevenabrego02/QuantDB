"""Every trade comes with its math: EV, risk, and a Kelly-based size.

Each week, look at a ~20-delta bull put spread ~30 DTE. Before trading:
  1. price the spread at realistic fills (mid -/+ half the half-spread) with fees
  2. simulate where the stock could be at expiry using its own past 30-day moves,
     rescaled to recent realized vol (the "real-world" view), and separately the
     market-implied view (lognormal at the option's implied vol)
  3. EV = average P&L over those outcomes; skip unless EV > 0 per $ risked
  4. size = min(1/2 Kelly, 5% of equity) of max loss
The reasoning is written to the backtest log for each trade. At the end, the
closed trades are tested for a statistically positive expectancy.

python examples/optimize/ev_sized_put_spread.py
"""
import math

import numpy as np

from quantdb import Algorithm, OptionRight, OptionStrategies, run_backtest
from quantdb.optimize.sizing import (TradeSpec, TradeStats, empirical_terminal, ev_calibration, evaluate_trade,
                                     lognormal_terminal)


class EVSizedPutSpread(Algorithm):
    def initialize(self):
        self.set_start_date(2020, 1, 1)
        self.set_end_date(2023, 12, 31)
        self.set_cash(100_000)
        self.add_equity("SPY")
        self.symbol = self.add_option("SPY", lambda c: c.dte_between(20, 45).strikes_around(40))
        self.closes = []
        self.kelly_multiple = self.get_parameter("kelly_multiple", 0.5)
        self.max_risk_pct = self.get_parameter("max_risk_pct", 0.05)
        self.conservative_vol = self.get_parameter("conservative_vol", True)
        self.decisions = []
        type(self).last_decisions = self.decisions  # read after the run for calibration

    def on_data(self, data):
        bar = data.bars.get("SPY")
        if bar is not None:
            self.closes.append(bar.close)
        chain = data.chains.get(self.symbol)
        if chain is None or len(self.closes) < 150 or self.portfolio.invested or self.time.weekday() != 0:
            return
        expiry = chain.expiry_nearest_dte(30)
        short = chain.nearest_delta(-0.20, OptionRight.PUT, expiry)
        if short is None:
            return
        spread = OptionStrategies.bull_put_spread(chain, expiry, short.strike, short.strike - 10)
        spec = TradeSpec.from_strategy(spread, chain, side=+1, slippage=0.5)
        lr = np.diff(np.log(self.closes))
        rv_short = float(np.std(lr[-21:], ddof=1) * math.sqrt(252))
        rv_long = float(np.std(lr[-252:], ddof=1) * math.sqrt(252))
        # vol forecast: the higher of recent and 1y realized vol (GUESS: conservative;
        # recent vol alone is noisy and made calm stretches look like free money)
        rv = max(rv_short, rv_long) if self.conservative_vol else rv_short
        real = empirical_terminal(spec.underlying, spec.dte, self.closes, vol_scale=rv,
                                  drift=self.risk_free_rate, seed=len(self.closes))
        iv = short.iv or rv
        market = lognormal_terminal(spec.underlying, spec.dte, iv, drift=self.risk_free_rate, seed=1)
        d = evaluate_trade(spec, self.portfolio.total_value, real, market,
                           kelly_multiple=self.kelly_multiple, max_risk_pct=self.max_risk_pct)
        self.decisions.append(d.to_dict())
        self.log(d.explain())
        if d.take:
            self.buy(spread, d.contracts, tag="ev_sized")


def report(res):
    for entry in res.logs[:1]:
        print(entry.get("message", entry), "\n")
    print(f"evaluated {len(res.logs)} setups, traded {len(res.trades)}")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in res.stats.items()
           if k in ("total_return", "cagr", "sharpe", "max_drawdown", "trades", "win_rate", "fees")})
    ts = TradeStats.from_result(res)
    print(ts.explain())
    if len(res.trades) >= 2:
        print("next-100-trade Monte Carlo at current size:",
              {k: round(v, 3) for k, v in ts.monte_carlo(n_trades=100).items()})
    taken = [d["ev"] * d["contracts"] for d in EVSizedPutSpread.last_decisions if d["contracts"] > 0]
    cal = ev_calibration(taken, [t.pnl for t in res.trades])
    print("EV calibration (predicted vs realized $/trade):",
          {k: round(v, 3) if isinstance(v, float) else v for k, v in cal.items()})
    return ts


if __name__ == "__main__":
    print("=== vol forecast = recent 21-day realized vol only ===")
    report(run_backtest(EVSizedPutSpread, parameters={"conservative_vol": False}))
    print("\n=== vol forecast = max(21-day, 1-year realized vol) ===")
    report(run_backtest(EVSizedPutSpread))
