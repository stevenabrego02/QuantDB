"""The iron condor from examples/iron_condor.py, made event- and regime-aware the way a desk would:

- no new condor if an FOMC decision lands before the condor's expiry (parameter avoid_events,
  default on). CPI and the jobs report come every month, so a 30-DTE condor always spans one;
  for those the rule is "open right after the release" (parameter post_release) instead,
- no new condor when the VIX curve is in backwardation (VIX / VIX3M > 1) or VIX is in the
  "crisis" bucket,
- half size when market news is unusually busy and negative.

Run both ways and compare:
    python examples/signals/event_aware_condor.py
"""
from datetime import date

from quantdb import Algorithm, OptionStrategies, run_backtest
from quantdb.signals import FeatureBuilder, SignalStore, market_calendar
from quantdb.signals.synthetic import synthetic_event_world


class EventAwareCondor(Algorithm):
    def initialize(self):
        self.set_start_date(2021, 1, 1)
        self.set_end_date(2024, 12, 31)
        self.set_cash(5_000)
        self.symbol = self.add_option("SPY", lambda c: c.dte_between(20, 50).strikes_around(40))
        self.credit, self.expiry = 0.0, None

    def on_data(self, data):
        chain = data.chains.get(self.symbol)
        if chain is None:
            return
        if not self.portfolio.invested:
            expiry = chain.expiry_nearest_dte(30)
            sig = self.signals
            if self.get_parameter("avoid_events", True):
                if sig.event_before("event.fomc", expiry):
                    return
                if self.get_parameter("post_release", False) and min(
                        sig.feature("cpi_days_since", 99), sig.feature("jobs_days_since", 99)) > 1:
                    return
                if sig.feature("vix_term_ratio", 0.9) > 1.0 or sig.feature("vix_regime", 1) >= 3:
                    return
            qty = 1
            if self.get_parameter("avoid_events", True) and sig.feature("mkt_news_count_z", 0) > 1.5 \
                    and sig.feature("mkt_news_sent_ewm", 0) < -0.1:
                return  # with 1 lot at $5K, "half size" means skip
            condor = OptionStrategies.iron_condor(chain, expiry, put_delta=-0.16, call_delta=0.16, wing=5)
            order = self.buy(condor, qty)
            if order.status.value == "filled":
                self.credit = -sum(f.price * f.quantity for f in order.fills) * 100
                self.expiry = expiry
            return
        value = sum(p.quantity * self.portfolio.marks.get(s, 0) * 100 for s, p in self.portfolio.positions.items())
        dte = (self.expiry - self.time.date()).days
        if -value <= 0.5 * self.credit or -value >= 2 * self.credit or dte <= 7:
            self.liquidate()


if __name__ == "__main__":
    # NOTE: the "synthetic" dataset's prices know nothing about these events, so this run shows the
    # API and how often the filters stand aside, not whether they help. Judge that with
    # quantdb.signals.evaluate on real data (see examples/signals/signal_value_report.py).
    # Calendar is real (FOMC dates, OPEX rules); VIX and news are synthetic here. On your PC, build
    # the store with `python -m quantdb.signals backfill` and pass SQLiteSignalStore() instead.
    _, store, _ = synthetic_event_world("2019-01-01", "2024-12-31")
    import pandas as pd

    feats = FeatureBuilder(store).build(pd.bdate_range("2020-06-01", "2024-12-31"))
    for flag in (False, True):
        res = run_backtest(EventAwareCondor, dataset="synthetic", parameters={"avoid_events": flag},
                           signals=store, signal_features=feats)
        print(f"avoid_events={flag}\n{res.summary()}\n")
