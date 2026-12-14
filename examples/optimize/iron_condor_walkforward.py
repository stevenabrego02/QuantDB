"""Tune an iron condor on the real engine with walk-forward testing.

Parameters are read with get_parameter, so the optimizer can inject them.
Uses the offline "synthetic" dataset by default; pass dataset="dolthub" to
EngineRunner for real end-of-day chains (needs network access to DoltHub).

python examples/optimize/iron_condor_walkforward.py
"""
from quantdb import Algorithm, GBMSource, OptionStrategies, SyntheticChainSource
from quantdb.optimize import EngineRunner, SearchSpace, guard_report, walk_forward


class TunableCondor(Algorithm):
    def initialize(self):
        self.set_cash(100_000)
        self.symbol = self.add_option("SPY", lambda c: c.dte_between(15, 60).strikes_around(40))
        self.delta = self.get_parameter("short_delta", 0.16)
        self.wing = self.get_parameter("wing", 10)
        self.dte = self.get_parameter("target_dte", 30)
        self.take_profit = self.get_parameter("take_profit", 0.5)
        self.stop = self.get_parameter("stop_mult", 2.0)
        self.credit, self.expiry = 0.0, None

    def on_data(self, data):
        chain = data.chains.get(self.symbol)
        if chain is None:
            return
        if not self.portfolio.invested:
            expiry = chain.expiry_nearest_dte(self.dte)
            condor = OptionStrategies.iron_condor(chain, expiry, put_delta=-self.delta, call_delta=self.delta,
                                                  wing=self.wing)
            order = self.buy(condor, 2)
            if order.status.value == "filled":
                self.credit = -sum(f.price * f.quantity for f in order.fills) * 100
                self.expiry = expiry
            return
        value = sum(p.quantity * self.portfolio.marks.get(s, 0) * 100 for s, p in self.portfolio.positions.items())
        dte = (self.expiry - self.time.date()).days
        if self.credit > 0 and (-value <= (1 - self.take_profit) * self.credit or -value >= self.stop * self.credit
                                or dte <= 7):
            self.liquidate()


SPACE = SearchSpace.from_dict({
    "short_delta": {"kind": "float", "low": 0.08, "high": 0.30, "default": 0.16, "step": 0.02},
    "wing": {"kind": "int", "low": 5, "high": 20, "default": 10, "step": 5},
    "target_dte": {"kind": "int", "low": 20, "high": 45, "default": 30, "step": 5},
    "take_profit": {"kind": "float", "low": 0.3, "high": 0.8, "default": 0.5, "step": 0.1},
    "stop_mult": {"kind": "float", "low": 1.0, "high": 3.0, "default": 2.0, "step": 0.5},
})

if __name__ == "__main__":
    # build data sources once and reuse them for every trial
    runner = EngineRunner(data=GBMSource(s0=400, sigma=0.18), chains=SyntheticChainSource())
    wf = walk_forward(runner, TunableCondor, SPACE, "2019-01-01", "2023-12-31", objective="sharpe",
                      train_days=378, test_days=126, purge_days=30, n_trials=12)
    print(wf.report().round(3).to_string())
    print("stitched OOS:", {k: round(v, 3) for k, v in wf.oos_stats.items()})
    print(guard_report(sweep=wf.sweeps[-1], walk_forward=wf))
