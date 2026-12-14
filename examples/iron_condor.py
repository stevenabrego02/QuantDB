"""Sell a ~16-delta iron condor about 30 days out; take profit at 50% of credit,
stop at 2x credit, or close at 7 DTE."""
from quantdb import Algorithm, OptionStrategies


class IronCondor(Algorithm):
    def initialize(self):
        self.set_start_date(2022, 1, 1)
        self.set_end_date(2023, 12, 31)
        self.set_cash(100_000)
        self.symbol = self.add_option(self.get_parameter("symbol", "SPY"), lambda c: c.dte_between(20, 50).strikes_around(40))
        self.credit = 0.0
        self.expiry = None

    def on_data(self, data):
        chain = data.chains.get(self.symbol)
        if chain is None:
            return
        if not self.portfolio.invested:
            expiry = chain.expiry_nearest_dte(30)
            condor = OptionStrategies.iron_condor(chain, expiry, put_delta=-0.16, call_delta=0.16, wing=10)
            order = self.buy(condor, 2)
            if order.status.value == "filled":
                self.credit = -sum(f.price * f.quantity for f in order.fills) * 100
                self.expiry = expiry
            return
        # mark-to-market value of the open condor (negative = liability)
        value = sum(p.quantity * self.portfolio.marks.get(s, 0) * 100 for s, p in self.portfolio.positions.items())
        dte = (self.expiry - self.time.date()).days
        if -value <= 0.5 * self.credit or -value >= 2 * self.credit or dte <= 7:
            self.liquidate()
        self.plot("Condor", "open value", value)
