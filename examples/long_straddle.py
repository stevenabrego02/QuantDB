"""Buy an ATM straddle ~45 days out each month and hold for 21 days."""
from quantdb import Algorithm, OptionStrategies


class LongStraddle(Algorithm):
    def initialize(self):
        self.set_start_date(2022, 1, 1)
        self.set_end_date(2023, 12, 31)
        self.set_cash(50_000)
        self.sym = self.add_option(self.get_parameter("symbol", "SPY"), lambda c: c.dte_between(35, 60).strikes_around(5))
        self.opened = None

    def on_data(self, data):
        if self.portfolio.invested:
            if (self.time - self.opened).days >= 21:
                self.liquidate()
            return
        chain = data.chains.get(self.sym)
        if chain:
            self.buy(OptionStrategies.straddle(chain, chain.expiry_nearest_dte(45)), 1)
            self.opened = self.time
