"""The wheel: sell 30-delta cash-secured puts; when assigned, sell 30-delta covered calls."""
from quantdb import Algorithm, OptionRight


class Wheel(Algorithm):
    def initialize(self):
        self.set_start_date(2022, 1, 1)
        self.set_end_date(2023, 12, 31)
        self.set_cash(100_000)
        self.set_settlement("physical")  # the wheel needs assignment into shares
        self.sym = self.add_option(self.get_parameter("symbol", "SPY"), lambda c: c.dte_between(25, 45).strikes_around(30))

    def on_data(self, data):
        chain = data.chains.get(self.sym)
        if chain is None or self.portfolio.option_positions():
            return
        expiry = chain.expiry_nearest_dte(35)
        shares = self.portfolio[self.sym].quantity
        if shares >= 100:
            call = chain.nearest_delta(0.30, OptionRight.CALL, expiry)
            self.market_order(call.contract, -(shares // 100), tag="covered call")
        else:
            put = chain.nearest_delta(-0.30, OptionRight.PUT, expiry)
            contracts = int(self.portfolio.buying_power() // (put.strike * 100))
            if contracts > 0:
                self.market_order(put.contract, -contracts, tag="cash-secured put")

    def on_assignment(self, contract, quantity):
        self.log(f"assigned on {contract}")
