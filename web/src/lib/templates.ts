// Starter strategies, written against the engine's Python API (quantdb.Algorithm).
// The iron condor, wheel and straddle are the engine's own examples/ files.
export interface Template {
  id: string;
  name: string;
  description: string;
  code: string;
}

export const templates: Template[] = [
  {
    id: "iron-condor",
    name: "Iron condor (16-delta)",
    description: "Sells a ~16-delta iron condor 30 days out; takes profit at 50%, stops at 2x credit.",
    code: "\"\"\"Sell a ~16-delta iron condor about 30 days out; take profit at 50% of credit,\nstop at 2x credit, or close at 7 DTE.\"\"\"\nfrom quantdb import Algorithm, OptionStrategies\n\n\nclass IronCondor(Algorithm):\n    def initialize(self):\n        self.set_start_date(2022, 1, 1)\n        self.set_end_date(2023, 12, 31)\n        self.set_cash(100_000)\n        self.symbol = self.add_option(self.get_parameter(\"symbol\", \"SPY\"), lambda c: c.dte_between(20, 50).strikes_around(40))\n        self.credit = 0.0\n        self.expiry = None\n\n    def on_data(self, data):\n        chain = data.chains.get(self.symbol)\n        if chain is None:\n            return\n        if not self.portfolio.invested:\n            expiry = chain.expiry_nearest_dte(30)\n            condor = OptionStrategies.iron_condor(chain, expiry, put_delta=-0.16, call_delta=0.16, wing=10)\n            order = self.buy(condor, 2)\n            if order.status.value == \"filled\":\n                self.credit = -sum(f.price * f.quantity for f in order.fills) * 100\n                self.expiry = expiry\n            return\n        # mark-to-market value of the open condor (negative = liability)\n        value = sum(p.quantity * self.portfolio.marks.get(s, 0) * 100 for s, p in self.portfolio.positions.items())\n        dte = (self.expiry - self.time.date()).days\n        if -value <= 0.5 * self.credit or -value >= 2 * self.credit or dte <= 7:\n            self.liquidate()\n        self.plot(\"Condor\", \"open value\", value)\n",
  },
  {
    id: "covered-call",
    name: "Covered call",
    description: "Holds 100 shares and sells a 30-delta call about 30 days out.",
    code: "\"\"\"Hold 100 SPY shares and sell a 30-delta call about 30 days out against them.\"\"\"\nfrom quantdb import Algorithm, OptionRight\n\n\nclass CoveredCall(Algorithm):\n    def initialize(self):\n        self.set_start_date(2022, 1, 1)\n        self.set_end_date(2023, 12, 31)\n        self.set_cash(100_000)\n        self.sym = self.add_option(self.get_parameter(\"symbol\", \"SPY\"), lambda c: c.dte_between(25, 45).strikes_around(20))\n\n    def on_data(self, data):\n        if self.portfolio[self.sym].quantity < 100:\n            self.market_order(self.sym, 100, tag=\"shares\")\n            return\n        if self.portfolio.option_positions():\n            return\n        chain = data.chains.get(self.sym)\n        if chain is None:\n            return\n        call = chain.nearest_delta(0.30, OptionRight.CALL, chain.expiry_nearest_dte(30))\n        self.market_order(call.contract, -1, tag=\"covered call\")\n",
  },
  {
    id: "wheel",
    name: "The wheel",
    description: "Sells 30-delta cash-secured puts; when assigned, sells covered calls.",
    code: "\"\"\"The wheel: sell 30-delta cash-secured puts; when assigned, sell 30-delta covered calls.\"\"\"\nfrom quantdb import Algorithm, OptionRight\n\n\nclass Wheel(Algorithm):\n    def initialize(self):\n        self.set_start_date(2022, 1, 1)\n        self.set_end_date(2023, 12, 31)\n        self.set_cash(100_000)\n        self.sym = self.add_option(self.get_parameter(\"symbol\", \"SPY\"), lambda c: c.dte_between(25, 45).strikes_around(30))\n\n    def on_data(self, data):\n        chain = data.chains.get(self.sym)\n        if chain is None or self.portfolio.option_positions():\n            return\n        expiry = chain.expiry_nearest_dte(35)\n        shares = self.portfolio[self.sym].quantity\n        if shares >= 100:\n            call = chain.nearest_delta(0.30, OptionRight.CALL, expiry)\n            self.market_order(call.contract, -(shares // 100), tag=\"covered call\")\n        else:\n            put = chain.nearest_delta(-0.30, OptionRight.PUT, expiry)\n            contracts = int(self.portfolio.buying_power() // (put.strike * 100))\n            if contracts > 0:\n                self.market_order(put.contract, -contracts, tag=\"cash-secured put\")\n\n    def on_assignment(self, contract, quantity):\n        self.log(f\"assigned on {contract}\")\n",
  },
  {
    id: "long-straddle",
    name: "Long straddle",
    description: "Buys an at-the-money straddle 45 days out and holds it 21 days.",
    code: "\"\"\"Buy an ATM straddle ~45 days out each month and hold for 21 days.\"\"\"\nfrom quantdb import Algorithm, OptionStrategies\n\n\nclass LongStraddle(Algorithm):\n    def initialize(self):\n        self.set_start_date(2022, 1, 1)\n        self.set_end_date(2023, 12, 31)\n        self.set_cash(50_000)\n        self.sym = self.add_option(self.get_parameter(\"symbol\", \"SPY\"), lambda c: c.dte_between(35, 60).strikes_around(5))\n        self.opened = None\n\n    def on_data(self, data):\n        if self.portfolio.invested:\n            if (self.time - self.opened).days >= 21:\n                self.liquidate()\n            return\n        chain = data.chains.get(self.sym)\n        if chain:\n            self.buy(OptionStrategies.straddle(chain, chain.expiry_nearest_dte(45)), 1)\n            self.opened = self.time\n",
  },
  {
    id: "blank",
    name: "Blank algorithm",
    description: "An empty algorithm to start from.",
    code: "from quantdb import Algorithm\n\n\nclass MyStrategy(Algorithm):\n    def initialize(self):\n        self.set_start_date(2023, 1, 1)\n        self.set_end_date(2023, 12, 31)\n        self.set_cash(100_000)\n        self.sym = self.add_option(self.get_parameter(\"symbol\", \"SPY\"), lambda c: c.dte_between(20, 50).strikes_around(15))\n\n    def on_data(self, data):\n        chain = data.chains.get(self.sym)\n        if chain is None:\n            return\n",
  },
];
