"""Classic premium-selling structures, parameterized for optimization.

Every listed-options shop runs some version of these; the edge (if any) is in
entry filters, strike selection and management, which is what the params expose.
"""
from __future__ import annotations

from .. import compat as C
from ..base import LibraryStrategy
from ..params import Param
from .vol_premium import VOL_PARAMS, VolSignalMixin

_FILTERS = {
    "min_iv_rank": Param(0.0, 0.0, 0.9, description="Enter only if IV rank (252d) is at least this"),
    "min_vrp": Param(-1.0, -1.0, 0.10, description="Enter only if IV30 minus forecast RV exceeds this (-1 disables)"),
    "target_dte": Param(45, 7, 90, kind="int", step=1, description="Target days to expiry at entry"),
    "rv_method": VOL_PARAMS["rv_method"], "rv_forecast": VOL_PARAMS["rv_forecast"],
    "spike_mult": Param(10.0, 1.1, 10.0, description="Skip entries when 5d RV exceeds forecast by this multiple (10 = off)"),
}


class _Filtered(VolSignalMixin, LibraryStrategy):
    def passes(self) -> bool:
        if self.p.min_vrp > -1.0 and (self.sig.get("vrp") is None or self.sig["vrp"] < self.p.min_vrp):
            return False
        if self.p.min_iv_rank > 0 and (self.sig.get("iv_rank") or 0.0) < self.p.min_iv_rank:
            return False
        return not self.vol_spike()

    def expiry(self):
        return self.pick_expiry(self.chain(), self.p.target_dte, lo=self.p.exit_dte + 3)


class IronCondor(_Filtered):
    NAME = "iron_condor"
    STYLE = "defined-risk short vol"
    DESCRIPTION = "Short put and call at target deltas with long wings at a fixed width."
    FEASIBILITY = "Fully feasible on EOD data."
    PARAMS = {**_FILTERS,
              "put_delta": Param(-0.16, -0.40, -0.05, description="Short put delta"),
              "call_delta": Param(0.16, 0.05, 0.40, description="Short call delta"),
              "wing_pct": Param(0.03, 0.005, 0.10, description="Wing width as a fraction of spot")}

    def maybe_enter(self, data) -> bool:
        if not self.passes():
            return False
        ch, exp, spot = self.chain(), self.expiry(), self.spot()
        if exp is None:
            return False
        sp, sc = self.by_delta(ch, exp, self.p.put_delta), self.by_delta(ch, exp, self.p.call_delta)
        if sp is None or sc is None:
            return False
        w = spot * self.p.wing_pct
        lp = self.by_strike(ch, exp, C.c_strike(sp) - w, False)
        lc = self.by_strike(ch, exp, C.c_strike(sc) + w, True)
        if lp is None or lc is None or C.c_strike(lp) >= C.c_strike(sp) or C.c_strike(lc) <= C.c_strike(sc):
            return False
        legs = [(sp, -1), (sc, -1), (lp, 1), (lc, 1)]
        credit = sum(-n * C.c_mid(q) for q, n in legs)
        width = max(C.c_strike(sp) - C.c_strike(lp), C.c_strike(lc) - C.c_strike(sc))
        ml = (width - credit) * C.MULTIPLIER
        if credit <= 0 or ml <= 0:
            return False
        return self.open_position(self.NAME, legs, self.contracts_for(ml), max_loss_per_unit=ml) is not None


class IronButterfly(_Filtered):
    NAME = "iron_butterfly"
    STYLE = "defined-risk short vol"
    DESCRIPTION = "Short ATM straddle with long wings; higher credit, tighter profit zone than a condor."
    FEASIBILITY = "Fully feasible on EOD data."
    PARAMS = {**_FILTERS,
              "wing_pct": Param(0.05, 0.01, 0.15, description="Wing distance as a fraction of spot"),
              "profit_take": Param(0.25, 0.1, 1.0, description="Close at this fraction of credit")}

    def maybe_enter(self, data) -> bool:
        if not self.passes():
            return False
        ch, exp, spot = self.chain(), self.expiry(), self.spot()
        if exp is None:
            return False
        c, p = self.atm(ch, exp, True), self.atm(ch, exp, False)
        wc = self.by_strike(ch, exp, spot * (1 + self.p.wing_pct), True)
        wp = self.by_strike(ch, exp, spot * (1 - self.p.wing_pct), False)
        if None in (c, p, wc, wp):
            return False
        legs = [(c, -1), (p, -1), (wc, 1), (wp, 1)]
        credit = sum(-n * C.c_mid(q) for q, n in legs)
        width = max(C.c_strike(wc) - C.c_strike(c), C.c_strike(p) - C.c_strike(wp))
        ml = (width - credit) * C.MULTIPLIER
        if credit <= 0 or ml <= 0:
            return False
        return self.open_position(self.NAME, legs, self.contracts_for(ml), max_loss_per_unit=ml) is not None


class CreditSpread(_Filtered):
    NAME = "credit_spread"
    STYLE = "defined-risk short vol, directional tilt"
    DESCRIPTION = "Put credit spread (bull) or call credit spread (bear) at a target short delta."
    FEASIBILITY = "Fully feasible on EOD data."
    PARAMS = {**_FILTERS,
              "side": Param("put", kind="choice", choices=["put", "call"], description="Put (bullish) or call (bearish) spread"),
              "short_delta": Param(0.25, 0.05, 0.45, description="Absolute delta of the short leg"),
              "wing_pct": Param(0.02, 0.005, 0.10, description="Width as a fraction of spot"),
              "trend_filter": Param(0, 0, 200, kind="int", step=10, description="If > 0, only sell put spreads above (call spreads below) this-day moving average")}

    def maybe_enter(self, data) -> bool:
        if not self.passes():
            return False
        put = self.p.side == "put"
        h = self.hist[self.underlyings()[0]]
        n = int(self.p.trend_filter)
        if n > 0:
            if len(h) < n:
                return False
            ma = sum(list(h.c)[-n:]) / n
            if (put and h.c[-1] < ma) or (not put and h.c[-1] > ma):
                return False
        ch, exp, spot = self.chain(), self.expiry(), self.spot()
        if exp is None:
            return False
        s = self.by_delta(ch, exp, -self.p.short_delta if put else self.p.short_delta)
        if s is None:
            return False
        k = C.c_strike(s) - spot * self.p.wing_pct if put else C.c_strike(s) + spot * self.p.wing_pct
        l = self.by_strike(ch, exp, k, not put)
        if l is None or C.c_strike(l) == C.c_strike(s):
            return False
        legs = [(s, -1), (l, 1)]
        credit = C.c_mid(s) - C.c_mid(l)
        ml = (abs(C.c_strike(s) - C.c_strike(l)) - credit) * C.MULTIPLIER
        if credit <= 0 or ml <= 0:
            return False
        return self.open_position(self.NAME, legs, self.contracts_for(ml), max_loss_per_unit=ml) is not None


class Wheel(_Filtered):
    NAME = "wheel"
    STYLE = "income, long equity bias"
    DESCRIPTION = ("Sell cash-secured puts; if assigned, sell covered calls on the shares until "
                   "called away. Lets options expire so assignment happens.")
    FEASIBILITY = "Fully feasible on EOD data (engine handles assignment at expiry)."
    PARAMS = {**_FILTERS,
              "target_dte": Param(30, 7, 60, kind="int", step=1, description="Target days to expiry"),
              "put_delta": Param(-0.30, -0.50, -0.10, description="Cash-secured put delta"),
              "call_delta": Param(0.30, 0.10, 0.50, description="Covered call delta"),
              "exit_dte": Param(-1, -1, 10, kind="int", step=1, description="-1 lets options expire (wheel default)"),
              "profit_take": Param(0.8, 0.2, 10.0, description="Buy back early at this fraction of credit"),
              "stop_loss": Param(10.0, 1.0, 10.0, description="Loss multiple to cut (10 = never)"),
              "max_positions": Param(1, 1, 1, kind="int", tunable=False, description="One leg at a time"),
              "entry_every_days": Param(1, 1, 5, kind="int", tunable=False, description="Re-enter the next day"),
              "risk_per_trade": Param(0.9, 0.1, 1.0, description="Fraction of equity committed to the put's cash secure")}

    def setup(self) -> None:
        super().setup()
        settle = getattr(self, "set_settlement", None)
        if callable(settle):
            settle("physical")   # the wheel needs assignment; engine default closes before expiry
        else:
            self.settlement = "physical"

    def maybe_enter(self, data) -> bool:
        sym = self.underlyings()[0]
        shares = C.holding_qty(self, sym)
        ch, exp, spot = self.chain(), self.expiry(), self.spot()
        if exp is None:
            return False
        if shares >= 100:
            q = self.by_delta(ch, exp, self.p.call_delta)
            return self.open_position("wheel_call", [(q, -1)], int(shares // 100)) is not None
        if not self.passes():
            return False
        q = self.by_delta(ch, exp, self.p.put_delta)
        if q is None:
            return False
        units = self.contracts_for(C.c_strike(q) * C.MULTIPLIER)
        return self.open_position("wheel_put", [(q, -1)], units) is not None


class CoveredCall(_Filtered):
    NAME = "covered_call"
    STYLE = "income, long equity"
    DESCRIPTION = "Buy-write: hold 100 shares per contract and sell calls at a target delta, rolling each cycle."
    FEASIBILITY = "Fully feasible on EOD data."
    PARAMS = {**_FILTERS,
              "target_dte": Param(30, 7, 60, kind="int", step=1, description="Target days to expiry"),
              "call_delta": Param(0.25, 0.05, 0.50, description="Short call delta"),
              "exit_dte": Param(1, 0, 10, kind="int", step=1, description="Roll when the call reaches this DTE"),
              "stock_fraction": Param(0.9, 0.1, 1.0, description="Fraction of equity in the stock"),
              "max_positions": Param(1, 1, 1, kind="int", tunable=False, description="One call at a time"),
              "entry_every_days": Param(1, 1, 5, kind="int", tunable=False, description="Re-enter the next day"),
              "stop_loss": Param(3.0, 0.5, 10.0, description="Buy back the call at this loss multiple")}

    def maybe_enter(self, data) -> bool:
        sym = self.underlyings()[0]
        spot = self.spot()
        shares = C.holding_qty(self, sym)
        if shares < 100:
            want = int(self.equity() * self.p.stock_fraction / spot / 100) * 100
            if want > shares:
                self.market_order(sym, int(want - shares))
                shares = want
        if shares < 100:
            return False
        ch, exp = self.chain(), self.expiry()
        if exp is None or not self.passes():
            return False
        q = self.by_delta(ch, exp, self.p.call_delta)
        return self.open_position(self.NAME, [(q, -1)], int(shares // 100)) is not None
