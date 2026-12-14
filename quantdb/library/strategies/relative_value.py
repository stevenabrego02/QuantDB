"""Relative-value volatility trades: implied vs realized, term structure, skew.

These are the EOD-feasible cousins of what systematic vol desks run: trade the
*shape* or the *mispricing* of the surface rather than outright direction, and
neutralize delta with the underlying.
"""
from __future__ import annotations

from .. import compat as C
from .. import signals as S
from ..base import LibraryStrategy, Position
from ..params import Param
from .vol_premium import VOL_PARAMS, VolSignalMixin


class ImpliedVsRealized(VolSignalMixin, LibraryStrategy):
    NAME = "implied_vs_realized"
    STYLE = "long/short vol, delta-neutral"
    PREMIUM = "mixed"
    DESCRIPTION = ("Z-score the spread between IV30 and a realized-vol forecast. Rich IV: sell a "
                   "delta-hedged straddle. Cheap IV: buy one and gamma-scalp daily. Exit when the "
                   "z-score mean-reverts.")
    FEASIBILITY = ("Feasible. Long-gamma scalping is weaker with daily hedges than intraday (you "
                   "capture close-to-close moves only), so the long side is a GUESS to validate.")
    PARAMS = {
        **VOL_PARAMS,
        "z_entry": Param(1.0, 0.25, 3.0, description="Enter when |VRP z-score| exceeds this"),
        "z_exit": Param(0.25, 0.0, 1.5, description="Exit when |z| falls below this"),
        "allow_long": Param(True, kind="bool", description="Allow the long-vol side"),
        "allow_short": Param(True, kind="bool", description="Allow the short-vol side"),
        "hedge_band": Param(0.05, 0.0, 0.5, description="Re-hedge band as a fraction of gross option delta"),
        "profit_take": Param(0.5, 0.1, 3.0, description="Close at this fraction of initial premium as profit"),
        "stop_loss": Param(0.6, 0.2, 3.0, description="Close when loss reaches this multiple of initial premium"),
        "min_vrp": Param(-1.0, -1.0, 0.1, tunable=False, description="Unused here; the z-score gates entries"),
    }

    def maybe_enter(self, data) -> bool:
        z = self.sig.get("vrp_z")
        if z is None or not self.vrp_hist.ready():
            return False
        side = 0
        if z >= self.p.z_entry and self.p.allow_short and not self.vol_spike():
            side = -1
        elif z <= -self.p.z_entry and self.p.allow_long:
            side = 1
        if not side:
            return False
        chain = self.chain()
        exp = self.pick_expiry(chain, self.p.target_dte, lo=self.p.exit_dte + 3)
        if exp is None:
            return False
        c, p = self.atm(chain, exp, True), self.atm(chain, exp, False)
        if c is None or p is None:
            return False
        if side < 0:
            units = self.contracts_for(self.naked_risk(), undefined=True)
        else:
            units = self.contracts_for((C.c_mid(c) + C.c_mid(p)) * C.MULTIPLIER)
        return self.open_position(self.NAME, [(c, side), (p, side)], units, hedged=True,
                                  meta={"side": side, "z": z}) is not None

    def should_exit(self, pos: Position) -> str | None:
        z = self.sig.get("vrp_z")
        if z is not None and abs(z) < self.p.z_exit:
            return "z_revert"
        return None


class TermStructure(VolSignalMixin, LibraryStrategy):
    NAME = "term_structure"
    STYLE = "relative value, vega-hedged"
    PREMIUM = "mixed"
    DESCRIPTION = ("Trade the slope of ATM IV between a front and a back maturity with calendar "
                   "spreads. Steep contango: sell front, buy back (roll-down carry). Inverted "
                   "curve: buy front, sell back, betting on normalization.")
    FEASIBILITY = ("Feasible on EOD chains. Slope thresholds are GUESSES; tune them. The inverted "
                   "curve trade is lower conviction and off by default.")
    PARAMS = {
        "front_dte": Param(30, 7, 60, kind="int", step=1, description="Front maturity (days)"),
        "back_dte": Param(90, 45, 180, kind="int", step=5, description="Back maturity (days)"),
        "contango_entry": Param(0.08, 0.0, 0.30, description="Enter carry calendar when back/front - 1 exceeds this"),
        "backwardation_entry": Param(-0.10, -0.40, 0.0, description="Enter reverse calendar when back/front - 1 is below this"),
        "slope_z_exit": Param(0.0, -1.0, 1.0, description="Exit carry trade when slope z-score drops below this"),
        "allow_reverse": Param(False, kind="bool", description="Allow the inverted-curve (reverse calendar) trade"),
        "vega_neutral": Param(True, kind="bool", description="Size back leg for vega neutrality instead of 1:1"),
        "delta_hedge": Param(True, kind="bool", description="Delta-hedge with the underlying"),
        "exit_dte": Param(5, 0, 20, kind="int", step=1, description="Close when front leg reaches this DTE"),
        "profit_take": Param(0.4, 0.1, 2.0, description="Close at this fraction of initial premium as profit"),
        "stop_loss": Param(0.5, 0.2, 2.0, description="Close when loss reaches this multiple of initial premium"),
        "target_dte": Param(30, 7, 60, kind="int", tunable=False, description="Used for RV forecast horizon"),
        "rv_method": VOL_PARAMS["rv_method"], "rv_forecast": VOL_PARAMS["rv_forecast"],
        "spike_mult": VOL_PARAMS["spike_mult"],
    }

    def option_window(self):
        return (0, 200)

    def setup(self) -> None:
        super().setup()
        self.slope_hist = S.RollingStat(252)

    def _slope_now(self):
        chain = self.chain()
        spot = self.spot()
        if chain is None or not spot:
            return None, None, None
        pts = S.term_points(chain, spot, self.today)
        f = S.constant_maturity(pts, self.p.front_dte)
        b = S.constant_maturity(pts, self.p.back_dte)
        return (b / f - 1.0 if f and b else None), f, b

    def signal_update(self, data) -> None:
        super().signal_update(data)
        slope, f, b = self._slope_now()
        self.sig["slope"] = slope
        self.sig["slope_z"] = self.slope_hist.zscore(slope) if slope is not None else None
        self.slope_hist.add(slope)
        if slope is not None:
            self.plot("Signals", "term_slope", slope)

    def maybe_enter(self, data) -> bool:
        slope = self.sig.get("slope")
        if slope is None:
            return False
        if slope >= self.p.contango_entry and not self.vol_spike():
            side = -1   # short front, long back
        elif self.p.allow_reverse and slope <= self.p.backwardation_entry:
            side = 1
        else:
            return False
        chain = self.chain()
        fe = self.pick_expiry(chain, self.p.front_dte, lo=self.p.exit_dte + 3)
        be = self.pick_expiry(chain, self.p.back_dte, lo=(fe - self.today).days + 20 if fe else None)
        if fe is None or be is None or be <= fe:
            return False
        legs = []
        spot = self.spot()
        for call in (True, False):   # straddle calendar keeps it delta-light
            fq = self.atm(chain, fe, call)
            bq = self.atm(chain, be, call)
            if fq is None or bq is None:
                return False
            ratio = 1
            if self.p.vega_neutral:
                vf = S.contract_greeks(fq, spot, self.today)["vega"]
                vb = S.contract_greeks(bq, spot, self.today)["vega"]
                ratio = max(1, round(vf / vb)) if vb > 0 else 1
                # back vega per contract is larger, so ratio is usually 1;
                # keep integer legs and accept small residual vega
            legs += [(fq, side * 1), (bq, -side * ratio)]
        debit = sum(n * C.c_mid(q) for q, n in legs) * C.MULTIPLIER
        risk = abs(debit) if debit > 0 else self.naked_risk() * 0.5
        units = self.contracts_for(risk, undefined=debit <= 0)
        return self.open_position(self.NAME, legs, units, hedged=self.p.delta_hedge,
                                  meta={"slope": slope, "side": side}) is not None

    def should_exit(self, pos: Position) -> str | None:
        z = self.sig.get("slope_z")
        if pos.meta.get("side") == -1 and z is not None and z < self.p.slope_z_exit and self.sig.get("slope", 1) < 0:
            return "curve_inverted"
        return None


class SkewTrade(VolSignalMixin, LibraryStrategy):
    NAME = "skew_trade"
    STYLE = "relative value, delta-hedged"
    PREMIUM = "mixed"
    DESCRIPTION = ("Z-score normalized 25-delta skew ((put25 - call25) / ATM). Steep skew: sell the "
                   "25d put, buy the 25d call (risk reversal), delta-hedged. Flat skew: the reverse.")
    FEASIBILITY = ("Feasible on EOD chains with IVs. Skew is sticky and crash-linked: the short-skew "
                   "side carries jump risk that daily data cannot hedge. Thresholds are GUESSES.")
    PARAMS = {
        **VOL_PARAMS,
        "z_entry": Param(1.25, 0.5, 3.0, description="Enter when |skew z-score| exceeds this"),
        "z_exit": Param(0.25, 0.0, 1.5, description="Exit when |z| falls below this"),
        "leg_delta": Param(0.25, 0.10, 0.40, description="Absolute delta of the risk-reversal legs"),
        "structure": Param("risk_reversal", kind="choice", choices=["risk_reversal", "put_spread"],
                           description="Risk reversal, or a put vertical (ATM vs leg_delta put) for defined risk"),
        "allow_long_skew": Param(True, kind="bool", description="Allow buying skew when it is flat"),
        "hedge_band": Param(0.10, 0.0, 0.5, description="Re-hedge band"),
        "stop_loss": Param(1.0, 0.25, 4.0, description="Close when loss reaches this multiple of initial premium"),
        "profit_take": Param(1.0, 0.25, 4.0, description="Close at this fraction of initial premium as profit"),
        "min_vrp": Param(-1.0, -1.0, 0.1, tunable=False, description="Unused here"),
    }

    def setup(self) -> None:
        super().setup()
        self.skew_hist = S.RollingStat(252)

    def signal_update(self, data) -> None:
        super().signal_update(data)
        sk = self.sig.get("skew25")
        self.sig["skew_z"] = self.skew_hist.zscore(sk) if sk is not None else None
        self.skew_hist.add(sk)
        if sk is not None:
            self.plot("Signals", "skew25", sk)

    def maybe_enter(self, data) -> bool:
        z = self.sig.get("skew_z")
        if z is None or not self.skew_hist.ready():
            return False
        if z >= self.p.z_entry and not self.vol_spike():
            side = -1      # sell rich puts
        elif z <= -self.p.z_entry and self.p.allow_long_skew:
            side = 1       # buy cheap puts
        else:
            return False
        chain = self.chain()
        exp = self.pick_expiry(chain, self.p.target_dte, lo=self.p.exit_dte + 3)
        if exp is None:
            return False
        d = self.p.leg_delta
        put = self.by_delta(chain, exp, -d)
        if self.p.structure == "risk_reversal":
            call = self.by_delta(chain, exp, d)
            legs = [(put, side), (call, -side)]
            units = self.contracts_for(self.naked_risk(), undefined=True)
            ml = None
        else:
            atm_put = self.atm(chain, exp, False)
            if put is None or atm_put is None or C.c_strike(atm_put) <= C.c_strike(put):
                return False
            # 1x2 put ratio: short skew sells two OTM puts against one ATM put
            # (roughly vega-neutral, long the ATM-vs-wing vol spread when side=+1)
            legs = [(put, side * 2), (atm_put, -side)]
            units = self.contracts_for(self.naked_risk(), undefined=True)
            ml = None
        return self.open_position(self.NAME, legs, units, hedged=True, max_loss_per_unit=ml,
                                  meta={"side": side, "z": z}) is not None

    def should_exit(self, pos: Position) -> str | None:
        z = self.sig.get("skew_z")
        if z is not None and abs(z) < self.p.z_exit:
            return "z_revert"
        return None
