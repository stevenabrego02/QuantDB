"""Short-volatility strategies that harvest the variance risk premium.

Public basis: implied vol on index options has exceeded subsequently realized
vol most of the time (Bakshi & Kapadia 2003; Carr & Wu 2009; Israelov &
Nielsen 2015 "Still not cheap"). Market makers and vol funds harvest it with
short, often delta-hedged, option positions sized to tail risk.
"""
from __future__ import annotations

from .. import compat as C
from .. import signals as S
from ..base import LibraryStrategy
from ..params import Param


class VolSignalMixin:
    """Tracks IV30, RV forecast, VRP and IV rank for the first underlying."""

    def setup(self) -> None:
        self.iv_hist = S.RollingStat(252)
        self.vrp_hist = S.RollingStat(252)
        self.sig: dict = {}

    def signal_update(self, data) -> None:
        sym = self.underlyings()[0]
        chain = C.get_chain(data, sym)
        spot = self.spot(sym)
        if chain is None or not spot:
            self.sig = {}
            return
        snap = S.surface_snapshot(chain, spot, self.today, dtes=(30, 60, 90))
        h = self.hist[sym]
        rv_now = h.rv(min(21, max(len(h) - 1, 2)), self.p.rv_method) if len(h) > 22 else None
        fc = h.forecast(int(self.p.target_dte), self.p.rv_forecast) if len(h) > 64 else rv_now
        iv30 = snap.get("iv30")
        vrp = (iv30 - fc) if (iv30 and fc) else None
        self.sig = {**snap, "rv21": rv_now, "rv_fc": fc, "vrp": vrp,
                    "iv_rank": self.iv_hist.rank(iv30) if iv30 else None,
                    "vrp_z": self.vrp_hist.zscore(vrp) if vrp is not None else None}
        self.iv_hist.add(iv30)
        self.vrp_hist.add(vrp)
        for k in ("iv30", "rv_fc", "vrp"):
            if self.sig.get(k) is not None:
                self.plot("Signals", k, self.sig[k])

    def vol_spike(self) -> bool:
        """Regime filter: short-term RV far above forecast means a vol shock is underway."""
        h = self.hist[self.underlyings()[0]]
        rv5 = h.rv(5, "close") if len(h) > 6 else None
        fc = self.sig.get("rv_fc")
        return bool(rv5 and fc and rv5 > self.p.spike_mult * fc)


VOL_PARAMS = {
    "target_dte": Param(35, 7, 90, kind="int", step=1, description="Target days to expiry at entry"),
    "rv_method": Param("yang_zhang", kind="choice", choices=["yang_zhang", "close", "parkinson"], description="Realized vol estimator"),
    "rv_forecast": Param("har", kind="choice", choices=["har", "ewma", "yang_zhang"], description="Realized vol forecast used for the VRP"),
    "min_vrp": Param(0.02, -0.05, 0.10, description="Enter only if IV30 minus forecast RV exceeds this (vol points as a fraction)"),
    "min_iv_rank": Param(0.0, 0.0, 0.9, description="Enter only if IV rank (252d) is at least this"),
    "spike_mult": Param(1.8, 1.1, 4.0, description="Skip entries when 5d RV exceeds forecast by this multiple"),
}


class VolRiskPremium(VolSignalMixin, LibraryStrategy):
    NAME = "vol_risk_premium"
    STYLE = "short vol"
    DESCRIPTION = ("Sell OTM puts/strangles (optionally winged into a condor) when implied vol "
                   "exceeds a realized-vol forecast, with an IV-rank gate and a vol-spike filter.")
    FEASIBILITY = ("Fully feasible on EOD data. Fills assume end-of-day marks plus engine slippage; "
                   "intraday stop-outs during crashes are not modeled, so tail losses are understated.")
    PARAMS = {
        **VOL_PARAMS,
        "structure": Param("strangle", kind="choice", choices=["put", "strangle", "iron_condor"],
                           description="Short put only, short strangle, or winged iron condor"),
        "put_delta": Param(-0.16, -0.45, -0.05, description="Short put delta"),
        "call_delta": Param(0.16, 0.05, 0.45, description="Short call delta"),
        "wing_delta": Param(0.05, 0.01, 0.15, description="Long wing delta (iron condor only)"),
        "delta_hedge": Param(False, kind="bool", description="Delta-hedge with the underlying"),
    }

    def maybe_enter(self, data) -> bool:
        sig = self.sig
        if not sig.get("vrp") or sig["vrp"] < self.p.min_vrp:
            return False
        if (sig.get("iv_rank") or 0.0) < self.p.min_iv_rank or self.vol_spike():
            return False
        chain = self.chain()
        exp = self.pick_expiry(chain, self.p.target_dte, lo=self.p.exit_dte + 3)
        if exp is None:
            return False
        sp = self.by_delta(chain, exp, self.p.put_delta)
        legs = [(sp, -1)]
        if self.p.structure in ("strangle", "iron_condor"):
            legs.append((self.by_delta(chain, exp, self.p.call_delta), -1))
        max_loss = None
        if self.p.structure == "iron_condor":
            lp = self.by_delta(chain, exp, -self.p.wing_delta)
            lc = self.by_delta(chain, exp, self.p.wing_delta)
            legs += [(lp, 1), (lc, 1)]
            if None in (sp, lp, legs[1][0], lc):
                return False
            width = max(C.c_strike(sp) - C.c_strike(lp), C.c_strike(lc) - C.c_strike(legs[1][0]))
            credit = sum(-n * C.c_mid(q) for q, n in legs)
            max_loss = (width - credit) * C.MULTIPLIER
            if width <= 0 or max_loss <= 0:
                return False
            units = self.contracts_for(max_loss)
        else:
            units = self.contracts_for(self.naked_risk(short_legs=1), undefined=True)
        return self.open_position(self.NAME, legs, units, hedged=self.p.delta_hedge,
                                  max_loss_per_unit=max_loss, meta={"vrp": sig["vrp"]}) is not None


class DeltaHedgedStraddle(VolSignalMixin, LibraryStrategy):
    NAME = "delta_hedged_straddle"
    STYLE = "short vol, delta-neutral"
    DESCRIPTION = ("Sell an ATM straddle and delta-hedge daily with the underlying, isolating "
                   "P&L to roughly 0.5 * gamma * S^2 * (implied var - realized var).")
    FEASIBILITY = ("Feasible with daily re-hedging. Desks hedge intraday; daily hedging adds path "
                   "noise (hedging error) but the expected P&L sign is the same.")
    PARAMS = {
        **VOL_PARAMS,
        "hedge_band": Param(0.05, 0.0, 0.5, description="Re-hedge band as a fraction of gross option delta"),
        "profit_take": Param(0.35, 0.1, 1.5, description="Close at this fraction of initial premium as profit"),
        "stop_loss": Param(1.0, 0.25, 4.0, description="Close when loss reaches this multiple of initial premium"),
    }

    def maybe_enter(self, data) -> bool:
        sig = self.sig
        if not sig.get("vrp") or sig["vrp"] < self.p.min_vrp or self.vol_spike():
            return False
        if (sig.get("iv_rank") or 0.0) < self.p.min_iv_rank:
            return False
        chain = self.chain()
        exp = self.pick_expiry(chain, self.p.target_dte, lo=self.p.exit_dte + 3)
        if exp is None:
            return False
        c, p = self.atm(chain, exp, True), self.atm(chain, exp, False)
        units = self.contracts_for(self.naked_risk(short_legs=1), undefined=True)
        return self.open_position(self.NAME, [(c, -1), (p, -1)], units, hedged=True,
                                  meta={"vrp": sig["vrp"]}) is not None
