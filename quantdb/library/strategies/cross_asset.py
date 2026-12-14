"""Multi-name and event volatility: dispersion and earnings vol."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import math

from .. import compat as C
from .. import signals as S
from ..base import LibraryStrategy, Position
from ..params import Param

# GUESS: rough top-of-SPY weights (late-2024 scale). Replace with real index
# weights for your test period; only the relative sizes matter.
DEFAULT_DISPERSION = "SPY,AAPL,MSFT,NVDA,AMZN,GOOGL,META"
DEFAULT_WEIGHTS = "1,0.07,0.065,0.06,0.04,0.04,0.025"


class Dispersion(LibraryStrategy):
    NAME = "dispersion"
    STYLE = "correlation, relative value"
    IN_SCOPE = False   # needs single stocks; the project universe is SPY and QQQ for now
    PREMIUM = "mixed"
    DESCRIPTION = ("Sell index straddles and buy component straddles, vega-weighted by index "
                   "weight, when implied correlation exceeds realized correlation by a margin. "
                   "Harvests the correlation risk premium (Driessen, Maenhout & Vilkov 2009).")
    FEASIBILITY = ("Feasible on DoltHub (it has the large single names), but only a handful of "
                   "components are practical, so the basket is a proxy for the index and leaves "
                   "basis risk. Desks trade hundreds of names and variance swaps; this does not.")
    PARAMS = {
        "symbol": Param(DEFAULT_DISPERSION, kind="str", tunable=False,
                        description="Index first, then components (comma separated)"),
        "weights": Param(DEFAULT_WEIGHTS, kind="str", tunable=False,
                         description="Index weight placeholder first, then component index weights"),
        "target_dte": Param(30, 14, 75, kind="int", step=1, description="Target days to expiry"),
        "corr_window": Param(42, 15, 126, kind="int", step=1, description="Realized correlation window (days)"),
        "min_spread": Param(0.15, 0.0, 0.5, description="Enter when implied minus realized correlation exceeds this"),
        "exit_spread": Param(0.03, -0.2, 0.2, description="Exit when the spread falls below this"),
        "max_positions": Param(1, 1, 3, kind="int", step=1, description="Concurrent dispersion books"),
        "exit_dte": Param(5, 0, 20, kind="int", step=1, description="Close when legs reach this DTE"),
        "profit_take": Param(0.3, 0.05, 1.5, description="Close at this fraction of gross premium"),
        "stop_loss": Param(0.3, 0.05, 1.5, description="Close at this loss as a fraction of gross premium"),
        "hedge_band": Param(0.10, 0.0, 0.5, description="Re-hedge band"),
    }

    def option_window(self):
        return (5, 90)

    def setup(self) -> None:
        w = [float(x) for x in str(self.p.weights).split(",")]
        syms = self.underlyings()
        self.index, self.comps = syms[0], syms[1:]
        self.w = dict(zip(self.comps, w[1:len(syms)]))
        self.spread_hist = S.RollingStat(252)
        self.sig: dict = {}
        self.groups: dict[int, list[Position]] = {}

    def signal_update(self, data) -> None:
        self.sig = {}
        ivs = {}
        for s in [self.index] + self.comps:
            chain = C.get_chain(data, s)
            spot = C.chain_underlying(chain, data, s) if chain is not None else None
            if not spot:
                return
            ivs[s] = S.constant_maturity(S.term_points(chain, spot, self.today), int(self.p.target_dte))
        if any(v is None for v in ivs.values()):
            return
        weights = [self.w[c] for c in self.comps]
        ic = S.implied_correlation(ivs[self.index], [ivs[c] for c in self.comps], weights)
        n = int(self.p.corr_window)
        rc = S.realized_correlation(self.hist[self.index].returns(n),
                                    [self.hist[c].returns(n) for c in self.comps], weights)
        if ic is None or rc is None:
            return
        self.sig = {"implied_corr": ic, "realized_corr": rc, "spread": ic - rc}
        for k, v in self.sig.items():
            self.plot("Signals", k, v)

    def maybe_enter(self, data) -> bool:
        if self.sig.get("spread") is None or self.sig["spread"] < self.p.min_spread:
            return False
        legs_by_sym = {}
        for s in [self.index] + self.comps:
            chain = C.get_chain(data, s)
            exp = self.pick_expiry(chain, self.p.target_dte, lo=self.p.exit_dte + 3)
            if exp is None:
                return False
            spot = C.chain_underlying(chain, data, s)
            c = self.by_strike(chain, exp, spot, True)
            p = self.by_strike(chain, exp, spot, False)
            if c is None or p is None:
                return False
            vega = sum(S.contract_greeks(q, spot, self.today)["vega"] for q in (c, p)) * C.MULTIPLIER
            legs_by_sym[s] = (c, p, vega, spot)
        idx_units = self.contracts_for(self.naked_risk(self.index), undefined=True)
        if idx_units <= 0:
            return False
        idx_vega = legs_by_sym[self.index][2] * idx_units
        wsum = sum(self.w.values())
        gid = None
        opened = []
        for s in [self.index] + self.comps:
            c, p, vega, _ = legs_by_sym[s]
            if s == self.index:
                units, side = idx_units, -1
            else:
                units = int(round(idx_vega * self.w[s] / wsum / vega)) if vega > 0 else 0
                side = 1
            if units <= 0:
                continue
            pos = self.open_position(self.NAME, [(c, side), (p, side)], units, hedged=True,
                                     underlying=s, meta={"spread": self.sig["spread"]})
            if pos:
                gid = gid or pos.id
                pos.meta["group"] = gid
                opened.append(pos)
        if gid:
            self.groups[gid] = opened
        return bool(opened)

    def _can_enter(self) -> bool:
        if len(self.groups) >= self.p.max_positions:
            return False
        return self.last_entry is None or (self.today - self.last_entry).days >= self.p.entry_every_days

    def _manage_exits(self, data) -> None:
        for gid, ps in list(self.groups.items()):
            live = [p for p in ps if p in self.book]
            if not live:
                del self.groups[gid]
                continue
            pnl = sum(p.pnl for p in live)
            gross = sum(abs(p.premium) for p in live)
            dte = min((p.min_expiry - self.today).days for p in live)
            reason = None
            if dte <= self.p.exit_dte:
                reason = "dte"
            elif pnl >= self.p.profit_take * gross:
                reason = "profit"
            elif pnl <= -self.p.stop_loss * gross:
                reason = "stop"
            elif self.sig.get("spread") is not None and self.sig["spread"] < self.p.exit_spread:
                reason = "spread_closed"
            if reason:
                for p in live:
                    self.close_position(p, reason)
                del self.groups[gid]


def parse_event_dates(spec: str) -> dict[str, list[dt.date]]:
    """'AAPL:2023-02-02,2023-05-04;MSFT:2023-01-24' or a path to a CSV with symbol,date."""
    out: dict[str, list[dt.date]] = {}
    if not spec:
        return out
    p = Path(spec)
    if p.suffix.lower() == ".csv" and p.exists():
        import csv
        with p.open() as f:
            for row in csv.DictReader(f):
                out.setdefault(row["symbol"].upper(), []).append(dt.date.fromisoformat(row["date"][:10]))
    else:
        for part in spec.split(";"):
            if ":" not in part:
                continue
            sym, ds = part.split(":", 1)
            out[sym.strip().upper()] = [dt.date.fromisoformat(d.strip()) for d in ds.split(",") if d.strip()]
    return {k: sorted(v) for k, v in out.items()}


class EarningsVol(LibraryStrategy):
    NAME = "earnings_vol"
    STYLE = "event vol"
    IN_SCOPE = False   # needs single stocks; the project universe is SPY and QQQ for now
    DESCRIPTION = ("Sell the front-expiry straddle or iron fly at the close before earnings and buy "
                   "it back at the next close, harvesting the post-event IV crush when the implied "
                   "move is rich versus history. Optionally buys the next expiry (calendar) to "
                   "keep only the crush.")
    FEASIBILITY = ("Feasible with EOD data if the event happens between two closes (true for "
                   "nearly all US earnings). You need the earnings dates: pass them, or use "
                   "'infer' mode, which guesses events from a front-month IV kink (a GUESS that "
                   "misses some events and fires on others). The implied move vs realized history "
                   "filter needs a few prior events per name.")
    PARAMS = {
        "symbol": Param("AAPL", kind="str", tunable=False, description="Tickers (comma separated)"),
        "event_dates": Param("", kind="str", tunable=False,
                             description="'SYM:YYYY-MM-DD,...;SYM2:...' or a CSV path (symbol,date); empty = infer"),
        "timing": Param("amc", kind="choice", choices=["amc", "bmo"], tunable=False,
                        description="Announcement after market close (enter on the event day) or before open (enter the day before)"),
        "structure": Param("straddle", kind="choice", choices=["straddle", "iron_fly", "calendar"],
                           description="Short straddle, short iron fly (defined risk), or short front / long back straddle"),
        "wing_pct": Param(0.06, 0.02, 0.20, description="Iron fly wing distance as a fraction of spot"),
        "min_ratio": Param(1.0, 0.5, 2.0, description="Enter only if implied move / average past realized move exceeds this"),
        "max_front_dte": Param(14, 3, 45, kind="int", step=1, description="Use the first expiry after the event if within this many days"),
        "infer_kink": Param(0.15, 0.03, 0.5, description="Infer mode: front ATM IV must exceed next expiry IV by this fraction"),
        "risk_per_trade": Param(0.01, 0.0025, 0.05, log_scale=True, description="Fraction of equity risked per event"),
        "max_positions": Param(5, 1, 20, kind="int", step=1, description="Concurrent event trades"),
        "entry_every_days": Param(0, 0, 5, kind="int", step=1, tunable=False, description="Allow back-to-back entries"),
        "exit_dte": Param(0, 0, 3, kind="int", step=1, tunable=False, description="Event trades exit on the day after"),
        "profit_take": Param(10.0, 0.1, 10.0, tunable=False, description="Disabled: exit is event-driven"),
        "stop_loss": Param(10.0, 0.5, 10.0, tunable=False, description="Disabled: exit is event-driven"),
    }

    def setup(self) -> None:
        self.events = parse_event_dates(self.p.event_dates)
        self.realized_moves: dict[str, list[float]] = {}
        self.pending_move: dict[str, tuple[dt.date, float]] = {}
        self.sig: dict = {}

    def _event_for(self, sym: str, chain, spot) -> dt.date | None:
        lead = 0 if self.p.timing == "amc" else 1
        target = self.today + dt.timedelta(days=lead)
        if self.events.get(sym):
            # tolerate weekends: event on the next trading day after `today`
            for d in self.events[sym]:
                if self.p.timing == "amc" and d == self.today:
                    return d
                if self.p.timing == "bmo" and self.today < d <= self.today + dt.timedelta(days=3):
                    return d
            return None
        if self.events:   # dates given for other names only
            return None
        # infer from a front-month kink
        pts = S.term_points(chain, spot, self.today, max_dte=90)
        if len(pts) >= 2 and pts[0][0] <= self.p.max_front_dte and pts[0][1] > pts[1][1] * (1 + self.p.infer_kink):
            return target
        return None

    def signal_update(self, data) -> None:
        # record the realized close-to-close move across each past event
        for sym, (d, close0) in list(self.pending_move.items()):
            if self.today > d:
                c1 = C.bar_close(data, sym)
                if c1:
                    self.realized_moves.setdefault(sym, []).append(abs(math.log(c1 / close0)))
                del self.pending_move[sym]

    def maybe_enter(self, data) -> bool:
        opened = False
        for sym in self.underlyings():
            if any(p.underlying == sym for p in self.book) or len(self.book) >= self.p.max_positions:
                continue
            chain = C.get_chain(data, sym)
            spot = C.chain_underlying(chain, data, sym) if chain is not None else None
            if not spot:
                continue
            ev = self._event_for(sym, chain, spot)
            if ev is None:
                continue
            exps = [e for e in C.chain_expiries(chain) if e >= ev and (e - self.today).days <= self.p.max_front_dte]
            if not exps:
                continue
            fe = exps[0]
            c, p = self.by_strike(chain, fe, spot, True), self.by_strike(chain, fe, spot, False)
            if c is None or p is None:
                continue
            implied_move = (C.c_mid(c) + C.c_mid(p)) / spot   # straddle ~ 1.25x E|move|; kept simple
            past = self.realized_moves.get(sym, [])
            ratio = implied_move / (sum(past) / len(past) * 1.25) if len(past) >= 2 else None
            self.pending_move[sym] = (ev, spot)
            if ratio is not None and ratio < self.p.min_ratio:
                continue
            legs = [(c, -1), (p, -1)]
            ml = None
            if self.p.structure == "iron_fly":
                wc = self.by_strike(chain, fe, spot * (1 + self.p.wing_pct), True)
                wp = self.by_strike(chain, fe, spot * (1 - self.p.wing_pct), False)
                if wc is None or wp is None:
                    continue
                legs += [(wc, 1), (wp, 1)]
                credit = sum(-n * C.c_mid(q) for q, n in legs)
                width = max(C.c_strike(wc) - C.c_strike(c), C.c_strike(p) - C.c_strike(wp))
                ml = (width - credit) * C.MULTIPLIER
                units = self.contracts_for(ml) if ml > 0 else 0
            elif self.p.structure == "calendar":
                later = [e for e in C.chain_expiries(chain) if (e - fe).days >= 20]
                if not later:
                    continue
                be = later[0]
                bc, bp = self.by_strike(chain, be, spot, True), self.by_strike(chain, be, spot, False)
                if bc is None or bp is None:
                    continue
                legs += [(bc, 1), (bp, 1)]
                units = self.contracts_for(self.naked_risk(sym) * 0.5, undefined=True)
            else:
                units = self.contracts_for(self.naked_risk(sym), undefined=True)
            pos = self.open_position(self.NAME, legs, units, hedged=False, underlying=sym,
                                     max_loss_per_unit=ml, meta={"event": ev, "implied_move": implied_move})
            opened = opened or pos is not None
        return opened

    def should_exit(self, pos: Position) -> str | None:
        ev = pos.meta.get("event")
        if ev is not None and self.today > ev:
            return "post_event"
        return None
