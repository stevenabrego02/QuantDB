"""LiveTrader: place, track and close option positions on Schwab with the safety layer in front.

Two modes:
* dry_run (default): every order passes the same risk checks and is written to the journal, then
  "fills" at its limit price in a local paper book (~/.quantdb/paper_book.json). Nothing is sent to
  Schwab. If Schwab credentials are set, real quotes are still read (read-only) for pricing.
* live: orders go to Schwab. Requires QUANTDB_LIVE_MODE=live and QUANTDB_LIVE_CONFIRM=I_ACCEPT_REAL_ORDERS.

Steven buys and sells contracts and never exercises, so ``auto_close_expiring`` closes every
option ``auto_close_days_before_expiry`` days before expiry (and on expiry day after
``auto_close_after_time`` ET at the latest), with marketable limit orders.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from ..instruments import OptionContract
from .config import LiveConfig
from .fees import estimate_fees
from .orders import LiveLeg, LiveOrder, PositionEffect, build_order_json, parse_occ
from .safety import KillSwitch, RiskContext, RiskManager, RiskViolation

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # Windows without the tzdata package: GUESS fixed EST offset, ignores DST
    ET = timezone(timedelta(hours=-5))

OPEN_STATUSES = {"AWAITING_PARENT_ORDER", "AWAITING_CONDITION", "AWAITING_STOP_CONDITION", "AWAITING_MANUAL_REVIEW",
                 "ACCEPTED", "AWAITING_UR_OUT", "PENDING_ACTIVATION", "QUEUED", "WORKING", "NEW",
                 "AWAITING_RELEASE_TIME", "PENDING_ACKNOWLEDGEMENT", "PENDING_CANCEL", "PENDING_REPLACE"}


@dataclass
class Position:
    contract: OptionContract
    quantity: int              # signed contracts
    avg_price: float           # per share
    mark: float | None = None  # per share

    @property
    def unrealized(self) -> float | None:
        return None if self.mark is None else (self.mark - self.avg_price) * self.quantity * self.contract.multiplier

    @property
    def pnl_pct(self) -> float | None:
        if self.mark is None or not self.avg_price:
            return None
        return (self.mark - self.avg_price) / self.avg_price * (1 if self.quantity > 0 else -1)

    def to_dict(self) -> dict:
        return {"symbol": self.contract.symbol, "contract": str(self.contract), "quantity": self.quantity,
                "avg_price": self.avg_price, "mark": self.mark, "unrealized": self.unrealized,
                "expiry": self.contract.expiry.isoformat()}


class PaperBook:
    """Local positions for dry-run mode."""

    def __init__(self, path: Path):
        self.path = Path(path)
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.positions: dict[str, dict] = data.get("positions", {})
        self.realized: dict[str, float] = data.get("realized", {})  # ISO date -> $

    def apply(self, order: LiveOrder, price_per_leg: dict, fees: float, today: date) -> None:
        realized = -fees
        for contract, qty in order.leg_quantities():
            px = price_per_leg[contract]
            p = self.positions.get(contract.symbol, {"qty": 0, "avg": 0.0})
            old = p["qty"]
            if old == 0 or (old > 0) == (qty > 0):
                p["avg"] = (p["avg"] * abs(old) + px * abs(qty)) / (abs(old) + abs(qty))
            else:
                closed = min(abs(qty), abs(old))
                realized += (px - p["avg"]) * closed * (1 if old > 0 else -1) * contract.multiplier
                if abs(qty) > abs(old):
                    p["avg"] = px
            p["qty"] = old + qty
            if p["qty"] == 0:
                self.positions.pop(contract.symbol, None)
            else:
                self.positions[contract.symbol] = p
        key = today.isoformat()
        self.realized[key] = round(self.realized.get(key, 0.0) + realized, 2)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"positions": self.positions, "realized": self.realized}, indent=2))


class LiveTrader:
    def __init__(self, config: LiveConfig | None = None, client=None, now=None):
        self.config = config or LiveConfig.from_env()
        self.kill_switch = KillSwitch(self.config.kill_switch_path)
        self.risk = RiskManager(self.config.limits, self.kill_switch)
        self._client = client
        self._account_hash: str | None = None
        self._now = now or (lambda: datetime.now(ET))
        self.paper = PaperBook(self.config.journal_path.parent / "paper_book.json")

    # ---- connection ------------------------------------------------------------------------
    @property
    def mode(self) -> str:
        return "live" if self.config.is_live else "dry_run"

    @property
    def client(self):
        if self._client is None:
            from .auth import SchwabAuth, TokenStore
            from .client import SchwabClient
            self.config.require_credentials()
            auth = SchwabAuth(self.config.app_key, self.config.app_secret, self.config.callback_url,
                              TokenStore(self.config.token_path))
            self._client = SchwabClient(auth)
        return self._client

    @property
    def has_client(self) -> bool:
        return self._client is not None or bool(self.config.app_key and self.config.app_secret
                                                and Path(self.config.token_path).exists())

    @property
    def account_hash(self) -> str:
        if self._account_hash is None:
            self._account_hash = self.client.account_hash(self.config.account_number)
        return self._account_hash

    # ---- state -----------------------------------------------------------------------------
    def quotes(self, contracts) -> dict:
        """OptionContract -> (bid, ask, mark). Empty when offline."""
        contracts = list(contracts)
        if not contracts or not self.has_client:
            return {}
        raw = self.client.quotes([c.symbol for c in contracts])
        out = {}
        for c in contracts:
            q = (raw.get(c.symbol) or {}).get("quote") or {}
            bid, ask = q.get("bidPrice"), q.get("askPrice")
            mark = q.get("mark") or ((bid + ask) / 2 if bid is not None and ask is not None else None)
            out[c] = (bid, ask, mark)
        return out

    def positions(self, with_quotes: bool = True) -> list[Position]:
        if self.config.is_live:
            acct = self.client.get_account(self.account_hash, positions=True).get("securitiesAccount", {})
            out = []
            for p in acct.get("positions", []):
                inst = p.get("instrument", {})
                if inst.get("assetType") != "OPTION":
                    continue
                qty = int(round(p.get("longQuantity", 0) - p.get("shortQuantity", 0)))
                if qty == 0:
                    continue
                c = parse_occ(inst["symbol"])
                mv = p.get("marketValue")
                mark = abs(mv) / (abs(qty) * c.multiplier) if mv is not None else None
                out.append(Position(c, qty, float(p.get("averagePrice", 0.0)), mark))
        else:
            out = [Position(parse_occ(s), p["qty"], p["avg"]) for s, p in self.paper.positions.items()]
        if with_quotes and out:
            try:
                q = self.quotes([p.contract for p in out])
                for pos in out:
                    mark = q.get(pos.contract, (None, None, None))[2]
                    if mark is not None:
                        pos.mark = mark
            except Exception:  # quotes are best-effort; positions still matter more
                pass
        return out

    def open_orders(self) -> list[dict]:
        if not self.config.is_live:
            return []
        return [o for o in self.client.get_orders(self.account_hash) if o.get("status") in OPEN_STATUSES]

    def daily_pnl(self, positions: list[Position] | None = None) -> float:
        """Live: liquidation value now minus at the start of the day (GUESS: Schwab's initialBalances
        are start-of-day; deposits/withdrawals today would distort this). Dry run: paper realized
        today plus unrealized on paper positions."""
        if self.config.is_live:
            acct = self.client.get_account(self.account_hash, positions=False).get("securitiesAccount", {})
            start = acct.get("initialBalances", {}).get("liquidationValue")
            now = acct.get("currentBalances", {}).get("liquidationValue")
            return float(now - start) if start is not None and now is not None else 0.0
        positions = self.positions() if positions is None else positions
        return self.paper.realized.get(self._now().date().isoformat(), 0.0) + sum(p.unrealized or 0.0 for p in positions)

    # ---- orders ----------------------------------------------------------------------------
    def place(self, order: LiveOrder, flatten: bool = False, preview: bool = False) -> dict:
        positions = self.positions(with_quotes=False)
        held = {p.contract: p.quantity for p in positions}
        quotes = {}
        try:
            quotes = self.quotes([lg.contract for lg in order.legs])
        except Exception:
            pass
        fees = estimate_fees(order, "schwab", {c: q[2] for c, q in quotes.items() if q[2]})
        ctx = RiskContext(positions=held, quotes={c: (q[0], q[1]) for c, q in quotes.items()},
                          daily_pnl=self.daily_pnl(self.positions()) if any(lg.effect == PositionEffect.OPEN for lg in order.legs) else 0.0,
                          premium_at_risk=sum(p.avg_price * p.quantity * p.contract.multiplier for p in positions if p.quantity > 0),
                          est_fees=fees)
        body = build_order_json(order)
        reasons = self.risk.check(order, ctx, flatten=flatten)
        record = {"time": self._now().isoformat(timespec="seconds"), "mode": self.mode, "order": order.describe(),
                  "tag": order.tag, "schwab_json": body, "est_fees": fees}
        if reasons:
            self._journal({**record, "status": "BLOCKED", "reasons": reasons})
            raise RiskViolation(reasons)
        if preview and self.config.is_live:
            try:
                record["preview"] = self.client.preview_order(self.account_hash, body)
            except Exception as e:
                record["preview_error"] = str(e)
        if self.config.is_live:
            order_id = self.client.place_order(self.account_hash, body)
            self.risk.record_sent()
            record.update(status="SENT", order_id=order_id)
        else:
            px = self._paper_prices(order, quotes)
            self.paper.apply(order, px, fees, self._now().date())
            self.risk.record_sent()
            record.update(status="DRY_RUN_FILLED", fill_prices={c.symbol: p for c, p in px.items()})
        self._journal(record)
        return record

    def _paper_prices(self, order: LiveOrder, quotes: dict) -> dict:
        """GUESS: dry-run fills at the order's limit, split across legs by their mid (or evenly)."""
        mids = {lg.contract: (quotes.get(lg.contract) or (None, None, None))[2] for lg in order.legs}
        if len(order.legs) == 1:
            c = order.legs[0].contract
            return {c: abs(order.limit_price) if order.limit_price is not None else (mids[c] or 0.0)}
        if order.limit_price is None or not all(mids.values()):
            if all(mids.values()):
                return mids
            raise ValueError("dry-run can't price this combo: give a limit price and connect quotes")
        net_mid = sum(m * lg.quantity for lg, m in zip(order.legs, mids.values()))
        adj = (order.limit_price - net_mid) / sum(abs(lg.quantity) for lg in order.legs)
        return {lg.contract: max(m + adj * (1 if lg.quantity > 0 else -1), 0.0) for lg, m in zip(order.legs, mids.values())}

    def cancel_all(self) -> list[str]:
        ids = [str(o.get("orderId")) for o in self.open_orders()]
        for oid in ids:
            self.client.cancel_order(self.account_hash, oid)
        if ids:
            self._journal({"time": self._now().isoformat(timespec="seconds"), "mode": self.mode,
                           "status": "CANCELLED", "order_ids": ids})
        return ids

    def close_order_for(self, pos: Position, aggressive: bool = True) -> LiveOrder:
        """Closing order for one position. Price: bid for sells / ask for buys when aggressive
        (marketable limit), else mid; falls back to the mark, then the average price."""
        q = {}
        try:
            q = self.quotes([pos.contract])
        except Exception:
            pass
        bid, ask, mark = q.get(pos.contract, (None, None, None))
        selling = pos.quantity > 0
        if aggressive and (bid if selling else ask):
            price = bid if selling else ask
        else:
            price = mark or pos.mark or pos.avg_price
        if selling and price <= 0:
            price = 0.01  # GUESS: worthless long; still sell so it isn't held into expiry
        signed = round(price, 2) * (-1 if selling else 1)
        return LiveOrder([LiveLeg(pos.contract, -1 if selling else 1, PositionEffect.CLOSE)],
                         abs(pos.quantity), signed, tag="close")

    def close(self, contract: OptionContract | str, limit_price: float | None = None, flatten: bool = False) -> dict:
        if isinstance(contract, str):
            contract = parse_occ(contract)
        pos = next((p for p in self.positions() if p.contract == contract), None)
        if pos is None:
            raise ValueError(f"no open position in {contract}")
        order = self.close_order_for(pos)
        if limit_price is not None:
            order.limit_price = abs(limit_price) * (-1 if pos.quantity > 0 else 1)
        return self.place(order, flatten=flatten)

    def flatten(self, reason: str = "flatten") -> list[dict]:
        """Cancel working orders and close every option position (allowed even with the kill switch on)."""
        out = []
        if self.config.is_live:
            self.cancel_all()
        for pos in self.positions():
            order = self.close_order_for(pos)
            order.tag = reason
            try:
                out.append(self.place(order, flatten=True))
            except RiskViolation as e:
                out.append({"order": order.describe(), "status": "BLOCKED", "reasons": e.reasons})
        return out

    def kill(self, reason: str = "manual", flatten: bool = False) -> dict:
        self.kill_switch.engage(reason)
        cancelled = self.cancel_all() if self.config.is_live else []
        closed = self.flatten(f"kill: {reason}") if flatten else []
        return {"kill_switch": True, "cancelled": cancelled, "closed": closed}

    # ---- automation ------------------------------------------------------------------------
    def expiring(self, positions: list[Position] | None = None) -> list[Position]:
        now = self._now()
        L = self.config.limits
        hh, mm = map(int, L.auto_close_after_time.split(":"))
        cutoff = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        out = []
        for p in positions if positions is not None else self.positions():
            dte = (p.contract.expiry - now.date()).days
            if dte < L.auto_close_days_before_expiry or (dte <= L.auto_close_days_before_expiry and now >= cutoff):
                out.append(p)
        return out

    def auto_close_expiring(self) -> list[dict]:
        """Close positions inside the expiry window so nothing is ever exercised or assigned.
        GUESS: the window opens at auto_close_after_time ET on the day that is
        auto_close_days_before_expiry before expiry (default: 15:30 ET the day before)."""
        out = []
        for pos in self.expiring():
            order = self.close_order_for(pos)
            order.tag = "auto-close before expiry"
            try:
                out.append(self.place(order, flatten=True))
            except RiskViolation as e:
                out.append({"order": order.describe(), "status": "BLOCKED", "reasons": e.reasons})
        return out

    def check_exits(self, take_profit_pct: float | None = None, stop_loss_pct: float | None = None) -> list[dict]:
        """Close positions whose P&L % on premium crossed a target, e.g. take_profit_pct=0.5 sells a
        long call bought at 2.00 once its mark is 3.00."""
        out = []
        for pos in self.positions():
            pct = pos.pnl_pct
            if pct is None:
                continue
            hit = (take_profit_pct is not None and pct >= take_profit_pct) or \
                  (stop_loss_pct is not None and pct <= -abs(stop_loss_pct))
            if hit:
                order = self.close_order_for(pos)
                order.tag = f"exit at {pct:+.0%}"
                try:
                    out.append(self.place(order))
                except RiskViolation as e:
                    out.append({"order": order.describe(), "status": "BLOCKED", "reasons": e.reasons})
        return out

    def watch(self, interval: float = 30.0, take_profit_pct: float | None = None, stop_loss_pct: float | None = None,
              iterations: int | None = None, log=print) -> None:
        """Loop during market hours: auto-close near expiry, apply exits, trip the kill switch (and
        cancel working orders) when the daily loss limit is hit. Ctrl-C to stop."""
        i = 0
        while iterations is None or i < iterations:
            i += 1
            try:
                for r in self.auto_close_expiring():
                    log(f"[auto-close] {r.get('status')}: {r.get('order')}")
                if take_profit_pct or stop_loss_pct:
                    for r in self.check_exits(take_profit_pct, stop_loss_pct):
                        log(f"[exit] {r.get('status')}: {r.get('order')}")
                pnl = self.daily_pnl()
                if pnl <= -self.config.limits.daily_loss_limit and not self.kill_switch.engaged:
                    self.kill(f"daily loss {pnl:,.2f}")
                    log(f"[kill] daily loss limit hit ({pnl:,.2f}); new orders blocked")
            except Exception as e:  # keep watching; a transient API error shouldn't stop auto-close
                log(f"[watch] error: {e}")
            if iterations is None or i < iterations:
                time.sleep(interval)

    # ---- journal ---------------------------------------------------------------------------
    def _journal(self, record: dict) -> None:
        p = Path(self.config.journal_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
