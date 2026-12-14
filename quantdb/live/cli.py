"""`python -m quantdb live ...` commands.

    login                 one-time browser login (repeat every 7 days; Schwab's rule)
    status                mode, login state, kill switch, limits
    accounts              linked accounts (numbers masked)
    positions             option positions with marks and P&L
    orders                working orders (live mode)
    quote SYMBOL...       quotes for OCC option symbols or tickers
    buy OCC QTY PRICE     buy to open at a limit price
    sell OCC QTY PRICE    sell to close at a limit price
    close OCC [PRICE]     close a whole position (marketable limit by default)
    autoclose             close anything inside the expiry window now
    watch                 loop: auto-close before expiry, take-profit/stop-loss, daily loss kill
    kill [--flatten]      engage kill switch, cancel working orders, optionally close everything
    unkill                release the kill switch
    fees                  compare broker fees for a round trip
"""
from __future__ import annotations

import argparse
import json

from .config import LiveConfig
from .fees import BROKER_FEES
from .orders import PositionEffect, single
from .safety import RiskViolation


def add_parser(sub) -> None:
    lv = sub.add_parser("live", help="live trading through the Schwab API (dry-run by default)")
    ls = lv.add_subparsers(dest="live_cmd", required=True)
    ls.add_parser("login")
    ls.add_parser("status")
    ls.add_parser("accounts")
    ls.add_parser("positions")
    ls.add_parser("orders")
    q = ls.add_parser("quote")
    q.add_argument("symbols", nargs="+")
    for name in ("buy", "sell"):
        p = ls.add_parser(name)
        p.add_argument("symbol", help="OCC symbol, e.g. 'SPY   250117C00500000' (quote it) or SPY250117C00500000")
        p.add_argument("quantity", type=int)
        p.add_argument("price", type=float, help="limit price per share, e.g. 1.25 = $125/contract")
        p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    c = ls.add_parser("close")
    c.add_argument("symbol")
    c.add_argument("price", type=float, nargs="?")
    c.add_argument("--yes", action="store_true")
    ls.add_parser("autoclose")
    w = ls.add_parser("watch")
    w.add_argument("--interval", type=float, default=30)
    w.add_argument("--take-profit", type=float, help="e.g. 0.5 = close at +50%% on premium")
    w.add_argument("--stop-loss", type=float, help="e.g. 0.5 = close at -50%% on premium")
    k = ls.add_parser("kill")
    k.add_argument("--reason", default="manual")
    k.add_argument("--flatten", action="store_true")
    ls.add_parser("unkill")
    f = ls.add_parser("fees")
    f.add_argument("--premium", type=float, default=1.0)
    f.add_argument("--contracts", type=int, default=1)


def _occ(s: str) -> str:
    s = s.strip().upper()
    if " " in s or len(s) < 16:
        return s
    root = s[:-15]
    return f"{root:<6}{s[-15:]}"


def _confirm(trader, text: str, yes: bool) -> bool:
    if not trader.config.is_live or yes:
        return True
    return input(f"LIVE ORDER to Schwab: {text}\nType YES to send: ").strip() == "YES"


def run(a) -> None:
    from .trader import LiveTrader
    cfg = LiveConfig.from_env()
    t = LiveTrader(cfg)
    print(f"[mode: {t.mode}]" + ("" if cfg.is_live else " nothing is sent to Schwab"))
    cmd = a.live_cmd
    if cmd == "login":
        from .auth import SchwabAuth, TokenStore
        cfg.require_credentials()
        auth = SchwabAuth(cfg.app_key, cfg.app_secret, cfg.callback_url, TokenStore(cfg.token_path))
        print("1. Open this URL, sign in to Schwab and approve:\n\n   " + auth.authorization_url() + "\n")
        print("2. The browser then goes to your callback URL and may show an error page. That's fine.")
        url = input("3. Paste the full address from the browser here: ")
        auth.complete_login(url)
        print(f"Logged in. Tokens saved to {cfg.token_path}. Log in again within 7 days.")
    elif cmd == "status":
        st = {"mode": t.mode, "kill_switch": t.kill_switch.reason() if t.kill_switch.engaged else False,
              "limits": cfg.limits.__dict__}
        if cfg.app_key and cfg.app_secret:
            from .auth import SchwabAuth, TokenStore
            st["login"] = SchwabAuth(cfg.app_key, cfg.app_secret, cfg.callback_url, TokenStore(cfg.token_path)).status()
        else:
            st["login"] = "SCHWAB_APP_KEY / SCHWAB_APP_SECRET not set"
        print(json.dumps(st, indent=2))
    elif cmd == "accounts":
        for acct in t.client.account_numbers():
            print("..." + acct["accountNumber"][-4:])
    elif cmd == "positions":
        rows = t.positions()
        for p in rows:
            u = "" if p.unrealized is None else f"  P&L {p.unrealized:+,.2f} ({p.pnl_pct:+.0%})"
            print(f"{p.quantity:+4d}  {p.contract}  avg {p.avg_price:.2f}  mark {p.mark if p.mark is not None else '-'}{u}")
        if not rows:
            print("no option positions")
    elif cmd == "orders":
        for o in t.open_orders():
            print(o.get("orderId"), o.get("status"), o.get("orderType"), o.get("price"),
                  [(lg.get("instruction"), lg.get("quantity"), lg.get("instrument", {}).get("symbol")) for lg in o.get("orderLegCollection", [])])
    elif cmd == "quote":
        from .orders import parse_occ
        syms = [_occ(s) for s in a.symbols]
        print(json.dumps(t.client.quotes(syms), indent=2)[:4000])
    elif cmd in ("buy", "sell"):
        qty = a.quantity if cmd == "buy" else -a.quantity
        effect = PositionEffect.OPEN if cmd == "buy" else PositionEffect.CLOSE
        order = single(_occ(a.symbol), qty, a.price, effect)
        if not _confirm(t, order.describe(), a.yes):
            print("not sent")
            return
        _place(t, order)
    elif cmd == "close":
        from .orders import parse_occ
        c = parse_occ(_occ(a.symbol))
        pos = next((p for p in t.positions() if p.contract == c), None)
        if pos is None:
            print("no position in", c)
            return
        order = t.close_order_for(pos)
        if a.price is not None:
            order.limit_price = abs(a.price) * (-1 if pos.quantity > 0 else 1)
        if not _confirm(t, order.describe(), a.yes):
            print("not sent")
            return
        _place(t, order)
    elif cmd == "autoclose":
        for r in t.auto_close_expiring() or [{"status": "nothing inside the expiry window"}]:
            print(r.get("status"), r.get("order", ""), r.get("reasons", ""))
    elif cmd == "watch":
        print("watching; Ctrl-C to stop")
        try:
            t.watch(a.interval, a.take_profit, a.stop_loss)
        except KeyboardInterrupt:
            print("stopped")
    elif cmd == "kill":
        print(json.dumps(t.kill(a.reason, a.flatten), indent=2, default=str))
    elif cmd == "unkill":
        t.kill_switch.release()
        print("kill switch released")
    elif cmd == "fees":
        print(f"Round trip (buy to open, sell to close), {a.contracts} contract(s) at ${a.premium:.2f}:")
        for key, b in sorted(BROKER_FEES.items(), key=lambda kv: kv[1].round_trip_per_contract(a.premium, a.contracts)):
            rt = b.round_trip_per_contract(a.premium, a.contracts)
            api = "" if b.official_api else "  (no official API)"
            print(f"  {b.name:<36} ${rt:5.2f}/contract{api}  {b.note}")


def _place(t, order) -> None:
    try:
        r = t.place(order, preview=True)
        print(r["status"], order.describe(), f"est. fees ${r['est_fees']:.2f}", r.get("order_id", ""))
    except RiskViolation as e:
        print("BLOCKED by safety layer:")
        for reason in e.reasons:
            print("  -", reason)
