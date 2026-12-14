"""Offline tests for the live trading module: a fake Schwab transport, no network, no real orders."""
import json
from datetime import date, datetime, timedelta

import pytest

from quantdb import OptionContract, OptionRight, OptionStrategies, OptionStrategy, Leg
from quantdb.live import (BROKER_FEES, LiveConfig, LiveTrader, PositionEffect, RiskViolation, SchwabAuth,
                          SchwabClient, TokenStore, build_order_json, estimate_fees, from_strategy, parse_occ)
from quantdb.live.config import LIVE_CONFIRM_PHRASE
from quantdb.live.http import Response
from quantdb.live.orders import single
from quantdb.live.trader import ET

EXP = date(2027, 1, 15)
C500 = OptionContract("SPY", EXP, 500.0, OptionRight.CALL)
C505 = OptionContract("SPY", EXP, 505.0, OptionRight.CALL)
P480 = OptionContract("SPY", EXP, 480.0, OptionRight.PUT)
P475 = OptionContract("SPY", EXP, 475.0, OptionRight.PUT)


class FakeSchwab:
    """Records requests and answers like Schwab does."""

    def __init__(self, quotes=None, positions=None, balances=(100_000.0, 100_000.0)):
        self.calls, self.quote_map, self.pos, self.balances = [], quotes or {}, positions or [], balances
        self.next_id = 1000

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, headers, body))
        if url.endswith("/v1/oauth/token"):
            return Response(200, {}, json.dumps({"access_token": "AT", "refresh_token": "RT", "expires_in": 1800}).encode())
        if "/accounts/accountNumbers" in url:
            return Response(200, {}, json.dumps([{"accountNumber": "12345678", "hashValue": "HASH"}]).encode())
        if "/marketdata/v1/quotes" in url:
            return Response(200, {}, json.dumps({s: {"quote": {"bidPrice": b, "askPrice": a, "mark": (a + b) / 2}}
                                                 for s, (b, a) in self.quote_map.items()}).encode())
        if method == "POST" and url.endswith("/orders"):
            self.next_id += 1
            return Response(201, {"Location": f"https://api.schwabapi.com/trader/v1/accounts/HASH/orders/{self.next_id}"})
        if method == "GET" and "/orders" in url:
            return Response(200, {}, json.dumps([{"orderId": 77, "status": "WORKING"}, {"orderId": 78, "status": "FILLED"}]).encode())
        if method == "DELETE":
            return Response(200)
        if "/accounts/HASH" in url:
            return Response(200, {}, json.dumps({"securitiesAccount": {
                "positions": self.pos, "initialBalances": {"liquidationValue": self.balances[0]},
                "currentBalances": {"liquidationValue": self.balances[1]}}}).encode())
        return Response(404, {}, b"not found")

    def sent_orders(self):
        return [json.loads(b) for m, u, h, b in self.calls if m == "POST" and u.endswith("/orders")]


def make(tmp_path, live=False, fake=None, now=None, **limits):
    env = {"QUANTDB_HOME": str(tmp_path), "SCHWAB_APP_KEY": "k", "SCHWAB_APP_SECRET": "s"}
    if live:
        env.update(QUANTDB_LIVE_MODE="live", QUANTDB_LIVE_CONFIRM=LIVE_CONFIRM_PHRASE)
    cfg = LiveConfig.from_env(env)
    for k, v in limits.items():
        setattr(cfg.limits, k, v)
    fake = fake or FakeSchwab()
    store = TokenStore(cfg.token_path)
    store.save({"access_token": "AT", "refresh_token": "RT", "expires_at": 4e9, "refresh_issued_at": 4e9 - 3600})
    auth = SchwabAuth("k", "s", cfg.callback_url, store, transport=fake, clock=lambda: 4e9 - 1000)
    client = SchwabClient(auth, transport=fake)
    now = now or datetime(2027, 1, 4, 11, 0, tzinfo=ET)
    return LiveTrader(cfg, client=client, now=lambda: now), fake


# ---- config / mode -----------------------------------------------------------------------------
def test_dry_run_is_default_and_live_needs_both_switches():
    assert not LiveConfig.from_env({}).is_live
    assert not LiveConfig.from_env({"QUANTDB_LIVE_MODE": "live"}).is_live
    assert LiveConfig.from_env({"QUANTDB_LIVE_MODE": "live", "QUANTDB_LIVE_CONFIRM": LIVE_CONFIRM_PHRASE}).is_live


def test_config_file_rejects_secrets(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"app_secret": "x"}))
    with pytest.raises(ValueError):
        LiveConfig.from_env({"QUANTDB_LIVE_CONFIG": str(p)})
    p.write_text(json.dumps({"limits": {"daily_loss_limit": 200}}))
    assert LiveConfig.from_env({"QUANTDB_LIVE_CONFIG": str(p)}).limits.daily_loss_limit == 200


# ---- auth --------------------------------------------------------------------------------------
def test_login_and_refresh(tmp_path):
    fake = FakeSchwab()
    t = [1000.0]
    auth = SchwabAuth("key", "secret", "https://127.0.0.1:8182", TokenStore(tmp_path / "tok.json"), fake, clock=lambda: t[0])
    url = auth.authorization_url(state="xyz")
    assert url.startswith("https://api.schwabapi.com/v1/oauth/authorize?") and "client_id=key" in url
    auth.complete_login("https://127.0.0.1:8182/?code=ABC%40&session=1&state=xyz")
    form = fake.calls[-1][3].decode()
    assert "grant_type=authorization_code" in form and "code=ABC%40" in form
    assert fake.calls[-1][2]["Authorization"].startswith("Basic ")
    assert auth.access_token() == "AT"
    t[0] += 1790  # access token about to expire -> refresh
    assert auth.access_token() == "AT" and "grant_type=refresh_token" in fake.calls[-1][3].decode()
    assert TokenStore(tmp_path / "tok.json").load()["refresh_issued_at"] == 1000.0  # 7-day clock kept
    t[0] += 7 * 24 * 3600
    with pytest.raises(Exception, match="7 days"):
        auth.access_token()


# ---- order JSON --------------------------------------------------------------------------------
def test_occ_round_trip():
    assert C500.symbol == "SPY   270115C00500000"
    assert parse_occ(C500.symbol) == C500
    assert parse_occ("SPY270115C00500000") == C500


def test_single_leg_json():
    body = build_order_json(single(C500, 2, 1.35))
    assert body["orderType"] == "LIMIT" and body["price"] == "1.35" and body["orderStrategyType"] == "SINGLE"
    leg = body["orderLegCollection"][0]
    assert leg == {"instruction": "BUY_TO_OPEN", "quantity": 2, "instrument": {"symbol": C500.symbol, "assetType": "OPTION"}}
    assert "complexOrderStrategyType" not in body
    body = build_order_json(single(C500, -2, 2.10, PositionEffect.CLOSE))
    assert body["orderLegCollection"][0]["instruction"] == "SELL_TO_CLOSE" and body["price"] == "2.10"


def test_vertical_and_iron_condor_json():
    vert = from_strategy(OptionStrategy("bull call", [Leg(C500, 1), Leg(C505, -1)]), 3, 2.05)
    body = build_order_json(vert)
    assert body["orderType"] == "NET_DEBIT" and body["price"] == "2.05" and body["complexOrderStrategyType"] == "VERTICAL"
    assert [l["instruction"] for l in body["orderLegCollection"]] == ["BUY_TO_OPEN", "SELL_TO_OPEN"]
    assert all(l["quantity"] == 3 for l in body["orderLegCollection"])
    ic = from_strategy(OptionStrategy("ic", [Leg(P475, 1), Leg(P480, -1), Leg(C500, -1), Leg(C505, 1)]), 1, -1.40)
    body = build_order_json(ic)
    assert body["orderType"] == "NET_CREDIT" and body["price"] == "1.40" and body["complexOrderStrategyType"] == "IRON_CONDOR"


# ---- fees --------------------------------------------------------------------------------------
def test_fees():
    s = BROKER_FEES["schwab"]
    assert s.leg_fee(1, 1.0, True, True) == pytest.approx(0.68)
    assert s.leg_fee(1, 0.05, False, True) == pytest.approx(0.03)  # buy-to-close <= $0.05 waived
    tt = BROKER_FEES["tastytrade"]
    assert tt.leg_fee(20, 1.0, True, True) == pytest.approx(10 + 20 * 0.13)  # $10 cap + clearing/reg
    assert tt.leg_fee(1, 1.0, False, False) == pytest.approx(0.13)  # free to close
    assert estimate_fees(single(C500, 2, 1.0)) == pytest.approx(1.36)
    assert BROKER_FEES["schwab"].to_commission_model().per_contract == pytest.approx(0.68)


# ---- safety ------------------------------------------------------------------------------------
def test_dry_run_never_posts_orders(tmp_path):
    t, fake = make(tmp_path)
    r = t.place(single(C500, 1, 1.50))
    assert r["status"] == "DRY_RUN_FILLED" and fake.sent_orders() == []
    pos = t.positions(with_quotes=False)
    assert len(pos) == 1 and pos[0].quantity == 1 and pos[0].avg_price == 1.50
    r = t.place(single(C500, -1, 2.00, PositionEffect.CLOSE))
    assert t.positions(with_quotes=False) == []
    assert t.paper.realized["2027-01-04"] == pytest.approx(50 - 1.36)
    lines = (tmp_path / "live_journal.jsonl").read_text().splitlines()
    assert len(lines) == 2 and all(json.loads(l)["mode"] == "dry_run" for l in lines)


def test_live_posts_order(tmp_path):
    t, fake = make(tmp_path, live=True)
    r = t.place(single(C500, 1, 1.50))
    assert r["status"] == "SENT" and r["order_id"] == "1001"
    assert fake.sent_orders()[0]["orderLegCollection"][0]["instruction"] == "BUY_TO_OPEN"
    assert fake.calls[-1][2]["Authorization"] == "Bearer AT"


@pytest.mark.parametrize("order,limits,match", [
    (single(C500, 6, 1.0), {}, "max_contracts_per_order"),
    (single(C500, 1, None), {}, "market orders are disabled"),
    (single(C500, 5, 5.0), {}, "max_order_cost"),
    (single(C500, -1, 1.0), {}, "uncovered"),
    (single(C500, -1, 1.0, PositionEffect.CLOSE), {}, "doesn't match the position"),
])
def test_risk_blocks(tmp_path, order, limits, match):
    t, fake = make(tmp_path, live=True, **limits)
    with pytest.raises(RiskViolation, match=match):
        t.place(order)
    assert fake.sent_orders() == []
    assert json.loads((tmp_path / "live_journal.jsonl").read_text().splitlines()[-1])["status"] == "BLOCKED"


def test_vertical_short_leg_is_covered(tmp_path):
    t, _ = make(tmp_path, live=True)
    t.place(from_strategy(OptionStrategy("v", [Leg(C500, 1), Leg(C505, -1)]), 1, 2.0))


def test_wide_spread_blocked(tmp_path):
    t, _ = make(tmp_path, live=True, fake=FakeSchwab(quotes={C500.symbol: (1.0, 2.0)}))
    with pytest.raises(RiskViolation, match="wider than"):
        t.place(single(C500, 1, 1.5))


def test_kill_switch_and_daily_loss(tmp_path):
    t, fake = make(tmp_path, live=True)
    out = t.kill("test")
    assert out["cancelled"] == ["77"]  # only the WORKING order
    with pytest.raises(RiskViolation, match="kill switch"):
        t.place(single(C500, 1, 1.0))
    t.kill_switch.release()
    t.place(single(C500, 1, 1.0))
    t2, _ = make(tmp_path / "b", live=True, fake=FakeSchwab(balances=(100_000, 99_700)))
    with pytest.raises(RiskViolation, match="daily loss limit"):
        t2.place(single(C500, 1, 1.0))


def test_order_rate_limit(tmp_path):
    t, _ = make(tmp_path, max_orders_per_minute=2)
    t.place(single(C500, 1, 1.0))
    t.place(single(C500, 1, 1.0))
    with pytest.raises(RiskViolation, match="order rate"):
        t.place(single(C500, 1, 1.0))


# ---- tracking + auto-close ---------------------------------------------------------------------
def _schwab_pos(c, long=0, short=0, avg=1.0, mv=None):
    return {"longQuantity": long, "shortQuantity": short, "averagePrice": avg, "marketValue": mv,
            "instrument": {"assetType": "OPTION", "symbol": c.symbol}}


def test_live_positions_and_auto_close_before_expiry(tmp_path):
    fake = FakeSchwab(quotes={C500.symbol: (2.40, 2.50)},
                      positions=[_schwab_pos(C500, long=2, avg=1.50, mv=490.0),
                                 {"longQuantity": 100, "shortQuantity": 0, "instrument": {"assetType": "EQUITY", "symbol": "SPY"}}])
    early, _ = make(tmp_path, live=True, fake=fake, now=datetime(2027, 1, 13, 15, 45, tzinfo=ET))
    pos = early.positions()
    assert len(pos) == 1 and pos[0].quantity == 2 and pos[0].mark == pytest.approx(2.45)
    assert early.auto_close_expiring() == []  # two days out: hold
    day_before_morning, _ = make(tmp_path, live=True, fake=fake, now=datetime(2027, 1, 14, 10, 0, tzinfo=ET))
    assert day_before_morning.auto_close_expiring() == []
    day_before_close, _ = make(tmp_path, live=True, fake=fake, now=datetime(2027, 1, 14, 15, 31, tzinfo=ET))
    r = day_before_close.auto_close_expiring()
    assert r[0]["status"] == "SENT"
    sent = fake.sent_orders()[-1]
    assert sent["orderLegCollection"][0]["instruction"] == "SELL_TO_CLOSE" and sent["price"] == "2.40"  # at the bid
    assert sent["orderLegCollection"][0]["quantity"] == 2


def test_auto_close_works_with_kill_switch_on(tmp_path):
    fake = FakeSchwab(positions=[_schwab_pos(C500, long=1, avg=1.0, mv=50.0)])
    t, _ = make(tmp_path, live=True, fake=fake, now=datetime(2027, 1, 15, 9, 45, tzinfo=ET))
    t.kill_switch.engage("test")
    assert t.auto_close_expiring()[0]["status"] == "SENT"


def test_take_profit_exit(tmp_path):
    fake = FakeSchwab(quotes={C500.symbol: (3.00, 3.10)}, positions=[_schwab_pos(C500, long=1, avg=2.0, mv=305.0)])
    t, _ = make(tmp_path, live=True, fake=fake)
    assert t.check_exits(take_profit_pct=0.6) == []
    r = t.check_exits(take_profit_pct=0.5)
    assert r[0]["status"] == "SENT" and fake.sent_orders()[-1]["price"] == "3.00"
