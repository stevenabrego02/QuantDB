import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from quantdb.server import app  # noqa: E402

client = TestClient(app)

CODE = '''
from quantdb import Algorithm, OptionStrategies

class Condor(Algorithm):
    def initialize(self):
        self.set_start_date(2023, 1, 1); self.set_end_date(2023, 3, 31)
        self.add_option("SPY", lambda c: c.dte_between(20, 45))
    def on_data(self, data):
        if not self.portfolio.invested and "SPY" in data.chains:
            ch = data.chains["SPY"]
            w = self.get_parameter("wing", 5)
            self.buy(OptionStrategies.iron_condor(ch, ch.expiry_nearest_dte(30), put_delta=-0.2, call_delta=0.2, wing=w))
'''


def test_market_data_routes():
    assert {d["id"] for d in client.get("/api/datasets").json()} >= {"synthetic", "dolthub"}
    assert "SPY" in client.get("/api/symbols", params={"q": "sp"}).json()
    exps = client.get("/api/expiries", params={"symbol": "SPY", "date": "2023-06-01"}).json()
    assert exps
    ch = client.get("/api/chain", params={"symbol": "SPY", "date": "2023-06-01", "expiry": exps[0]}).json()
    row = ch["rows"][0]
    assert {"strike", "type", "bid", "ask", "iv", "delta", "gamma", "theta", "vega"} <= set(row)
    bars = client.get("/api/bars", params={"symbol": "SPY", "start": "2023-01-01", "end": "2023-02-01"}).json()
    assert len(bars) > 15


def test_backtest_lifecycle():
    rid = client.post("/api/backtests", json={"name": "t", "code": CODE, "cash": 50000,
                                              "parameters": {"wing": 10}}).json()["id"]
    for _ in range(100):
        run = client.get(f"/api/backtests/{rid}").json()
        if run["status"] != "running":
            break
        time.sleep(0.1)
    assert run["status"] == "completed", run.get("error")
    assert abs(run["equity"][0]["equity"] - 50000) < 100  # first-day fill costs (spread, fees)
    assert run["stats"]["trades"] >= 1 and run["orders"] and run["greeks"]
    assert any(r["id"] == rid for r in client.get("/api/backtests").json())
    assert "<svg" in client.get(f"/api/backtests/{rid}/report").text


def test_backtest_error_is_reported():
    rid = client.post("/api/backtests", json={"code": "x = 1"}).json()["id"]
    for _ in range(50):
        run = client.get(f"/api/backtests/{rid}").json()
        if run["status"] != "running":
            break
        time.sleep(0.1)
    assert run["status"] == "failed" and "Algorithm" in run["error"]


def test_health_and_cancel():
    assert client.get("/api/health").json()["engine"] == "quantdb"
    slow = CODE.replace("2023, 3, 31", "2030, 12, 31")
    rid = client.post("/api/backtests", json={"code": slow}).json()["id"]
    client.post(f"/api/backtests/{rid}/cancel")
    for _ in range(100):
        run = client.get(f"/api/backtests/{rid}").json()
        if run["status"] != "running":
            break
        time.sleep(0.1)
    assert run["status"] in ("cancelled", "completed")
    assert client.post("/api/backtests/nope/cancel").status_code == 404
