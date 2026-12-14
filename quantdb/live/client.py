"""Thin Schwab Trader API + Market Data client (REST, standard library only).

Endpoints follow schwab-py's client (https://github.com/alexgolec/schwab-py), which tracks Schwab's
official spec. Orders and positions are addressed by the account *hash* Schwab gives you, not the
plain account number.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from datetime import datetime, timedelta, timezone

from .auth import BASE_URL, SchwabAuth
from .http import Response, Transport, urllib_transport


class SchwabError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"Schwab API {status}: {message}")
        self.status = status


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SchwabClient:
    def __init__(self, auth: SchwabAuth, transport: Transport = urllib_transport, base_url: str = BASE_URL):
        self.auth, self.transport, self.base_url = auth, transport, base_url.rstrip("/")

    # ---- plumbing --------------------------------------------------------------------------
    def _request(self, method: str, path: str, params: dict | None = None, body: dict | None = None,
                 _retry: bool = True) -> Response:
        url = self.base_url + path
        if params:
            url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        headers = {"Authorization": f"Bearer {self.auth.access_token()}", "Accept": "application/json"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode()
        r = self.transport(method, url, headers, data)
        if r.status == 401 and _retry:
            self.auth.refresh()
            return self._request(method, path, params, body, _retry=False)
        if r.status >= 400:
            raise SchwabError(r.status, r.body[:500].decode(errors="replace"))
        return r

    def _get(self, path, params=None):
        return self._request("GET", path, params).json()

    # ---- accounts --------------------------------------------------------------------------
    def account_numbers(self) -> list[dict]:
        """[{"accountNumber": "...", "hashValue": "..."}]"""
        return self._get("/trader/v1/accounts/accountNumbers")

    def account_hash(self, account_number: str | None = None) -> str:
        accts = self.account_numbers()
        if not accts:
            raise SchwabError(404, "no accounts linked to this app")
        if account_number:
            for a in accts:
                if a["accountNumber"] == account_number:
                    return a["hashValue"]
            raise SchwabError(404, "SCHWAB_ACCOUNT_NUMBER not found among linked accounts")
        if len(accts) > 1:
            raise SchwabError(400, "several accounts linked: set SCHWAB_ACCOUNT_NUMBER")
        return accts[0]["hashValue"]

    def get_account(self, account_hash: str, positions: bool = True) -> dict:
        return self._get(f"/trader/v1/accounts/{account_hash}", {"fields": "positions" if positions else None})

    # ---- orders ----------------------------------------------------------------------------
    def get_orders(self, account_hash: str, since: datetime | None = None, until: datetime | None = None,
                   status: str | None = None, max_results: int | None = None) -> list[dict]:
        until = until or datetime.now(timezone.utc)
        since = since or until - timedelta(days=1)
        return self._get(f"/trader/v1/accounts/{account_hash}/orders", {
            "fromEnteredTime": _iso(since), "toEnteredTime": _iso(until), "status": status,
            "maxResults": max_results})

    def get_order(self, account_hash: str, order_id: str | int) -> dict:
        return self._get(f"/trader/v1/accounts/{account_hash}/orders/{order_id}")

    def place_order(self, account_hash: str, order: dict) -> str | None:
        """Returns Schwab's order id, parsed from the Location header (the body is empty)."""
        r = self._request("POST", f"/trader/v1/accounts/{account_hash}/orders", body=order)
        loc = next((v for k, v in r.headers.items() if k.lower() == "location"), "")
        m = re.search(r"/orders/(\d+)", loc)
        return m.group(1) if m else None

    def replace_order(self, account_hash: str, order_id: str | int, order: dict) -> str | None:
        r = self._request("PUT", f"/trader/v1/accounts/{account_hash}/orders/{order_id}", body=order)
        loc = next((v for k, v in r.headers.items() if k.lower() == "location"), "")
        m = re.search(r"/orders/(\d+)", loc)
        return m.group(1) if m else None

    def cancel_order(self, account_hash: str, order_id: str | int) -> None:
        self._request("DELETE", f"/trader/v1/accounts/{account_hash}/orders/{order_id}")

    def preview_order(self, account_hash: str, order: dict) -> dict:
        """Schwab's own pre-trade check (commissions, buying power, warnings). GUESS: availability
        of previewOrder for every account type is unconfirmed; failures are reported, not fatal."""
        return self._request("POST", f"/trader/v1/accounts/{account_hash}/previewOrder", body=order).json()

    # ---- market data -----------------------------------------------------------------------
    def quotes(self, symbols: list[str]) -> dict:
        """Quotes keyed by symbol; option symbols use the padded OCC form, e.g. 'SPY   250117C00500000'."""
        return self._get("/marketdata/v1/quotes", {"symbols": ",".join(symbols)})

    def option_chain(self, symbol: str, **params) -> dict:
        """params passed through, e.g. contractType='ALL', strikeCount=20, fromDate='2025-01-01'."""
        return self._get("/marketdata/v1/chains", {"symbol": symbol, **params})
