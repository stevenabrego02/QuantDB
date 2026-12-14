"""Schwab OAuth 2 (authorization code flow) with token storage and automatic refresh.

Facts from Schwab's developer portal as documented by schwab-py (the portal itself needs a login):
* authorize: https://api.schwabapi.com/v1/oauth/authorize, token: .../v1/oauth/token (HTTP Basic
  with app key/secret).
* Access tokens last 30 minutes; refresh tokens last 7 days, after which you must log in again
  in a browser. Schwab offers no way around the weekly login.
* The callback URL must be https and match the app's registered URL exactly.

Login flow (``python -m quantdb live login``): open the printed URL, sign in, approve, and paste
the URL the browser lands on (it will fail to load at 127.0.0.1; that's expected, the code is in it).
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from .http import Response, Transport, urllib_transport

BASE_URL = "https://api.schwabapi.com"
AUTHORIZE_URL = BASE_URL + "/v1/oauth/authorize"
TOKEN_URL = BASE_URL + "/v1/oauth/token"
REFRESH_TOKEN_LIFETIME = 7 * 24 * 3600
REFRESH_EARLY_SECONDS = 60


class AuthError(RuntimeError):
    pass


@dataclass
class TokenStore:
    """Tokens as JSON in a file readable only by you (chmod 600 where the OS supports it)."""
    path: Path

    def load(self) -> dict | None:
        p = Path(self.path)
        return json.loads(p.read_text()) if p.exists() else None

    def save(self, token: dict) -> None:
        p = Path(self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(token, indent=2))
        try:
            os.chmod(tmp, 0o600)
        except OSError:  # Windows: rely on the user profile's ACLs
            pass
        os.replace(tmp, p)

    def clear(self) -> None:
        Path(self.path).unlink(missing_ok=True)


class SchwabAuth:
    def __init__(self, app_key: str, app_secret: str, callback_url: str, store: TokenStore,
                 transport: Transport = urllib_transport, clock=time.time):
        self.app_key, self.app_secret, self.callback_url = app_key, app_secret, callback_url
        self.store, self.transport, self.clock = store, transport, clock
        self._state: str | None = None

    # ---- login -----------------------------------------------------------------------------
    def authorization_url(self, state: str | None = None) -> str:
        self._state = state or secrets.token_urlsafe(16)
        q = urllib.parse.urlencode({"response_type": "code", "client_id": self.app_key,
                                    "redirect_uri": self.callback_url, "state": self._state})
        return f"{AUTHORIZE_URL}?{q}"

    def complete_login(self, received_url: str) -> dict:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(received_url.strip()).query)
        if "error" in qs:
            raise AuthError(f"Schwab refused the login: {qs['error'][0]}")
        if "code" not in qs:
            raise AuthError("no ?code= in that URL; paste the full address the browser landed on")
        if self._state and qs.get("state", [None])[0] not in (None, self._state):
            raise AuthError("state mismatch; start the login again")
        token = self._token_request({"grant_type": "authorization_code", "code": qs["code"][0],
                                     "redirect_uri": self.callback_url})
        token["refresh_issued_at"] = self.clock()
        self.store.save(token)
        return token

    # ---- use -------------------------------------------------------------------------------
    def access_token(self) -> str:
        token = self.store.load()
        if not token:
            raise AuthError("not logged in: run `python -m quantdb live login`")
        if self.refresh_expires_in(token) <= 0:
            raise AuthError("Schwab refresh token is older than 7 days: run `python -m quantdb live login` again")
        if token.get("expires_at", 0) - self.clock() < REFRESH_EARLY_SECONDS:
            token = self.refresh(token)
        return token["access_token"]

    def refresh(self, token: dict | None = None) -> dict:
        token = token or self.store.load()
        if not token or "refresh_token" not in token:
            raise AuthError("no refresh token stored: log in again")
        new = self._token_request({"grant_type": "refresh_token", "refresh_token": token["refresh_token"]})
        # Schwab returns the same refresh token; keep the original issue time so the 7-day clock is right.
        if new.get("refresh_token") == token["refresh_token"] or "refresh_token" not in new:
            new["refresh_token"] = token["refresh_token"]
            new["refresh_issued_at"] = token.get("refresh_issued_at", self.clock())
        else:
            new["refresh_issued_at"] = self.clock()
        self.store.save(new)
        return new

    def refresh_expires_in(self, token: dict | None = None) -> float:
        token = token or self.store.load() or {}
        return token.get("refresh_issued_at", 0) + REFRESH_TOKEN_LIFETIME - self.clock()

    def status(self) -> dict:
        token = self.store.load()
        if not token:
            return {"logged_in": False}
        return {"logged_in": True,
                "access_expires_in_s": round(token.get("expires_at", 0) - self.clock()),
                "refresh_expires_in_h": round(self.refresh_expires_in(token) / 3600, 1)}

    def _token_request(self, form: dict) -> dict:
        basic = base64.b64encode(f"{self.app_key}:{self.app_secret}".encode()).decode()
        r: Response = self.transport("POST", TOKEN_URL, {
            "Authorization": f"Basic {basic}", "Content-Type": "application/x-www-form-urlencoded"},
            urllib.parse.urlencode(form).encode())
        if r.status != 200:
            # never echo the request (it holds the secret); Schwab's error body is safe to show
            raise AuthError(f"token request failed ({r.status}): {r.body[:300].decode(errors='replace')}")
        token = r.json()
        token["expires_at"] = self.clock() + int(token.get("expires_in", 1800))
        return token
