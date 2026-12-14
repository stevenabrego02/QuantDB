"""Live trading settings, read from environment variables and an optional JSON file.

Credentials never live in the repo. Put them in environment variables (or a local ``.env`` you
load yourself) on the machine that trades:

    SCHWAB_APP_KEY, SCHWAB_APP_SECRET   from developer.schwab.com -> your app
    SCHWAB_CALLBACK_URL                 must match the app exactly, e.g. https://127.0.0.1:8182
    SCHWAB_TOKEN_PATH                   where tokens are stored (default ~/.quantdb/schwab_token.json)
    SCHWAB_ACCOUNT_NUMBER               optional: which account to trade if you have several

Safety switches:

    QUANTDB_LIVE_MODE      dry_run (default) or live
    QUANTDB_LIVE_CONFIRM   must equal I_ACCEPT_REAL_ORDERS for live mode to send anything
    QUANTDB_LIVE_CONFIG    optional JSON file with a "limits" object overriding RiskLimits
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

LIVE_CONFIRM_PHRASE = "I_ACCEPT_REAL_ORDERS"
DEFAULT_HOME = Path(os.environ.get("QUANTDB_HOME", Path.home() / ".quantdb"))


@dataclass
class RiskLimits:
    """Hard limits checked before every order. All defaults are GUESSES sized for a small account:
    review them before going live."""
    max_contracts_per_order: int = 5
    max_contracts_per_underlying: int = 10
    max_open_positions: int = 10
    max_order_cost: float = 2_000.0          # max debit (premium x 100 x qty + fees) for one order
    max_total_premium_at_risk: float = 10_000.0  # sum of debits paid for open long options
    daily_loss_limit: float = 500.0          # stop opening trades once today's P&L <= -this
    max_orders_per_minute: int = 30          # Schwab allows up to 120/min per app; stay well under
    allow_market_orders: bool = False        # options spreads are wide; force limit orders by default
    allow_naked_short: bool = False          # block selling to open uncovered options
    max_spread_pct: float = 0.25             # refuse if (ask-bid)/mid is wider than this
    auto_close_days_before_expiry: int = 1   # close everything this many days before expiry
    auto_close_after_time: str = "15:30"     # on expiry day itself, close after this ET time at the latest


@dataclass
class LiveConfig:
    app_key: str | None = None
    app_secret: str | None = None
    callback_url: str = "https://127.0.0.1:8182"
    token_path: Path = DEFAULT_HOME / "schwab_token.json"
    account_number: str | None = None
    mode: str = "dry_run"
    confirm: str | None = None
    journal_path: Path = DEFAULT_HOME / "live_journal.jsonl"
    kill_switch_path: Path = DEFAULT_HOME / "KILL"
    limits: RiskLimits = field(default_factory=RiskLimits)

    @property
    def is_live(self) -> bool:
        """True only when both switches agree. Anything else is a dry run."""
        return self.mode == "live" and self.confirm == LIVE_CONFIRM_PHRASE

    @classmethod
    def from_env(cls, env: dict | None = None) -> "LiveConfig":
        env = dict(os.environ if env is None else env)
        home = Path(env.get("QUANTDB_HOME", DEFAULT_HOME))
        cfg = cls(
            app_key=env.get("SCHWAB_APP_KEY"),
            app_secret=env.get("SCHWAB_APP_SECRET"),
            callback_url=env.get("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182"),
            token_path=Path(env.get("SCHWAB_TOKEN_PATH", home / "schwab_token.json")),
            account_number=env.get("SCHWAB_ACCOUNT_NUMBER"),
            mode=env.get("QUANTDB_LIVE_MODE", "dry_run").strip().lower(),
            confirm=env.get("QUANTDB_LIVE_CONFIRM"),
            journal_path=Path(env.get("QUANTDB_LIVE_JOURNAL", home / "live_journal.jsonl")),
            kill_switch_path=Path(env.get("QUANTDB_KILL_SWITCH", home / "KILL")),
        )
        if cfg.mode not in ("dry_run", "live"):
            raise ValueError(f"QUANTDB_LIVE_MODE must be dry_run or live, got {cfg.mode!r}")
        path = env.get("QUANTDB_LIVE_CONFIG")
        if path:
            cfg.apply_file(Path(path))
        return cfg

    def apply_file(self, path: Path) -> None:
        data = json.loads(Path(path).read_text())
        if any(k in data for k in ("app_secret", "access_token", "refresh_token")):
            raise ValueError("keep secrets in environment variables, not in the config file")
        known = {f.name for f in fields(RiskLimits)}
        for k, v in (data.get("limits") or {}).items():
            if k not in known:
                raise ValueError(f"unknown risk limit {k!r}")
            setattr(self.limits, k, v)
        for k in ("callback_url", "account_number"):
            if k in data:
                setattr(self, k, data[k])

    def require_credentials(self) -> None:
        missing = [n for n, v in (("SCHWAB_APP_KEY", self.app_key), ("SCHWAB_APP_SECRET", self.app_secret)) if not v]
        if missing:
            raise RuntimeError("set " + " and ".join(missing) + " in your environment (never commit them)")
