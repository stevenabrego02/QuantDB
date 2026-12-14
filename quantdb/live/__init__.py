"""Live trading through the Schwab Trader API (thinkorswim accounts).

Dry-run is the default: nothing reaches Schwab unless ``QUANTDB_LIVE_MODE=live`` *and*
``QUANTDB_LIVE_CONFIRM=I_ACCEPT_REAL_ORDERS`` are both set. See ``docs/live-trading.md``.
"""
from .auth import SchwabAuth, TokenStore
from .client import SchwabClient, SchwabError
from .config import LiveConfig, RiskLimits
from .fees import BROKER_FEES, BrokerFees, estimate_fees
from .orders import LiveLeg, LiveOrder, PositionEffect, build_order_json, from_strategy, parse_occ
from .safety import KillSwitch, RiskManager, RiskViolation
from .trader import LiveTrader, Position

__all__ = ["BROKER_FEES", "BrokerFees", "KillSwitch", "LiveConfig", "LiveLeg", "LiveOrder", "LiveTrader",
           "Position", "PositionEffect", "RiskLimits", "RiskManager", "RiskViolation", "SchwabAuth",
           "SchwabClient", "SchwabError", "TokenStore", "build_order_json", "estimate_fees", "from_strategy",
           "parse_occ"]
