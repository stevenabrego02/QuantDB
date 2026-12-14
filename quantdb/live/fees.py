"""Broker fee schedules for US equity/ETF options, checked 2026-12-14 against each broker's site.

Regulatory fees (ORF, OCC clearing, FINRA TAF/CAT, SEC Section 31 on sells) are passed through by
every broker in slightly different ways; ``reg_per_contract`` is a GUESS-level average unless the
broker publishes one combined number. FINRA's TAF is paused Oct 1 - Dec 31, 2026.

Sources:
* Schwab pricing guide: $0 base + $0.65/contract online (APIs count as online); per-contract fee
  waived on buy-to-close at $0.05 or less; no exercise/assignment fee; "Industry Fee" passes
  through SEC/TAF/ORF at Schwab's discretion.
* tastytrade: $1.00/contract to open, $0 to close, capped at $10/leg; $0.10/contract clearing
  on every trade; $5 exercise/assignment.
* IBKR Pro tiered (<=10k contracts/mo): $0.65 (premium >= $0.10), $0.50 ($0.05-0.10), $0.25
  (< $0.05), $1 minimum per order, plus exchange fees (vary, some venues rebate). Lite: $0.65.
* Webull: $0 commission and $0 contract fee on equity options; regulatory fees only.
* Public: $0 commission, ~$0.05/contract regulatory fee, $0.06/contract rebate on API trades.
* Robinhood: $0 commission + $0.04/contract combined regulatory fee, but no official stock/options
  API (crypto only), so it can't be automated within its terms.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..execution import CommissionModel


@dataclass(frozen=True)
class BrokerFees:
    name: str
    open_per_contract: float
    close_per_contract: float
    reg_per_contract: float = 0.03          # GUESS unless noted
    clearing_per_contract: float = 0.0
    commission_cap_per_leg: float | None = None
    min_per_order: float = 0.0
    btc_waiver_max_premium: float | None = None   # Schwab: no fee on buy-to-close <= $0.05
    low_premium_tiers: tuple = ()           # ((premium_below, per_contract), ...) IBKR
    rebate_per_contract: float = 0.0
    exercise_fee: float = 0.0
    official_api: bool = True
    note: str = ""

    def leg_fee(self, contracts: int, premium: float, opening: bool, buying: bool) -> float:
        n = abs(contracts)
        rate = self.open_per_contract if opening else self.close_per_contract
        for below, tier_rate in self.low_premium_tiers:
            if premium < below:
                rate = min(rate, tier_rate)
                break
        if self.btc_waiver_max_premium is not None and not opening and buying and premium <= self.btc_waiver_max_premium:
            rate = 0.0
        commission = n * rate
        if self.commission_cap_per_leg is not None:
            commission = min(commission, self.commission_cap_per_leg)
        return commission + n * (self.reg_per_contract + self.clearing_per_contract - self.rebate_per_contract)

    def round_trip_per_contract(self, premium: float = 1.0, contracts: int = 1) -> float:
        """Buy to open, then sell to close, per contract."""
        legs = (self.leg_fee(contracts, premium, True, True), self.leg_fee(contracts, premium, False, False))
        return sum(max(fee, self.min_per_order) if self.min_per_order else fee for fee in legs) / contracts

    def to_commission_model(self) -> CommissionModel:
        """Approximate this schedule for the backtester (which charges one flat rate per contract):
        the average of open and close plus pass-through fees."""
        per = (self.open_per_contract + self.close_per_contract) / 2 + self.reg_per_contract \
            + self.clearing_per_contract - self.rebate_per_contract
        return CommissionModel(per_contract=round(per, 4), min_per_order=self.min_per_order,
                               exercise_fee=self.exercise_fee)


BROKER_FEES: dict[str, BrokerFees] = {
    "schwab": BrokerFees("Schwab / thinkorswim", 0.65, 0.65, reg_per_contract=0.03, btc_waiver_max_premium=0.05,
                         note="$0.65/contract each way; Industry Fee pass-through is a GUESS of ~$0.03"),
    "tastytrade": BrokerFees("tastytrade", 1.00, 0.00, reg_per_contract=0.03, clearing_per_contract=0.10,
                             commission_cap_per_leg=10.0, exercise_fee=5.0,
                             note="$1 to open, free to close, $10/leg cap, $0.10 clearing each side"),
    "ibkr_pro": BrokerFees("Interactive Brokers Pro (tiered)", 0.65, 0.65, reg_per_contract=0.20, min_per_order=1.0,
                           low_premium_tiers=((0.05, 0.25), (0.10, 0.50)),
                           note="exchange fees vary by venue; $0.20 is a GUESS average"),
    "webull": BrokerFees("Webull", 0.0, 0.0, reg_per_contract=0.05,
                         note="$0 commission and contract fee; OpenAPI supports single and multi-leg options"),
    "public": BrokerFees("Public", 0.0, 0.0, reg_per_contract=0.05, rebate_per_contract=0.06,
                         note="$0 commission, $0.06/contract rebate on API trades (rates can change monthly)"),
    "robinhood": BrokerFees("Robinhood", 0.0, 0.0, reg_per_contract=0.04, official_api=False,
                            note="no official options API, so it can't be automated"),
}


def estimate_fees(order, broker: str | BrokerFees = "schwab", premiums: dict | None = None) -> float:
    """Estimated fees for a LiveOrder. ``premiums`` maps contract -> per-share price; legs without one
    use the order's limit price split evenly (GUESS) or $1."""
    fees = BROKER_FEES[broker] if isinstance(broker, str) else broker
    premiums = premiums or {}
    default = abs(order.limit_price) / max(len(order.legs), 1) if order.limit_price else 1.0
    total = sum(fees.leg_fee(qty, premiums.get(c, default), leg.effect.value == "OPEN", qty > 0)
                for leg, (c, qty) in zip(order.legs, order.leg_quantities()))
    return round(max(total, fees.min_per_order) if fees.min_per_order else total, 2)
