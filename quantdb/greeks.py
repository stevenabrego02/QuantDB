"""Black-Scholes-Merton pricing, Greeks and implied volatility.

Uses European formulas with a continuous dividend yield. For American equity
options this is the usual approximation; early exercise is not modeled
(GUESS: good enough for v1, a binomial model can be added later).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SQRT_2PI = math.sqrt(2.0 * math.pi)
MIN_T = 1e-6  # years; avoids division by zero at expiry


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    theta: float  # per calendar day
    vega: float  # per 1 vol point (0.01)
    rho: float  # per 1 rate point (0.01)


def _d1_d2(s: float, k: float, t: float, r: float, q: float, sigma: float):
    vol_t = sigma * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / vol_t
    return d1, d1 - vol_t


def intrinsic(s: float, k: float, is_call: bool) -> float:
    return max(s - k, 0.0) if is_call else max(k - s, 0.0)


def bs_price(s: float, k: float, t: float, r: float, sigma: float, is_call: bool, q: float = 0.0) -> float:
    if t <= MIN_T or sigma <= 0:
        # At expiry (or zero vol) the value is the discounted forward intrinsic.
        fwd = s * math.exp(-q * max(t, 0)) - k * math.exp(-r * max(t, 0))
        return max(fwd, 0.0) if is_call else max(-fwd, 0.0)
    d1, d2 = _d1_d2(s, k, t, r, q, sigma)
    if is_call:
        return s * math.exp(-q * t) * norm_cdf(d1) - k * math.exp(-r * t) * norm_cdf(d2)
    return k * math.exp(-r * t) * norm_cdf(-d2) - s * math.exp(-q * t) * norm_cdf(-d1)


def bs_greeks(s: float, k: float, t: float, r: float, sigma: float, is_call: bool, q: float = 0.0) -> Greeks:
    if t <= MIN_T or sigma <= 0:
        price = bs_price(s, k, t, r, sigma, is_call, q)
        itm = (s > k) if is_call else (s < k)
        delta = (1.0 if is_call else -1.0) if itm else 0.0
        return Greeks(price, delta, 0.0, 0.0, 0.0, 0.0)
    d1, d2 = _d1_d2(s, k, t, r, q, sigma)
    sqrt_t = math.sqrt(t)
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    pdf_d1 = norm_pdf(d1)
    gamma = disc_q * pdf_d1 / (s * sigma * sqrt_t)
    vega = s * disc_q * pdf_d1 * sqrt_t / 100.0
    if is_call:
        price = s * disc_q * norm_cdf(d1) - k * disc_r * norm_cdf(d2)
        delta = disc_q * norm_cdf(d1)
        theta = (-s * disc_q * pdf_d1 * sigma / (2 * sqrt_t)
                 - r * k * disc_r * norm_cdf(d2) + q * s * disc_q * norm_cdf(d1))
        rho = k * t * disc_r * norm_cdf(d2) / 100.0
    else:
        price = k * disc_r * norm_cdf(-d2) - s * disc_q * norm_cdf(-d1)
        delta = -disc_q * norm_cdf(-d1)
        theta = (-s * disc_q * pdf_d1 * sigma / (2 * sqrt_t)
                 + r * k * disc_r * norm_cdf(-d2) - q * s * disc_q * norm_cdf(-d1))
        rho = -k * t * disc_r * norm_cdf(-d2) / 100.0
    return Greeks(price, delta, gamma, theta / 365.0, vega, rho)


def implied_vol(price: float, s: float, k: float, t: float, r: float, is_call: bool, q: float = 0.0,
                lo: float = 1e-4, hi: float = 5.0, tol: float = 1e-7, max_iter: int = 100) -> float | None:
    """Implied volatility by Newton's method with a bisection fallback.

    Returns None when the price is outside no-arbitrage bounds.
    """
    if t <= MIN_T or price <= 0:
        return None
    lower = bs_price(s, k, t, r, lo, is_call, q)
    upper = bs_price(s, k, t, r, hi, is_call, q)
    if price < lower - tol or price > upper + tol:
        return None
    sigma = 0.3
    for _ in range(max_iter):
        g = bs_greeks(s, k, t, r, sigma, is_call, q)
        diff = g.price - price
        if abs(diff) < tol:
            return sigma
        vega = g.vega * 100.0
        if vega < 1e-8:
            break
        step = sigma - diff / vega
        if not (lo < step < hi):
            break
        sigma = step
    # bisection fallback
    a, b = lo, hi
    for _ in range(200):
        mid = 0.5 * (a + b)
        if bs_price(s, k, t, r, mid, is_call, q) > price:
            b = mid
        else:
            a = mid
        if b - a < tol:
            break
    return 0.5 * (a + b)
