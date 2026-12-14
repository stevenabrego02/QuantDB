"""Per-trade expected value, risk and position size, with the reasoning shown.

For one option trade (any multi-leg structure) this module answers:

1. What can it make or lose?   Payoff at expiry, max loss, max gain, breakevens.
2. What is it worth on average? EV = E[P&L] under a *real-world* distribution of
   the underlying, next to the *market-implied* (risk-neutral) EV. Under the
   market's own distribution, every option trade has EV ~ 0 minus costs, so any
   positive EV comes from believing the real distribution differs from the
   one priced in (e.g. implied vol above the vol that actually happens).
3. How big should it be?  The Kelly fraction f* maximizes expected log growth
   E[log(1 + f R)], where R = P&L / max loss. We bet a fraction of Kelly
   (default 1/2) and cap risk per trade, because f* uses estimated inputs.
4. How sure are we?  From a backtest's closed trades: expectancy, its standard
   error, P(true EV > 0), a bootstrap CI, and Monte Carlo drawdown odds at the
   chosen size.

All dollar figures are per account, using a 100 multiplier per contract.
Assumes the position is held to expiry; for managed trades (take profit,
stops, rolls) use ``TradeStats`` on backtest trades, which captures management.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats as st

DEFAULT_FEE = 0.66  # $/contract/fill: Schwab $0.65 + regulatory fees (GUESS on the regulatory part)


# ----------------------------------------------------------------------------- structure
@dataclass
class LegSpec:
    strike: float
    right: str  # "C" or "P"
    qty: int  # + long, - short, per unit of the structure
    price: float  # fill price per share (premium), always >= 0

    def payoff(self, s: np.ndarray) -> np.ndarray:
        intrinsic = np.maximum(s - self.strike, 0.0) if self.right == "C" else np.maximum(self.strike - s, 0.0)
        return self.qty * (intrinsic - self.price)


@dataclass
class TradeSpec:
    """A structure at entry. ``underlying`` is the spot at entry, ``dte`` days to expiry."""

    legs: list[LegSpec]
    underlying: float
    dte: int
    name: str = "trade"
    multiplier: int = 100
    fee_per_contract: float = DEFAULT_FEE
    close_fills: bool = True  # charge a closing fill per leg too (conservative)

    @property
    def fees(self) -> float:
        n = sum(abs(l.qty) for l in self.legs)
        return n * self.fee_per_contract * (2 if self.close_fills else 1)

    @property
    def net_premium(self) -> float:
        """Dollars received (+) or paid (-) at entry, per unit."""
        return -sum(l.qty * l.price for l in self.legs) * self.multiplier

    def pnl(self, s_t) -> np.ndarray:
        """Dollar P&L per unit at expiry, net of fees, for terminal prices ``s_t``."""
        s = np.asarray(s_t, dtype=float)
        return sum(l.payoff(s) for l in self.legs) * self.multiplier - self.fees

    def _grid(self) -> np.ndarray:
        ks = sorted({l.strike for l in self.legs})
        return np.array([0.0, *ks, max(ks) * 3, max(ks) * 10])

    @property
    def max_loss(self) -> float:
        """Worst P&L per unit (positive number). inf if the risk is unbounded
        (e.g. a naked short call)."""
        call_slope = sum(l.qty for l in self.legs if l.right == "C")
        if call_slope < 0:
            return math.inf
        return float(max(0.0, -self.pnl(self._grid()).min()))

    @property
    def max_gain(self) -> float:
        call_slope = sum(l.qty for l in self.legs if l.right == "C")
        if call_slope > 0:
            return math.inf
        return float(self.pnl(self._grid()).max())

    @property
    def breakevens(self) -> list[float]:
        g = np.linspace(0, self._grid()[-2], 20001)
        p = self.pnl(g)
        idx = np.where(np.sign(p[:-1]) != np.sign(p[1:]))[0]
        return [float(round(g[i] - p[i] * (g[i + 1] - g[i]) / (p[i + 1] - p[i]), 2)) for i in idx]

    @classmethod
    def from_strategy(cls, strategy, chain, side: int = +1, slippage: float = 0.5, **kw) -> "TradeSpec":
        """Build from an engine ``OptionStrategy`` and the ``OptionChain`` it came from.
        ``side=+1`` for ``algo.buy(strategy)``, ``-1`` for ``algo.sell``. Fill =
        mid -/+ ``slippage`` x half-spread, matching the engine's fill model."""
        legs, spot, dte = [], None, None
        for leg in strategy.legs:
            c = leg.symbol
            q = chain.get(c)
            if q is None:
                raise ValueError(f"no quote for {c}")
            qty = int(leg.quantity) * side
            half = q.spread / 2
            px = q.mid + slippage * half if qty > 0 else max(q.mid - slippage * half, 0.0)
            legs.append(LegSpec(c.strike, "C" if c.is_call else "P", qty, px))
            spot = q.underlying_price
            dte = q.dte if dte is None else min(dte, q.dte)
        return cls(legs, spot, dte, name=strategy.name, **kw)


# ----------------------------------------------------------------------------- distributions
def lognormal_terminal(s0: float, dte: int, sigma: float, drift: float = 0.0, n: int = 200_000,
                       seed: int = 0) -> np.ndarray:
    """S_T under geometric Brownian motion. With drift = risk-free rate and
    sigma = implied vol this is the market-implied (risk-neutral) view."""
    t = max(dte, 0) / 365.0
    z = np.random.default_rng(seed).standard_normal(n)
    return s0 * np.exp((drift - 0.5 * sigma**2) * t + sigma * math.sqrt(t) * z)


def empirical_terminal(s0: float, dte: int, closes, n: int = 200_000, demean: bool = True,
                       drift: float = 0.0, vol_scale: float | None = None, seed: int = 0) -> np.ndarray:
    """S_T by resampling the underlying's own historical moves over the same
    horizon (overlapping windows, so fat tails and skew are kept).

    demean=True removes the historical average drift and adds ``drift``
    (annual) instead, so a past bull market doesn't make short puts look
    free (GUESS: sensible default). ``vol_scale`` rescales moves to a target
    annual vol, e.g. your realized-vol forecast."""
    c = np.asarray(closes, dtype=float)
    h = max(1, int(round(dte * 252 / 365)))
    if len(c) <= h + 20:
        raise ValueError(f"need more than {h + 20} closes for a {dte}-day horizon")
    lr = np.log(c[h:] / c[:-h])
    if demean:
        lr = lr - lr.mean() + drift * h / 252
    if vol_scale is not None:
        daily = np.diff(np.log(c)).std(ddof=1) * math.sqrt(252)
        if daily > 0:
            m = lr.mean()
            lr = m + (lr - m) * vol_scale / daily
    draws = np.random.default_rng(seed).choice(lr, size=n, replace=True)
    return s0 * np.exp(draws)


# ----------------------------------------------------------------------------- Kelly
def kelly_fraction(r: np.ndarray, weights: np.ndarray | None = None, cap: float = 0.999) -> float:
    """f* = argmax_f E[log(1 + f R)], R = outcome per $1 risked (R >= -1).
    f* is the share of equity to put *at risk* (max loss). 0 if E[R] <= 0."""
    r = np.asarray(r, dtype=float)
    w = np.full(len(r), 1 / len(r)) if weights is None else np.asarray(weights) / np.sum(weights)
    if (w * r).sum() <= 0:
        return 0.0
    lo = float(r.min())
    hi = min(cap, 0.999 / -lo) if lo < 0 else cap  # never allow a bet that can wipe out equity

    def neg(f):
        return -float((w * np.log1p(f * r)).sum())

    res = optimize.minimize_scalar(neg, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-6})
    return float(res.x)


def binary_kelly(p_win: float, win: float, loss: float) -> float:
    """Closed form for two outcomes: f* = p/L - q/W with W, L per $1 at risk.
    With R scaled so a loss is -1: f* = p - q / b, b = win/loss."""
    if loss <= 0 or win <= 0:
        return 0.0
    b = win / loss
    return max(0.0, p_win - (1 - p_win) / b)


def drawdown_probability(kelly_multiple: float, drawdown: float) -> float:
    """Chance equity ever falls to (1 - drawdown) of its peak when betting
    ``kelly_multiple`` x Kelly, continuous approximation: x^(2/k - 1),
    x = 1 - drawdown. Full Kelly: 50% chance of halving; half Kelly: 12.5%."""
    k = kelly_multiple
    if k <= 0:
        return 0.0
    if k >= 2:
        return 1.0
    return float((1 - drawdown) ** (2 / k - 1))


def growth_vs_kelly(kelly_multiple: float) -> float:
    """Share of the maximum growth rate earned at k x Kelly: k(2 - k)."""
    return float(kelly_multiple * (2 - kelly_multiple))


# ----------------------------------------------------------------------------- one trade
@dataclass
class TradeDecision:
    spec: TradeSpec
    equity: float
    ev: float
    ev_market: float
    std: float
    prob_profit: float
    prob_max_loss: float
    avg_win: float
    avg_loss: float
    cvar_5: float
    kelly: float
    kelly_multiple: float
    max_risk_pct: float
    contracts: int
    risk_dollars: float
    reasons: list[str] = field(default_factory=list)

    @property
    def ev_per_dollar_risked(self) -> float:
        return self.ev / self.spec.max_loss if self.spec.max_loss and math.isfinite(self.spec.max_loss) else float("nan")

    @property
    def take(self) -> bool:
        return self.contracts > 0

    def to_dict(self) -> dict:
        s = self.spec
        return {
            "name": s.name, "contracts": self.contracts, "net_premium": s.net_premium, "fees": s.fees,
            "max_loss": s.max_loss, "max_gain": s.max_gain, "breakevens": s.breakevens,
            "ev": self.ev, "ev_market": self.ev_market, "ev_per_dollar_risked": self.ev_per_dollar_risked,
            "std": self.std, "prob_profit": self.prob_profit, "prob_max_loss": self.prob_max_loss,
            "avg_win": self.avg_win, "avg_loss": self.avg_loss, "cvar_5": self.cvar_5,
            "kelly": self.kelly, "kelly_multiple": self.kelly_multiple, "risk_dollars": self.risk_dollars,
            "risk_pct": self.risk_dollars / self.equity if self.equity else 0.0,
        }

    def explain(self) -> str:
        s = self.spec
        ml = "unlimited" if not math.isfinite(s.max_loss) else f"${s.max_loss:,.0f}"
        mg = "unlimited" if not math.isfinite(s.max_gain) else f"${s.max_gain:,.0f}"
        lines = [
            f"{s.name}: {s.dte} DTE, spot {s.underlying:.2f}, per unit: premium {s.net_premium:+,.0f}, fees ${s.fees:.2f}",
            f"  payoff at expiry: max gain {mg}, max loss {ml}, breakevens {s.breakevens}",
            f"  EV (your distribution)  = E[P&L] = ${self.ev:+,.2f} per unit  "
            f"(P(profit) {self.prob_profit:.1%}, avg win ${self.avg_win:,.0f}, avg loss ${self.avg_loss:,.0f})",
            f"  EV (market-implied)     = ${self.ev_market:+,.2f} per unit; edge = ${self.ev - self.ev_market:+,.2f} "
            f"comes only from your view differing from the price",
            f"  EV per $1 at risk       = {self.ev_per_dollar_risked:+.3f}; std ${self.std:,.0f}; "
            f"worst-5% average ${self.cvar_5:,.0f}; P(max loss) {self.prob_max_loss:.1%}",
            f"  Kelly f* = argmax E[log(1 + f R)], R = P&L / max loss  ->  f* = {self.kelly:.2%} of equity at risk",
            f"  size = min({self.kelly_multiple:g} x f*, cap {self.max_risk_pct:.1%}) x equity ${self.equity:,.0f} / max loss "
            f"-> {self.contracts} contract(s), ${self.risk_dollars:,.0f} at risk ({self.risk_dollars / self.equity:.2%})",
        ]
        if self.contracts > 0 and self.kelly > 0:
            k_eff = min(1.99, (self.risk_dollars / self.equity) / self.kelly)
            lines.append(f"  at {k_eff:.2f} x Kelly: ~{growth_vs_kelly(k_eff):.0%} of max growth, "
                         f"P(ever -50% from peak) ~ {drawdown_probability(k_eff, 0.5):.1%}")
        lines += [f"  note: {r}" for r in self.reasons]
        return "\n".join(lines)


def evaluate_trade(spec: TradeSpec, equity: float, real_world: np.ndarray, market: np.ndarray | None = None,
                   kelly_multiple: float = 0.5, max_risk_pct: float = 0.05, min_ev_per_risk: float = 0.0) -> TradeDecision:
    """Score and size one trade.

    real_world: samples of S_T you believe (``empirical_terminal`` or
        ``lognormal_terminal`` with your vol forecast).
    market: samples of S_T implied by prices (``lognormal_terminal`` with IV
        and drift = risk-free); used only to report the edge.
    kelly_multiple: fraction of Kelly to bet (1/2 is standard; GUESS).
    max_risk_pct: hard cap on max loss per trade as a share of equity.
    """
    pnl = spec.pnl(real_world)
    ev = float(pnl.mean())
    ev_mkt = float(spec.pnl(market).mean()) if market is not None else float("nan")
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    tail = np.sort(pnl)[: max(1, len(pnl) // 20)]
    ml = spec.max_loss
    reasons = []
    if not math.isfinite(ml):
        k, contracts, risk = 0.0, 0, 0.0
        reasons.append("unlimited max loss: not sized; add a long wing to define the risk")
    elif ml <= 0:
        k, contracts, risk = 0.0, 0, 0.0
        reasons.append("no possible loss after fees: arbitrage or bad quotes; check the chain")
    else:
        k = kelly_fraction(pnl / ml)
        frac = min(kelly_multiple * k, max_risk_pct)
        contracts = int(math.floor(frac * equity / ml))
        if ev / ml <= min_ev_per_risk:
            reasons.append(f"EV per $ risked {ev / ml:+.3f} is not above the {min_ev_per_risk:+.3f} hurdle: skip")
            contracts = 0
        elif contracts == 0:
            reasons.append("positive EV, but one contract would risk more than the allowed fraction of equity")
        if kelly_multiple * k > max_risk_pct and contracts > 0:
            reasons.append(f"capped at {max_risk_pct:.1%} of equity (Kelly multiple asked {kelly_multiple * k:.1%})")
        risk = contracts * ml
    reasons.append("assumes hold to expiry; use TradeStats on backtest trades for managed exits")
    return TradeDecision(
        spec=spec, equity=equity, ev=ev, ev_market=ev_mkt, std=float(pnl.std()),
        prob_profit=float((pnl > 0).mean()),
        prob_max_loss=float((pnl <= -ml + 1e-6).mean()) if math.isfinite(ml) else float("nan"),
        avg_win=float(wins.mean()) if len(wins) else 0.0, avg_loss=float(losses.mean()) if len(losses) else 0.0,
        cvar_5=float(tail.mean()), kelly=k, kelly_multiple=kelly_multiple, max_risk_pct=max_risk_pct,
        contracts=contracts, risk_dollars=risk, reasons=reasons,
    )


# ----------------------------------------------------------------------------- many trades
@dataclass
class TradeStats:
    """Is the expected dollar return per trade really positive, and how big
    can the trades be? Works on any list of closed-trade P&Ls.

    pnl: dollars per trade, net of fees.
    risk: dollars at risk per trade (max loss), if known; else ``equity_at_entry``
        is used so that R is the return on the account.
    """

    pnl: np.ndarray
    risk: np.ndarray

    @classmethod
    def from_result(cls, result, risk: list[float] | None = None) -> "TradeStats":
        """From an engine BacktestResult. Without ``risk``, R = P&L / equity at entry."""
        pnl = np.array([t.pnl for t in result.trades], dtype=float)
        if risk is not None:
            return cls(pnl, np.asarray(risk, dtype=float))
        times = np.array(result.times, dtype="datetime64[ns]")
        eq = np.asarray(result.equity, dtype=float)
        ent = np.array([t.entry_time for t in result.trades], dtype="datetime64[ns]")
        idx = np.clip(np.searchsorted(times, ent, side="right") - 1, 0, len(eq) - 1)
        return cls(pnl, eq[idx])

    @property
    def r(self) -> np.ndarray:
        return self.pnl / self.risk

    def summary(self, n_boot: int = 5000, seed: int = 0) -> dict:
        x = self.pnl
        n = len(x)
        if n < 2:
            return {"trades": n, "note": "need at least 2 trades"}
        mean, sd = x.mean(), x.std(ddof=1)
        se = sd / math.sqrt(n)
        t = mean / se if se > 0 else 0.0
        rng = np.random.default_rng(seed)
        boot = x[rng.integers(0, n, size=(n_boot, n))].mean(1)
        wins, losses = x[x > 0], x[x <= 0]
        k = kelly_fraction(self.r, cap=1e6)
        # haircut: Kelly on returns shifted down to the lower 95% bound of the mean
        r_lcb = self.r - (self.r.mean() - np.quantile(boot / self.risk.mean(), 0.05))
        k_lcb = kelly_fraction(r_lcb, cap=1e6)
        return {
            "trades": n,
            "win_rate": float((x > 0).mean()),
            "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "payoff_ratio": float(wins.mean() / -losses.mean()) if len(wins) and len(losses) and losses.mean() < 0 else float("inf"),
            "expectancy": float(mean),
            "expectancy_se": float(se),
            "t_stat": float(t),
            "p_ev_positive": float(st.t.cdf(t, df=n - 1)),
            "expectancy_ci95": (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))),
            "kelly_multiplier": k,  # optimal scale vs the R definition (see class doc)
            "kelly_multiplier_lcb": k_lcb,
            "trades_needed_for_95pct": int(math.ceil((1.645 * sd / mean) ** 2)) if mean > 0 else None,
        }

    def monte_carlo(self, scale: float = 1.0, n_trades: int | None = None, n_paths: int = 5000, seed: int = 0) -> dict:
        """Resample trade returns (R x scale, compounded) to show the spread of
        outcomes and drawdowns over the next ``n_trades``."""
        r = self.r * scale
        n_trades = n_trades or len(r)
        rng = np.random.default_rng(seed)
        paths = np.cumprod(1 + np.clip(r[rng.integers(0, len(r), (n_paths, n_trades))], -0.999, None), axis=1)
        peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), paths], axis=1), axis=1)[:, 1:]
        mdd = (paths / peak - 1).min(1)
        final = paths[:, -1]
        return {
            "median_final": float(np.median(final)), "p5_final": float(np.quantile(final, 0.05)),
            "p95_final": float(np.quantile(final, 0.95)), "p_loss": float((final < 1).mean()),
            "median_max_drawdown": float(np.median(mdd)), "p5_max_drawdown": float(np.quantile(mdd, 0.05)),
            "p_drawdown_over_30pct": float((mdd < -0.3).mean()),
        }

    def explain(self) -> str:
        s = self.summary()
        if "note" in s:
            return s["note"]
        lo, hi = s["expectancy_ci95"]
        lines = [
            f"{s['trades']} trades: win rate {s['win_rate']:.1%}, avg win ${s['avg_win']:,.0f}, avg loss ${s['avg_loss']:,.0f}",
            f"  expectancy E = p*W + (1-p)*L = ${s['expectancy']:+,.2f} per trade, 95% CI [${lo:+,.0f}, ${hi:+,.0f}]",
            f"  t = E / (s/sqrt(n)) = {s['t_stat']:.2f}  ->  P(true EV > 0) = {s['p_ev_positive']:.1%}",
        ]
        if s["trades_needed_for_95pct"]:
            lines.append(f"  trades needed to show EV > 0 at 95%: about {s['trades_needed_for_95pct']}")
        lines.append(f"  Kelly scale on current size: {s['kelly_multiplier']:.2f}x "
                     f"(using the CI lower bound: {s['kelly_multiplier_lcb']:.2f}x)")
        return "\n".join(lines)


def ev_calibration(predicted_ev, realized_pnl) -> dict:
    """Did trades earn what the model promised? Pair each taken trade's
    predicted dollar EV (EV per unit x contracts) with its realized P&L.

    If realized falls short of predicted with a large negative t, the EV
    model is too optimistic: shrink its inputs before trusting its sizes.
    """
    p = np.asarray(predicted_ev, dtype=float)
    r = np.asarray(realized_pnl, dtype=float)
    n = min(len(p), len(r))
    p, r = p[:n], r[:n]
    if n < 2:
        return {"trades": n, "note": "need at least 2 trades"}
    d = r - p
    se = d.std(ddof=1) / math.sqrt(n)
    t = d.mean() / se if se > 0 else 0.0
    return {
        "trades": n,
        "predicted_mean": float(p.mean()),
        "realized_mean": float(r.mean()),
        "shortfall_mean": float(d.mean()),
        "t_stat": float(t),
        "p_model_too_optimistic": float(st.t.cdf(-t, df=n - 1)) if t < 0 else float(1 - st.t.cdf(t, df=n - 1)),
        "realized_over_predicted": float(r.sum() / p.sum()) if abs(p.sum()) > 1e-9 else float("nan"),
    }
