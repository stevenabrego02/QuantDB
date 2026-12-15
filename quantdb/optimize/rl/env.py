"""Gymnasium environment: an agent allocates capital across strategy sleeves.

Why sleeves rather than raw option orders: each sleeve is a full strategy
run through the backtester (with its own fills, fees, assignment and
margin), so the agent learns *when to run which strategy and how big*,
which is where most of the edge in regime-switching is, while the hard
microstructure stays inside the engine. An agent that places individual
option orders needs a steppable engine (planned upgrade).

Timing, to avoid look-ahead: at the close of day t the agent sees features
known at t and picks weights; those weights earn the sleeve returns of
day t+1, minus turnover costs.

Reward choices (``reward=``):
- "log":  log(1 + r_net). Maximizes expected log growth (Kelly). This is
          the right target for compounding capital. Maximizing raw expected
          return instead rewards leverage up to ruin.
- "return": r_net (raw expected return, what was literally asked; use with
          a leverage cap).
- "mean_var": r_net - risk_aversion * r_net^2.
- "dsr": differential Sharpe ratio (Moody & Saffell 2001), an online Sharpe.
A drawdown penalty can be added to any of them.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


@dataclass
class FeatureScaler:
    """z-score fitted on the training window only (no test leakage)."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: pd.DataFrame) -> "FeatureScaler":
        return cls(X.mean().values, X.std(ddof=0).replace(0, 1).fillna(1).values)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -5, 5)


class StrategyAllocationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        sleeve_returns: pd.DataFrame,
        features: pd.DataFrame,
        start=None,
        end=None,
        scaler: FeatureScaler | None = None,
        episode_len: int | None = 252,
        reward: str = "log",
        risk_aversion: float = 2.0,
        drawdown_penalty: float = 0.0,
        max_drawdown_stop: float = 0.5,
        cost_bps: float = 10.0,
        max_leverage: float = 1.0,
        include_cash: bool = True,
        cash_rate: float = 0.04,
        discrete: bool = False,
        decision_every: int = 1,
        seed: int | None = None,
    ):
        super().__init__()
        idx = sleeve_returns.index.intersection(features.index)
        if start is not None:
            idx = idx[idx >= pd.Timestamp(start)]
        if end is not None:
            idx = idx[idx <= pd.Timestamp(end)]
        if len(idx) < 3:
            raise ValueError("not enough overlapping dates for the env window")
        self.dates = idx
        self.R = sleeve_returns.loc[idx].fillna(0.0).values.astype(np.float64)
        self.F_raw = features.loc[idx].ffill().fillna(0.0)
        self.scaler = scaler or FeatureScaler.fit(self.F_raw)
        self.F = self.scaler(self.F_raw.values).astype(np.float32)
        self.sleeves = list(sleeve_returns.columns)
        self.K = len(self.sleeves) + (1 if include_cash else 0)
        self.include_cash = include_cash
        self.cash_daily = cash_rate / 252  # T-bill yield on the cash sleeve (GUESS 4%/yr)
        self.episode_len = episode_len if episode_len and episode_len < len(idx) - 1 else len(idx) - 1
        self.reward_kind = reward
        self.risk_aversion = risk_aversion
        self.drawdown_penalty = drawdown_penalty
        self.max_dd_stop = max_drawdown_stop
        self.cost = cost_bps / 1e4
        self.max_leverage = max_leverage
        self.discrete = discrete
        self.decision_every = max(1, int(decision_every))  # rebalance only every k days; hold in between

        obs_dim = self.F.shape[1] + self.K + 1  # features, current weights, drawdown
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.K) if discrete else spaces.Box(-5.0, 5.0, shape=(self.K,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    # -- helpers --------------------------------------------------------
    def action_to_weights(self, action) -> np.ndarray:
        if self.discrete:
            w = np.zeros(self.K)
            w[int(action)] = 1.0
        else:
            a = np.asarray(action, dtype=np.float64)
            e = np.exp(a - a.max())
            w = e / e.sum()
        return w * self.max_leverage

    def _obs(self) -> np.ndarray:
        dd = self.equity / self.peak - 1.0
        return np.concatenate([self.F[self.t], self.w.astype(np.float32), [np.float32(dd)]]).astype(np.float32)

    # -- gym API ----------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        full = bool(options and options.get("full"))
        max_start = len(self.dates) - 1 - self.episode_len
        self.t0 = 0 if full or max_start <= 0 else int(self._rng.integers(0, max_start + 1))
        self.t = self.t0
        self.t_end = len(self.dates) - 1 if full else self.t0 + self.episode_len
        self.w = np.zeros(self.K)
        if self.include_cash:
            self.w[-1] = 1.0
        self.equity, self.peak = 1.0, 1.0
        self._A, self._B = 0.0, 0.0  # DSR moving moments
        return self._obs(), {"date": self.dates[self.t]}

    def step(self, action):
        if (self.t - self.t0) % self.decision_every == 0 or self.w.sum() == 0:
            w_new = self.action_to_weights(action)
        else:
            w_new = self.w.copy()
        turnover = float(np.abs(w_new - self.w).sum())
        self.t += 1
        sleeve_r = self.R[self.t]
        gross = float(w_new[: len(self.sleeves)] @ sleeve_r)
        if self.include_cash:
            gross += float(w_new[-1]) * self.cash_daily
        r = gross - self.cost * turnover
        r = max(r, -0.999)
        self.equity *= 1.0 + r
        self.peak = max(self.peak, self.equity)
        dd = self.equity / self.peak - 1.0
        # weights drift with returns before next rebalance
        grown = w_new.copy()
        grown[: len(self.sleeves)] *= 1.0 + sleeve_r
        tot = grown.sum()
        self.w = grown / tot * w_new.sum() if tot > 0 else w_new

        reward = self._reward(r) - self.drawdown_penalty * max(0.0, -dd) ** 2
        terminated = dd <= -self.max_dd_stop
        truncated = self.t >= self.t_end
        info = {"date": self.dates[self.t], "ret": r, "gross": gross, "turnover": turnover,
                "equity": self.equity, "weights": w_new}
        return self._obs(), float(reward), bool(terminated), bool(truncated), info

    def _reward(self, r: float) -> float:
        k = self.reward_kind
        if k == "log":
            return float(np.log1p(r))
        if k == "return":
            return r
        if k == "mean_var":
            return r - self.risk_aversion * r * r
        if k == "dsr":
            eta = 1 / 63
            dA, dB = r - self._A, r * r - self._B
            var = self._B - self._A ** 2
            d = (self._B * dA - 0.5 * self._A * dB) / (var ** 1.5) if var > 1e-12 else 0.0
            self._A += eta * dA
            self._B += eta * dB
            return float(np.clip(d, -10, 10) * 1e-2)
        raise ValueError(f"unknown reward {k!r}")


def make_features(mkt: pd.DataFrame) -> pd.DataFrame:
    """Market-state features from an underlying (close, optional iv).
    All are backward-looking, so they are known at each day's close."""
    c = mkt["close"]
    r = np.log(c).diff()
    f = pd.DataFrame(index=mkt.index)
    f["ret_1"] = r
    f["ret_5"] = r.rolling(5).sum()
    f["ret_21"] = r.rolling(21).sum()
    f["rv_5"] = r.rolling(5).std() * np.sqrt(252)
    f["rv_21"] = r.rolling(21).std() * np.sqrt(252)
    f["trend_50_200"] = c.rolling(50).mean() / c.rolling(200, min_periods=50).mean() - 1
    f["dist_high_63"] = c / c.rolling(63).max() - 1
    if "iv" in mkt:
        iv = mkt["iv"]
        f["iv"] = iv
        f["vrp"] = iv - f["rv_21"]
        lo, hi = iv.rolling(252, min_periods=20).min(), iv.rolling(252, min_periods=20).max()
        f["iv_rank"] = (iv - lo) / (hi - lo).replace(0, np.nan)
        f["iv_chg_5"] = iv.diff(5)
    return f.ffill().fillna(0.0)


def time_splits(index: pd.Index, train: float = 0.6, val: float = 0.2, gap_days: int = 21) -> dict:
    """Chronological train / validation / test windows with a gap between
    each, so the agent is tuned on train, selected on val, and judged once on
    test. Never shuffle time series."""
    n = len(index)
    a = int(n * train)
    b = int(n * (train + val))
    return {
        "train": (index[0], index[a - 1]),
        "val": (index[min(a + gap_days, n - 1)], index[b - 1]),
        "test": (index[min(b + gap_days, n - 1)], index[-1]),
    }


def build_sleeves(runner, sleeves: dict, start, end) -> pd.DataFrame:
    """Run each sleeve through a Runner (EngineRunner for real backtests).

    ``sleeves``: {name: (strategy, params)}. Returns dates x sleeves.
    Tip: pick each sleeve's params on the training window only (e.g. with
    walk_forward or a sweep), or the sleeves themselves leak test data.
    """
    cols = {}
    for name, (strategy, params) in sleeves.items():
        cols[name] = runner.run(strategy, params, start, end).returns
    return pd.DataFrame(cols).fillna(0.0)
