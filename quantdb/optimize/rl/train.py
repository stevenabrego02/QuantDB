"""Training and evaluating allocation agents.

Two trainers:
- ``train_cem``: cross-entropy method on a linear softmax policy. Pure
  numpy, trains in seconds on a laptop, hard to overfit (few weights).
  Good default and baseline.
- ``train_sb3``: PPO/SAC/A2C from stable-baselines3 (optional install:
  ``pip install stable-baselines3``; pulls in PyTorch).

Workflow that keeps test data clean:
  1. fit the feature scaler on train
  2. train on train, pick the best checkpoint/hyper-params on val
  3. evaluate ONCE on test against simple baselines
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .. import metrics as M
from .env import StrategyAllocationEnv


@dataclass
class LinearPolicy:
    """logits = obs @ W + b. Deterministic; the env softmaxes the logits."""

    W: np.ndarray
    b: np.ndarray

    @classmethod
    def from_flat(cls, theta: np.ndarray, obs_dim: int, n_act: int) -> "LinearPolicy":
        W = theta[: obs_dim * n_act].reshape(obs_dim, n_act)
        return cls(W, theta[obs_dim * n_act:])

    def __call__(self, obs: np.ndarray):
        return obs @ self.W + self.b

    def to_dict(self) -> dict:
        return {"W": self.W.tolist(), "b": self.b.tolist()}


def rollout(env: StrategyAllocationEnv, policy: Callable, full: bool = True, seed: int | None = None) -> dict:
    """Run one episode; returns daily net returns, weights and total reward."""
    obs, info = env.reset(seed=seed, options={"full": full})
    dates, rets, weights, total = [], [], [], 0.0
    done = False
    while not done:
        a = policy(obs)
        if env.discrete:
            a = int(np.argmax(a)) if np.ndim(a) else int(a)
        obs, rew, term, trunc, info = env.step(a)
        total += rew
        dates.append(info["date"])
        rets.append(info["ret"])
        weights.append(info["weights"])
        done = term or trunc
    cols = env.sleeves + (["cash"] if env.include_cash else [])
    return {
        "returns": pd.Series(rets, index=pd.DatetimeIndex(dates)),
        "weights": pd.DataFrame(weights, index=pd.DatetimeIndex(dates), columns=cols),
        "reward": total,
    }


def train_cem(
    train_env: StrategyAllocationEnv,
    val_env: StrategyAllocationEnv | None = None,
    iterations: int = 40,
    population: int = 48,
    elite_frac: float = 0.2,
    episodes_per_eval: int = 4,
    init_std: float = 0.5,
    l2: float = 1e-3,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[LinearPolicy, pd.DataFrame]:
    """Cross-entropy method. Each candidate is scored on several random
    training episodes (same seeds for every candidate in an iteration, so
    comparisons are fair). If ``val_env`` is given, the returned policy is
    the iteration mean that scored best on validation (early stopping)."""
    rng = np.random.default_rng(seed)
    obs_dim = train_env.observation_space.shape[0]
    n_act = train_env.K
    dim = obs_dim * n_act + n_act
    mu, sd = np.zeros(dim), np.full(dim, init_std)
    n_elite = max(2, int(population * elite_frac))
    history, best_val, best_theta = [], -np.inf, mu.copy()

    def score(theta, seeds, env, full=False):
        pol = LinearPolicy.from_flat(theta, obs_dim, n_act)
        tot = [rollout(env, pol, full=full, seed=int(s))["reward"] for s in seeds]
        return float(np.mean(tot)) - l2 * float(theta @ theta)

    for it in range(iterations):
        seeds = rng.integers(0, 2**31 - 1, episodes_per_eval)
        thetas = mu + sd * rng.standard_normal((population, dim))
        scores = np.array([score(t, seeds, train_env) for t in thetas])
        elite = thetas[np.argsort(-scores)[:n_elite]]
        mu = elite.mean(0)
        sd = elite.std(0) + 0.02 * (1 - it / iterations)  # noise floor, annealed
        row = {"iter": it, "train_mean": float(scores.mean()), "train_elite": float(np.sort(scores)[-n_elite:].mean())}
        if val_env is not None:
            v = score(mu, [0], val_env, full=True)
            row["val"] = v
            if v > best_val:
                best_val, best_theta = v, mu.copy()
        else:
            best_theta = mu.copy()
        history.append(row)
        if verbose:
            print(row)
    return LinearPolicy.from_flat(best_theta, obs_dim, n_act), pd.DataFrame(history)


def train_sb3(train_env: StrategyAllocationEnv, algo: str = "PPO", timesteps: int = 200_000, seed: int = 0, **kw):
    """Train a stable-baselines3 agent. Returns (model, policy_fn)."""
    try:
        import stable_baselines3 as sb3
    except ImportError as e:
        raise ImportError("pip install stable-baselines3 (needs PyTorch) to use train_sb3; "
                          "train_cem works without it") from e
    cls = getattr(sb3, algo)
    model = cls("MlpPolicy", train_env, seed=seed, verbose=0, **kw)
    model.learn(total_timesteps=timesteps)

    def policy(obs):
        a, _ = model.predict(obs, deterministic=True)
        return a

    return model, policy


def baselines(env: StrategyAllocationEnv, train_sleeve_returns: pd.DataFrame | None = None) -> dict[str, Callable]:
    """Simple policies the agent must beat: equal weight, all cash, and the
    best single sleeve chosen on training data only."""
    K = env.K
    out = {}

    def const(w):
        logits = np.log(np.maximum(np.asarray(w, float), 1e-9))
        return lambda obs: logits

    n = len(env.sleeves)
    eq = np.r_[np.full(n, 1.0 / n), [0.0] * (K - n)]
    out["equal_weight"] = const(eq)
    if env.include_cash:
        out["cash"] = const(np.r_[np.zeros(n), [1.0]])
    if train_sleeve_returns is not None:
        best = train_sleeve_returns.apply(M.log_growth).idxmax()
        w = np.zeros(K)
        w[env.sleeves.index(best)] = 1.0
        out[f"best_in_sample:{best}"] = const(w)
    return out


def evaluate(env: StrategyAllocationEnv, policies: dict[str, Callable]) -> pd.DataFrame:
    """Full-window rollouts of each policy; one row of stats per policy."""
    rows = {}
    for name, pol in policies.items():
        ro = rollout(env, pol, full=True)
        s = M.summarize(ro["returns"])
        s["avg_turnover"] = float(ro["weights"].diff().abs().sum(axis=1).mean())
        rows[name] = s
    cols = ["total_return", "cagr", "sharpe", "sortino", "max_drawdown", "log_growth", "cvar_5", "psr", "avg_turnover"]
    return pd.DataFrame(rows).T[cols]
