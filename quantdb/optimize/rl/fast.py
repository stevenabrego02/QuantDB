"""Vectorized simulator and trainer for the discrete allocator.

Same rules as ``StrategyAllocationEnv(discrete=True, include_cash=False)`` (a test checks they
agree), but a whole population of linear policies is stepped at once with numpy, so the
cross-entropy method trains in seconds instead of hours. Use it for walk-forward research
where the agent is retrained in every fold.

Policy: logits = obs @ W + b, action = argmax (hold one sleeve at a time). Because logits are
linear in the weights, averaging the weights of several trained seeds is the same as averaging
their logits: that is the ensemble used to reduce variance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DiscreteSim:
    F: np.ndarray  # (T, n_features), already scaled
    R: np.ndarray  # (T, K) sleeve daily returns
    cost: float = 0.0075  # fraction of equity per unit turnover (switching = 2 units)
    decision_every: int = 21
    max_dd_stop: float = 1.0  # 1.0 = never stop

    @property
    def K(self) -> int:
        return self.R.shape[1]

    @property
    def obs_dim(self) -> int:
        return self.F.shape[1] + self.K + 1

    @property
    def dim(self) -> int:
        return self.obs_dim * self.K + self.K

    def split(self, thetas: np.ndarray):
        P = thetas.shape[0]
        W = thetas[:, : self.obs_dim * self.K].reshape(P, self.obs_dim, self.K)
        b = thetas[:, self.obs_dim * self.K:]
        return W, b

    def run(self, thetas: np.ndarray, t0: int, t1: int, record: bool = False):
        """Step policies from day t0 to t1 (actions at t earn R[t+1]).
        Returns total log growth per policy and, if ``record``, daily returns and actions."""
        thetas = np.atleast_2d(thetas)
        P, K, nf = thetas.shape[0], self.K, self.F.shape[1]
        W, b = self.split(thetas)
        Wf, Wp, Wd = W[:, :nf, :], W[:, nf:nf + K, :], W[:, nf + K, :]
        pos = np.full(P, -1)
        eq, peak = np.ones(P), np.ones(P)
        logsum = np.zeros(P)
        alive = np.ones(P, bool)
        rets = np.zeros((t1 - t0, P)) if record else None
        acts = np.zeros((t1 - t0, P), int) if record else None
        rows = np.arange(P)
        for i, t in enumerate(range(t0, t1)):
            if i % self.decision_every == 0 or (pos < 0).any():
                dd = eq / peak - 1.0
                logits = np.einsum("f,pfk->pk", self.F[t], Wf) + b + Wd * dd[:, None]
                held = pos >= 0
                if held.any():
                    logits[held] += Wp[rows[held], pos[held], :]
                a = logits.argmax(1)
                if i % self.decision_every != 0:
                    a = np.where(pos < 0, a, pos)
            else:
                a = pos
            turnover = np.where(a != pos, np.where(pos >= 0, 2.0, 1.0), 0.0)
            r = self.R[t + 1, a] - self.cost * turnover
            r = np.maximum(r, -0.999)
            r = np.where(alive, r, 0.0)
            eq *= 1.0 + r
            peak = np.maximum(peak, eq)
            logsum += np.log1p(r)
            alive &= (eq / peak - 1.0) > -self.max_dd_stop
            pos = a
            if record:
                rets[i], acts[i] = r, a
        return (logsum, rets, acts) if record else logsum


def train_cem_fast(sim: DiscreteSim, train: tuple[int, int], val: tuple[int, int] | None = None,
                   episode_len: int = 252, iterations: int = 30, population: int = 64, elite_frac: float = 0.2,
                   episodes: int = 8, init_std: float = 0.5, l2: float = 0.01, seed: int = 0) -> tuple[np.ndarray, list]:
    """Cross-entropy method. Fitness = mean log growth over ``episodes`` random windows of the
    training range (same windows for every candidate in an iteration) minus an L2 penalty that
    keeps the policy simple. With ``val``, returns the iteration mean that did best on val."""
    rng = np.random.default_rng(seed)
    a, z = train
    L = min(episode_len, z - a - 1)
    mu, sd = np.zeros(sim.dim), np.full(sim.dim, init_std)
    n_elite = max(2, int(population * elite_frac))
    best, best_val, hist = mu.copy(), -np.inf, []
    for it in range(iterations):
        starts = rng.integers(a, max(a + 1, z - L), size=episodes)
        th = mu + sd * rng.standard_normal((population, sim.dim))
        fit = np.mean([sim.run(th, s, s + L) for s in starts], axis=0) - l2 * (th ** 2).sum(1)
        elite = th[np.argsort(-fit)[:n_elite]]
        mu = elite.mean(0)
        sd = elite.std(0) + 0.05 * (1 - it / iterations)
        row = {"iter": it, "train": float(fit.mean())}
        if val is not None:
            v = float(sim.run(mu[None], val[0], val[1])[0])
            row["val"] = v
            if v > best_val:
                best_val, best = v, mu.copy()
        else:
            best = mu.copy()
        hist.append(row)
    return best, hist


def train_ensemble(sim: DiscreteSim, train, val=None, seeds=(0, 1, 2, 3, 4), **kw) -> np.ndarray:
    """Average weights of several seeds (= averaging their logits)."""
    return np.mean([train_cem_fast(sim, train, val, seed=s, **kw)[0] for s in seeds], axis=0)
