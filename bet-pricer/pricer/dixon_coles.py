"""Dixon-Coles score model, fitted to market prices rather than results.

Home goals ~ Poisson(lam), away goals ~ Poisson(mu), with the
Dixon-Coles correction tau() on the four low scores (0-0, 1-0, 0-1,
1-1). rho < 0 adds probability to 0-0 and 1-1 and takes it from 1-0
and 0-1, the known weakness of independent Poisson.

We choose lam and mu (and rho, when the data can identify it) so that
the model reproduces the de-vigged reference markets as closely as
possible. Every same-match combination is then priced by summing the
score grid over the scores where ALL legs win. Multiplying the legs
together would assume independence, which is wrong within a match.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import poisson

from .errors import CannotPrice, InputError

RHO_FIT_BOUNDS = (-0.25, 0.15)


def score_grid(lam: float, mu: float, rho: float, max_goals: int = 15) -> np.ndarray:
    """P(home = h, away = a) for h, a in 0..max_goals. Rows = home goals."""
    k = np.arange(max_goals + 1)
    g = np.outer(poisson.pmf(k, lam), poisson.pmf(k, mu))
    g[0, 0] *= 1 - lam * mu * rho
    g[0, 1] *= 1 + lam * rho
    g[1, 0] *= 1 + mu * rho
    g[1, 1] *= 1 - rho
    g = np.clip(g, 0.0, None)   # tau can go negative for silly params; the fit avoids them
    return g / g.sum()


def axes(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(n), np.arange(n), indexing="ij")


def _components(line: float) -> list[float]:
    """Split an Asian line into its halves: 2.75 -> [2.5, 3.0]; 2.5 -> [2.5]."""
    q = line * 4
    if abs(q - round(q)) > 1e-9:
        raise InputError(f"line {line} is not a multiple of 0.25")
    if round(q) % 2 == 1:   # quarter line
        return [line - 0.25, line + 0.25]
    return [line]


def asian_over_share(grid: np.ndarray, x: np.ndarray, line: float) -> float:
    """Model equivalent of a de-vigged two-way 'X over line' price.

    For half lines this is just P(X > line). For whole and quarter lines
    the stake can be refunded (push), and the fair two-way probability is
    wins / (wins + losses) summed over the line's halves. That's exactly
    what margin removal on a two-way Asian price gives you.
    """
    win = sum(grid[x > l].sum() for l in _components(line))
    lose = sum(grid[x < l].sum() for l in _components(line))
    if win + lose <= 0:
        return 0.5
    return float(win / (win + lose))


Target = tuple[str, Callable[[np.ndarray], float], float]   # (label, model fn, market prob)


@dataclass
class Fit:
    lam: float
    mu: float
    rho: float
    rho_fitted: bool
    grid: np.ndarray
    residuals: list[tuple[str, float, float]]   # (label, model, market)
    max_err_pp: float


def fit(targets: list[Target], rho: float | None, max_goals: int = 15) -> Fit:
    """Least-squares fit. rho=None means fit rho too (needs enough markets)."""
    if not targets:
        raise CannotPrice("no reference markets to fit the model to")
    n = max_goals + 1

    def unpack(x):
        lam, mu = math.exp(x[0]), math.exp(x[1])
        r = float(x[2]) if rho is None else rho
        return lam, mu, r

    def resid(x):
        g = score_grid(*unpack(x), max_goals)
        return np.array([fn(g) - t for _, fn, t in targets])

    lo = [math.log(0.05), math.log(0.05)]
    hi = [math.log(6.0), math.log(6.0)]
    if rho is None:
        lo.append(RHO_FIT_BOUNDS[0])
        hi.append(RHO_FIT_BOUNDS[1])

    best = None
    for l0, m0 in [(1.4, 1.1), (1.0, 1.0), (2.2, 0.8), (0.8, 2.2)]:
        x0 = [math.log(l0), math.log(m0)] + ([-0.05] if rho is None else [])
        r = least_squares(resid, x0, bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if best is None or r.cost < best.cost:
            best = r
    lam, mu, r = unpack(best.x)
    g = score_grid(lam, mu, r, max_goals)
    res = [(label, fn(g), t) for label, fn, t in targets]
    max_err = max(abs(m - t) for _, m, t in res) * 100
    assert g.shape == (n, n)
    return Fit(lam, mu, r, rho is None, g, res, max_err)
