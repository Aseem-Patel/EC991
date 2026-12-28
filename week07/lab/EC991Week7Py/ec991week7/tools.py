from typing import NamedTuple

import numpy as np
from numba import njit


# >>> asset_grid
def asset_grid(n_a, a_max, phi=0.0, nu=0.025):
    """
    The asset grid of week 4, from the borrowing limit a_1 = -phi to a_max, with
    growth-rate spacing: each gap is (1 + nu) times the one before, so the points
    bunch near the constraint, where the policy bends.
    """
    a_1 = -phi
    i = np.arange(n_a)
    return a_1 + (a_max - a_1) * ((1 + nu) ** i - 1) / ((1 + nu) ** (n_a - 1) - 1)
# <<< asset_grid


# >>> LinearInterp
@njit(cache=True)
def linear_eval(f, x):
    """The value at the number x of the `LinearInterp` f."""
    # the gap that holds x, or the end gap if x is outside the grid
    k = min(max(np.searchsorted(f.x, x, side="right") - 1, 0), len(f.x) - 2)
    return f.v[k] + (x - f.x[k]) / (f.x[k + 1] - f.x[k]) * (f.v[k + 1] - f.v[k])


class LinearInterp(NamedTuple):
    """
    LinearInterp(x, v): linear interpolation through the points (x_k, v_k), x increasing (week 3).
    Call it like a function, on a number or an array. Outside [x_1, x_n] it extends the
    end segments. Inside a compiled loop, write `linear_eval(f, x)` instead of `f(x)`.
    """
    x: np.ndarray
    v: np.ndarray

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        values = np.array([linear_eval(self, xi) for xi in x.ravel()]).reshape(x.shape)
        return values if x.ndim else float(values)
# <<< LinearInterp


# >>> bracket
@njit(cache=True)
def bracket(x, grid):
    """
    The index k and weight omega with x = omega grid[k] + (1 - omega) grid[k+1]: linear
    interpolation weights. x outside the grid is moved to the nearest end, so omega is
    always in [0, 1].
    """
    xc = min(max(x, grid[0]), grid[-1])
    k = min(max(np.searchsorted(grid, xc, side="right") - 1, 0), len(grid) - 2)
    return k, (grid[k + 1] - xc) / (grid[k + 1] - grid[k])
# <<< bracket


# >>> marginal_utility
@njit(cache=True)
def marginal_utility(c, gamma):
    """
    CRRA marginal utility u'(c) = c^(-gamma), as in week 4's EGM. gamma = 1 is log
    utility. Its inverse is `inverse_marginal_utility`.
    """
    return c ** (-gamma)


@njit(cache=True)
def inverse_marginal_utility(m, gamma):
    """The consumption at which marginal utility equals m: m^(-1/gamma)."""
    return m ** (-1 / gamma)
# <<< marginal_utility


# >>> young_weights
@njit(cache=True)
def young_weights(a_next, a):
    """
    Young's lottery from week 4: the index k with a[k] <= a' <= a[k+1], and the
    probability p = (a[k+1] - a') / (a[k+1] - a[k]) of going to the point below, so
    the mean of assets is preserved. A choice outside the grid goes to the nearest end.
    """
    if a_next <= a[0]:
        return 0, 1.0
    if a_next >= a[-1]:
        return len(a) - 2, 0.0
    k = np.searchsorted(a, a_next, side="right") - 1
    return k, (a[k + 1] - a_next) / (a[k + 1] - a[k])
# <<< young_weights


# >>> move_assets
@njit(cache=True)
def move_assets(mu, lam, g, a):
    """
    The first half of lambda_{t+1} = Q_t' lambda_t: the mass lam[i, j] at (a_i, y_j) moves to the
    two grid points around its choice g[i, j], by Young's lottery. Income has not
    moved yet; the second half, mu times the income transition, is one matrix product.
    mu is filled in place.
    """
    mu[:] = 0.0
    for j in range(lam.shape[1]):
        for i in range(lam.shape[0]):
            k, p = young_weights(g[i, j], a)
            # share p of the mass goes to the point below, the rest to the point above
            mu[k, j] += p * lam[i, j]
            mu[k + 1, j] += (1 - p) * lam[i, j]
# <<< move_assets


# >>> gini
def gini(a, m):
    """
    The Gini coefficient of wealth when mass m[k] holds a[k], a increasing: one minus
    twice the area under the Lorenz curve, by the trapezoid rule.
    """
    m = m / np.sum(m)
    # the wealth share of the poorest households up to each grid point: the Lorenz curve
    L = np.cumsum(a * m) / np.sum(a * m)
    area = np.sum(m * (L + np.append(0.0, L[:-1])) / 2)
    return 1 - 2 * area
# <<< gini


# >>> top_share
def top_share(a, m, x):
    """
    The share of wealth held by the richest fraction x of the population, when mass
    m[k] holds a[k], a increasing. Mass is taken from the top of the grid down; the
    last grid point is split if it straddles the cut.
    """
    m = m / np.sum(m)
    left, wealth = x, 0.0
    for k in reversed(range(len(a))):
        take = min(m[k], left)
        wealth += take * a[k]
        left -= take
        if left <= 0:
            break
    return wealth / np.sum(a * m)
# <<< top_share
