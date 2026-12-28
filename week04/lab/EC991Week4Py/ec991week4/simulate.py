from collections import namedtuple

import numpy as np
from numba import njit

from .interpolation import LinearInterp, linear_eval
from .markov import stationary

# >>> simulate_panel
Panel = namedtuple("Panel", "a j")


@njit(cache=True)
def panel_loop(assets, income, g, a, C, T, rng):
    n_y = C.shape[0]
    g_hat = [LinearInterp(a, g[:, j].copy()) for j in range(n_y)]
    for _ in range(T):
        for h in range(len(assets)):
            j = income[h]
            assets[h] = min(max(linear_eval(g_hat[j], assets[h]), a[0]), a[-1])
            income[h] = min(np.searchsorted(C[j], rng.random()), n_y - 1)


def simulate_panel(g, a, y, P, n_households=50_000, T=1000, seed=1):
    """
    Method 1 of slide 40, Monte Carlo: follow `n_households` households for `T` periods
    under the saving policy `g` on the grid `a`, with a' read off by linear
    interpolation and income drawn from P, and keep the final cross-section. Everyone
    starts at the borrowing limit with income drawn from the stationary distribution,
    so `T` must be long enough to forget that start. Returns each household's assets
    and the index of its income state, counted from 0. The compiled loop is `panel_loop`.
    """
    rng = np.random.default_rng(seed)
    C = np.cumsum(P, axis=1)
    C_pi = np.cumsum(stationary(P))
    assets = np.full(n_households, a[0])
    income = np.minimum(np.searchsorted(C_pi, rng.random(n_households)), len(y) - 1)
    panel_loop(assets, income, g, a, C, T, rng)
    return Panel(assets, income)
# <<< simulate_panel
