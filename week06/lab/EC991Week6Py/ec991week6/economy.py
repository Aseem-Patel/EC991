from collections import namedtuple
from typing import NamedTuple

import numpy as np
from numba import njit

from .markov import stationary, tauchen

Setup = namedtuple("Setup", "z logz F g n")


# >>> Economy
class Economy(NamedTuple):
    """
    The parameters of the Hopenhayn-Rogerson economy (tutorial slides 5 to 10, 29 and 30).

    Firms produce y = z n^eta and pay the fixed cost c_f in units of output every period
    they produce. A firm that inherits m workers and chooses n pays the firing tax
    tau max{0, m - n} in units of labour, also when it exits (it fires everyone). Entry
    costs c_e workers. Firms discount by beta.
    The household's utility is ln C - A N, so C = 1 / (A p); we write D_bar = 1/A, so
    demand is C = D_bar / p as in week 5. The wage is the numeraire, w = 1.

    Log productivity is an AR(1), log z_{t+1} - logz_mean = rho (log z_t - logz_mean) + sigma eps,
    discretised by Tauchen with n_z points and width `m` standard deviations (the
    field `m` is this width, not inherited employment); entrants draw z from its
    invariant distribution. Employment lives on a grid of n_n points: 0, then n_n - 1
    points spaced evenly in log n between n_min and n_max.
    """
    eta: float = 2 / 3
    beta: float = 0.8
    c_e: float = 20.0
    c_f: float = 20.0
    tau: float = 0.1
    D_bar: float = 100.0
    rho: float = 0.9
    sigma: float = 0.2
    logz_mean: float = 1.0
    n_z: int = 101
    m: float = 4.0
    n_n: int = 500
    n_min: float = 0.1
    n_max: float = 8000.0
# <<< Economy


# >>> setup
def setup(eco):
    """
    The objects that stay fixed while the price is updated: the productivity grid z,
    the transition matrix F (F[i, j] = Pr(z_{t+1} = z_j | z_t = z_i)), the entrants'
    probabilities g, and the employment grid n, with n[0] = 0 (where entrants start).
    """
    # the productivity grid and transition matrix, by Tauchen around the mean
    logz, F = tauchen(eco.n_z, eco.rho, eco.sigma, mean=eco.logz_mean, m=eco.m)
    # entrants draw z from the invariant distribution of the chain
    g = stationary(F)
    # employment: zero, then n_n - 1 points evenly spaced in log n
    n = np.append(0.0, np.exp(np.linspace(np.log(eco.n_min), np.log(eco.n_max), eco.n_n - 1)))
    return Setup(np.exp(logz), logz, F, g, n)
# <<< setup


# >>> firing_cost
@njit(cache=True)
def firing_cost(n_new, n_old, tau):
    """
    The firing tax tau max{0, m - n}: a firm that inherits m = n_old workers and chooses
    n = n_new pays tau for each worker it lets go. Hiring is free.
    """
    return tau * max(0.0, n_old - n_new)
# <<< firing_cost
