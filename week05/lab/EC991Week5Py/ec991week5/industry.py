from collections import namedtuple
from typing import NamedTuple

import numpy as np

from .markov import discretise_normal, stationary, tauchen

Setup = namedtuple("Setup", "z logz F g")
StaticDecisions = namedtuple("StaticDecisions", "n y pi")


# >>> Industry
class Industry(NamedTuple):
    """
    The parameters of the dynamic model (lecture slides 71 and 72):
    technology y = z n^eta; firms discount by beta; entry costs c_e and the per-period
    fixed cost c_f, both in units of labour; demand D(p) = D_bar / p; log productivity
    an AR(1), log z' - logz_mean = rho (log z - logz_mean) + sigma eps, discretised by
    Tauchen with n_z points and width m. The wage is the numeraire, w = 1.

    Entrants draw z from G. `entrants="invariant"` (the default) makes G the invariant
    distribution of the incumbents' chain; `entrants="lognormal"` draws log z from
    N(mu_g, sigma_g^2) instead.
    """
    eta: float = 2 / 3
    beta: float = 0.8
    c_e: float = 40.0
    c_f: float = 20.0
    D_bar: float = 100.0
    rho: float = 0.9
    sigma: float = 0.2
    logz_mean: float = 1.0
    n_z: int = 101
    m: float = 4.0
    entrants: str = "invariant"
    mu_g: float = 0.0
    sigma_g: float = 0.2
# <<< Industry


# >>> setup
def setup(ind):
    """
    The objects that stay fixed as the price is updated (slide 57): the productivity
    grid z, the transition matrix F (F[i, j] = Pr(z' = z_j | z = z_i)) and the
    entrants' probabilities g over the same grid.
    """
    logz, F = tauchen(ind.n_z, ind.rho, ind.sigma, mean=ind.logz_mean, m=ind.m)
    if ind.entrants == "invariant":
        g = stationary(F)
    elif ind.entrants == "lognormal":
        g = discretise_normal(logz, ind.mu_g, ind.sigma_g)
    else:
        raise ValueError('entrants must be "invariant" or "lognormal"')
    return Setup(np.exp(logz), logz, F, g)
# <<< setup


# >>> static_decisions
def static_decisions(p, z, eta, c_f, w=1.0):
    """
    The incumbent's static problem at price p (slides 44 and 45): pi = max_n p z n^eta - w n - w c_f.
    The first-order condition eta p z n^(eta-1) = w gives

        n = (eta p z / w)^(1/(1-eta)),   y = z n^eta,   pi = p y - w n - w c_f.

    Returns vectors n, y and pi over the grid z.
    """
    # labour from the first-order condition, at every grid point
    n = (eta * p * z / w) ** (1 / (1 - eta))
    # output, and profit after the wage bill and the fixed cost
    y = z * n**eta
    pi = p * y - w * n - w * c_f
    return StaticDecisions(n, y, pi)
# <<< static_decisions
