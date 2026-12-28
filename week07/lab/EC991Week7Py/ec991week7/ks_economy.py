from collections import namedtuple
from typing import NamedTuple

import numpy as np
from numba import njit

from .tools import asset_grid


# >>> KSEconomy
class KSEconomy(NamedTuple):
    """
    The Krusell-Smith economy of lecture slides 28 to 33. One period is a quarter.

      preferences   beta = 0.99, log utility (gamma = 1)
      firms         Y = Z K^alpha N^(1-alpha), alpha = 0.36, delta = 0.025
      aggregate     Z in (Z_l, Z_h) = (0.99, 1.01), P(Z' = Z | Z) = 0.875
      idiosyncratic y in (y_l, y_h) = (0.25, 1): unemployed and employed
      unemployment  pi(y_l | Z_l) = 0.10, pi(y_l | Z_h) = 0.04
      stay_unemployed[z, z'] = P(y' = y_l | Z' = Z_{z'}, y = y_l, Z = Z_z), slides 31 and 32

    Index 0 is always the low state: Z_l (recession) and y_l (unemployed).

    The numerical choices: the asset grid has n_a points from 0 to a_max with growth
    rate nu; the grid for aggregate capital has n_K points, evenly spaced over
    K_band = +-15% around the representative-agent steady state; the distribution
    lives on n_dist points (growth rate nu_dist); the simulation is T_sim quarters,
    the first T_burn of them discarded, with the random seed `seed`.
    """
    beta: float = 0.99
    gamma: float = 1.0
    alpha: float = 0.36
    delta: float = 0.025
    Z: np.ndarray = np.array([0.99, 1.01])
    y: np.ndarray = np.array([0.25, 1.0])
    u: np.ndarray = np.array([0.10, 0.04])
    p_ZZ: float = 0.875
    stay_unemployed: np.ndarray = np.array([[0.6, 0.25], [0.75, 1 / 3]])
    n_a: int = 100
    a_max: float = 500.0
    nu: float = 0.05
    n_K: int = 7
    K_band: float = 0.15
    n_dist: int = 1000
    nu_dist: float = 0.006
    T_sim: int = 11_000
    T_burn: int = 1_000
    seed: int = 2026
# <<< KSEconomy


# >>> employment_transitions
def employment_transitions(eco):
    """
    The 2 x 2 matrices P(y' | y, Z, Z'), stored as Py[j, j', z, z'] (slides 28 to 32).
    The unemployed rows are given. The employed rows follow from aggregate
    consistency (slide 33): the unemployed share tomorrow must be pi(y_l | Z'),

        u(Z') = P(y_l | y_l, Z, Z') u(Z) + P(y_l | y_h, Z, Z') (1 - u(Z)),

    which is one equation in the one unknown P(y_l | y_h, Z, Z').
    """
    u, stay_unemployed = eco.u, eco.stay_unemployed
    Py = np.zeros((2, 2, 2, 2), order="F")
    for z in range(2):
        for z_next in range(2):
            # the unemployed: given on slides 31 and 32
            p_ll = stay_unemployed[z, z_next]
            Py[0, :, z, z_next] = p_ll, 1 - p_ll
            # the employed: the job-loss probability that keeps the unemployment rate at u(Z')
            p_hl = (u[z_next] - p_ll * u[z]) / (1 - u[z])
            if not 0 <= p_hl <= 1:
                raise ValueError(f"no job-loss probability is consistent with u for z = {z}, z' = {z_next}")
            Py[1, :, z, z_next] = p_hl, 1 - p_hl
    return Py
# <<< employment_transitions


# >>> joint_transition
def joint_transition(eco):
    """
    The 4 x 4 matrix P(y', Z' | y, Z) = P(y' | y, Z, Z') P(Z' | Z) of slides 9, 10, 28 and 29,
    with the states in the order (y_l, Z_l), (y_h, Z_l), (y_l, Z_h), (y_h, Z_h). The
    code never builds it: it uses the two factors. It is here to look at and test.
    """
    PZ = np.array([[eco.p_ZZ, 1 - eco.p_ZZ], [1 - eco.p_ZZ, eco.p_ZZ]])
    Py = employment_transitions(eco)
    Pi = np.zeros((4, 4))
    for z in range(2):
        for j in range(2):
            for z_next in range(2):
                for j_next in range(2):
                    Pi[2 * z + j, 2 * z_next + j_next] = PZ[z, z_next] * Py[j, j_next, z, z_next]
    return Pi
# <<< joint_transition


# >>> ks_prices
@njit(cache=True)
def ks_prices(Z, K, N, eco):
    """
    Factor prices from the firm's first-order conditions (slides 5 and 6): the interest
    rate r = alpha Z (K/N)^(alpha-1) - delta, so the rental rate is r + delta, and the wage
    w = (1-alpha) Z (K/N)^alpha. Returns (R, w) with R = 1 + r.
    """
    alpha, delta = eco.alpha, eco.delta
    r = alpha * Z * (K / N) ** (alpha - 1) - delta
    w = (1 - alpha) * Z * (K / N) ** alpha
    return 1 + r, w
# <<< ks_prices


# >>> ks_setup
KSSetup = namedtuple("KSSetup", "PZ Py N K_ra Kgrid a a_dist")


def ks_setup(eco):
    """
    The objects that stay fixed while the forecasting rule is updated: P(Z' | Z) in
    PZ, P(y' | y, Z, Z') in Py, labour N(Z) = Sum_y y pi(y | Z) (it depends on Z only,
    slides 15 and 16), the representative-agent steady state K_ra, the grids for
    individual assets `a`, for aggregate capital `Kgrid`, and for the distribution
    `a_dist`.
    """
    beta, alpha, delta, y, u = eco.beta, eco.alpha, eco.delta, eco.y, eco.u
    PZ = np.array([[eco.p_ZZ, 1 - eco.p_ZZ], [1 - eco.p_ZZ, eco.p_ZZ]])
    Py = employment_transitions(eco)
    # labour: unemployed share u(Z) supply y_l each, the rest y_h
    N = u * y[0] + (1 - u) * y[1]
    # the representative agent's steady state at average labour, Z = 1: beta (1 + r) = 1
    K_ra = np.sum(N) / 2 * (alpha / (1 / beta - 1 + delta)) ** (1 / (1 - alpha))
    Kgrid = np.linspace((1 - eco.K_band) * K_ra, (1 + eco.K_band) * K_ra, eco.n_K)
    a = asset_grid(eco.n_a, eco.a_max, nu=eco.nu)
    a_dist = asset_grid(eco.n_dist, eco.a_max, nu=eco.nu_dist)
    return KSSetup(PZ, Py, N, K_ra, Kgrid, a, a_dist)
# <<< ks_setup
