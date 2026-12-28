from collections import namedtuple

import numpy as np
from numba import njit

from .markov import simulate_chain
from .tools import LinearInterp, bracket, linear_eval, move_assets, young_weights


# >>> simulate_Z
def simulate_Z(eco, s):
    """
    The path of the aggregate state, 0 in a recession and 1 in a boom, for T_sim dates, starting in
    a boom, from the seed in `eco`. It is drawn once and kept fixed while the
    forecasting rule is updated, so every iteration sees the same shocks.
    """
    return simulate_chain(s.PZ, 1, eco.T_sim, np.random.default_rng(eco.seed))
# <<< simulate_Z


# >>> policy_on_dist
@njit(cache=True)
def policy_loop(gd, apol, a, a_dist):
    for k in range(gd.shape[3]):
        for z in range(2):
            for j in range(2):
                f = LinearInterp(a, apol[:, j, z, k].copy())
                for d in range(len(a_dist)):
                    gd[d, j, z, k] = min(max(linear_eval(f, a_dist[d]), a_dist[0]), a_dist[-1])


def policy_on_dist(sol, s):
    """
    The saving rule on the distribution grid, gd[d, j, z, k] at (a_dist[d], y_j, Z_z,
    K_k), read off by linear interpolation in a and kept inside the grid. The compiled
    loop is `policy_loop`.
    """
    gd = np.zeros((len(s.a_dist), 2, 2, len(s.Kgrid)), order="F")
    policy_loop(gd, sol.apol, s.a, s.a_dist)
    return gd
# <<< policy_on_dist


# >>> initial_distribution
def initial_distribution(K0, z1, eco, s):
    """
    Where the simulation starts: every household holds K0 (split between the two
    grid points around it, so that the mean is exactly K0), with unemployment at
    its rate in the first aggregate state, pi(y | Z_{z1}).
    """
    lam = np.zeros((len(s.a_dist), 2), order="F")
    k, p = young_weights(K0, s.a_dist)
    shares = np.array([eco.u[z1], 1 - eco.u[z1]])
    lam[k, :] = p * shares
    lam[k + 1, :] = (1 - p) * shares
    return lam
# <<< initial_distribution


# >>> simulate_capital
Simulation = namedtuple("Simulation", "K lam")


@njit(cache=True)
def capital_loop(gd, zpath, s, lam):
    a_dist, Kgrid, Py = s.a_dist, s.Kgrid, s.Py
    T, n_dist = len(zpath), len(a_dist)
    K = np.zeros(T)
    mu, g = np.empty_like(lam), np.empty_like(lam)
    for t in range(T):
        z = zpath[t]
        # 1. aggregate capital: the first moment of the wealth distribution
        for j in range(2):
            for d in range(n_dist):
                K[t] += a_dist[d] * lam[d, j]
        if t == T - 1:
            break
        # 2. the saving rule at (Z_t, K_t)
        k, omega_K = bracket(K[t], Kgrid)
        for j in range(2):
            for d in range(n_dist):
                g[d, j] = omega_K * gd[d, j, z, k] + (1 - omega_K) * gd[d, j, z, k + 1]
        # 3. assets move, then endowments, with the probabilities for Z_t -> Z_{t+1}
        move_assets(mu, lam, g, a_dist)
        lam[:] = mu @ Py[:, :, z, zpath[t + 1]].copy()
    return K


def simulate_capital(sol, zpath, eco, s, lam_start):
    """
    The slide 23 simulation, with a histogram in place of a panel: the panel of week
    4's Monte Carlo with infinitely many households. At each date t:

    1. aggregate capital is the mean of the distribution, K_t = Sum a lambda_t;
    2. households save by the rule at (Z_t, K_t), interpolated between two points of
       the K grid;
    3. the distribution moves forward: assets by Young's lottery, then endowments by
       P(y' | y, Z_t, Z_{t+1}). Consistency (slide 33) keeps the unemployment rate
       at exactly pi(y_l | Z_{t+1}).

    Returns the capital path K and the last distribution `lam`. The compiled loop is
    `capital_loop`.
    """
    lam = lam_start.copy(order="F")
    K = capital_loop(policy_on_dist(sol, s), zpath, s, lam)
    return Simulation(K, lam)
# <<< simulate_capital
