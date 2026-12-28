from dataclasses import dataclass

import numpy as np
from numba import njit

from .ks_economy import ks_prices
from .tools import LinearInterp, bracket, inverse_marginal_utility, linear_eval, marginal_utility


# >>> forecast_K
@njit(cache=True)
def forecast_K(K, z, theta):
    """
    The perceived law of motion (slides 20 to 22): log K' = theta[0, z] + theta[1, z] log K,
    with theta[0, z] = theta_{0Z} and theta[1, z] = theta_{1Z} for Z = Z_z.
    """
    return np.exp(theta[0, z] + theta[1, z] * np.log(K))
# <<< forecast_K


# >>> KSSolution
@dataclass
class KSSolution:
    """
    The household's solution at one forecasting rule theta: consumption `c[i, j, z, k]`
    and saving `apol[i, j, z, k]` at assets a_i, endowment y_j, aggregate state Z_z
    and aggregate capital K_k, and the number of EGM iterations.
    """
    c: np.ndarray
    apol: np.ndarray
    iterations: int
# <<< KSSolution


# >>> ks_egm_step
@njit(cache=True)
def ks_egm_step(c1, apol, c0, theta, eco, s):
    """
    One EGM update of the consumption policy (week 4's EGM with two more states).
    At every aggregate state (Z_z, K_k):

    1. prices today, R and w, from Z_z and K_k;
    2. tomorrow's capital from the rule, K' = forecast_K(K_k, z, theta), and tomorrow's
       return R' in each Z'; tomorrow's consumption c0(a', y', Z', K') is read off
       the K grid by linear interpolation;
    3. for each y and each choice a'_i on the grid, the Euler equation (slides 15 and 16)

           u'(c) = beta Sum_{y',Z'} P(y', Z' | y, Z) R' u'(c0(a'_i, y', Z', K')),

       inverted for c, then the budget constraint for today's assets a_hat;
    4. the pairs (a_hat, a'_i) interpolated back onto the grid, with a' >= 0.

    c1 and apol are filled in place.
    """
    beta, gamma, Z, y = eco.beta, eco.gamma, eco.Z, eco.y
    a, Kgrid, N, PZ, Py = s.a, s.Kgrid, s.N, s.PZ, s.Py
    n_a = len(a)
    EMU = np.zeros(n_a)
    a_hat = np.empty_like(a)
    for k in range(len(Kgrid)):
        for z in range(2):
            # 1. prices today
            R, w = ks_prices(Z[z], Kgrid[k], N[z], eco)
            # 2. tomorrow's capital, from the perceived law of motion, and where it sits on the K grid
            K_next = forecast_K(Kgrid[k], z, theta)
            kk, omega_K = bracket(K_next, Kgrid)
            for j in range(2):
                # 3. expected marginal utility times the return, for every choice a'_i
                EMU[:] = 0.0
                for z_next in range(2):
                    R_next, _ = ks_prices(Z[z_next], K_next, N[z_next], eco)
                    for j_next in range(2):
                        prob = PZ[z, z_next] * Py[j, j_next, z, z_next]
                        for i in range(n_a):
                            # tomorrow's consumption at K', between two points of the K grid
                            c_next = omega_K * c0[i, j_next, z_next, kk] + (1 - omega_K) * c0[i, j_next, z_next, kk + 1]
                            EMU[i] += prob * R_next * marginal_utility(c_next, gamma)
                # invert the Euler equation, then the budget constraint: c + a' = R a + w y
                for i in range(n_a):
                    c_tilde = inverse_marginal_utility(beta * EMU[i], gamma)
                    a_hat[i] = (c_tilde + a[i] - w * y[j]) / R
                # 4. back on the grid: a[i] now means today's assets
                g_hat = LinearInterp(a_hat, a)
                for i in range(n_a):
                    apol[i, j, z, k] = max(linear_eval(g_hat, a[i]), a[0])
                    c1[i, j, z, k] = R * a[i] + w * y[j] - apol[i, j, z, k]
# <<< ks_egm_step


# >>> solve_ks_household
def solve_ks_household(theta, eco, s, c_start=None, tol=1e-8, maxiter=10_000):
    """
    Iterate `ks_egm_step` until max |c^{n+1} - c^n| < tol. The first guess is
    `c_start` or, failing that, consuming the interest and the wage income.
    """
    if c_start is None:
        c0 = np.zeros((len(s.a), 2, 2, len(s.Kgrid)), order="F")
        for k in range(len(s.Kgrid)):
            for z in range(2):
                R, w = ks_prices(eco.Z[z], s.Kgrid[k], s.N[z], eco)
                c0[:, :, z, k] = (R - 1) * s.a[:, None] + w * eco.y[None, :]
    else:
        c0 = c_start.copy(order="F")
    c1, apol = np.empty_like(c0), np.empty_like(c0)
    for n in range(1, maxiter + 1):
        ks_egm_step(c1, apol, c0, theta, eco, s)
        d = np.max(np.abs(c1 - c0))
        if d < tol:
            return KSSolution(c1, apol, n)
        c0, c1 = c1, c0
    raise RuntimeError(f"the household problem did not converge in {maxiter} iterations")
# <<< solve_ks_household


# >>> individual_rule
def individual_rule(sol, s, j, z, K):
    """
    The saving rule a' = g_a(a, y_j; Z_z, K) on the asset grid, at any aggregate
    capital K (slide 38): linear interpolation between the two nearest points of the
    K grid.
    """
    k, omega_K = bracket(K, s.Kgrid)
    return omega_K * sol.apol[:, j, z, k] + (1 - omega_K) * sol.apol[:, j, z, k + 1]
# <<< individual_rule
