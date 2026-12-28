from collections import namedtuple
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit

from .markov import rouwenhorst, stationary
from .tools import (LinearInterp, asset_grid, inverse_marginal_utility, linear_eval, marginal_utility,
                    move_assets)


# >>> Economy
class Economy(NamedTuple):
    """
    The standard Aiyagari economy of the sequence-space part (lecture slides 49 to
    55): week 4's lab economy, with aggregate productivity Z in front of the
    production function, Y = Z K^alpha N^(1-alpha), and a labour tax tau whose revenue is paid
    back as a lump sum, T = tau w N (slide 54). The defaults are week 4's: beta = 0.96,
    gamma = 2, phi = 0, alpha = 0.33, delta = 0.05; 7-state Rouwenhorst with rho = 0.9, sigma = 0.1;
    300 asset points on [0, 250], growth rate nu = 0.025. One period is a year. In
    the steady state Z = 1 and tau = 0, and the economy is exactly week 4's.
    """
    beta: float = 0.96
    gamma: float = 2.0
    phi: float = 0.0
    alpha: float = 0.33
    delta: float = 0.05
    rho: float = 0.9
    sigma: float = 0.1
    n_y: int = 7
    n_a: int = 300
    a_max: float = 250.0
    nu: float = 0.025
    Z: float = 1.0
    tau: float = 0.0
# <<< Economy


# >>> setup
Setup = namedtuple("Setup", "y P pi N a")


def setup(eco):
    """
    The objects that never change, in any steady state or along any transition: the
    endowments y, their transition matrix P and stationary distribution pi, labour
    N = Sum_j y_j pi_j, and the asset grid `a`, which the distribution also uses.
    """
    logy, P = rouwenhorst(eco.n_y, eco.rho, eco.sigma)
    y = np.exp(logy)
    pi = stationary(P)
    a = asset_grid(eco.n_a, eco.a_max, phi=eco.phi, nu=eco.nu)
    return Setup(y, P, pi, np.sum(y * pi), a)
# <<< setup


# >>> prices
def prices(Z, K, N, alpha, delta):
    """
    The firm's first-order conditions with productivity Z: r = alpha Z (K/N)^(alpha-1) - delta
    and w = (1-alpha) Z (K/N)^alpha. Returns (R, w) with R = 1 + r.
    """
    return 1 + alpha * Z * (K / N) ** (alpha - 1) - delta, (1 - alpha) * Z * (K / N) ** alpha
# <<< prices


# >>> income
def income(w, tau, y, N):
    """
    Non-asset income at each endowment: labour income after the tax plus the lump
    sum, (1 - tau) w y_j + tau w N (slide 54).
    """
    return w * ((1 - tau) * y + tau * N)
# <<< income


# >>> egm_backward
@njit(cache=True)
def egm_backward(c, apol, c_next, R_next, R, inc, a, P, beta, gamma):
    """
    One step of EGM backwards in time. Given tomorrow's consumption policy c_next and
    tomorrow's gross return R_next, find today's policy when today's return is R and
    today's incomes are inc[j]. For each choice a'_i and endowment y_j:

        u'(c_tilde) = beta R_next Sum_m P[j, m] u'(c_next[i, m]),    a_hat = (c_tilde + a'_i - inc[j]) / R,

    then interpolate back onto the grid, with a' >= a_1. With R_next = R this is week 4's
    `egm_step`; along a transition R_next and R differ. c and apol are filled in place.
    """
    # read a[i] as tomorrow's assets: EMU[i, j] = Sum_m P[j, m] u'(c_next[i, m])
    EMU = marginal_utility(c_next, gamma) @ P.T
    a_hat = np.empty_like(a)
    for j in range(c.shape[1]):
        # invert the Euler equation, then the budget constraint
        for i in range(len(a)):
            c_tilde = inverse_marginal_utility(beta * R_next * EMU[i, j], gamma)
            a_hat[i] = (c_tilde + a[i] - inc[j]) / R
        # back on the grid: a[i] now means today's assets
        g_hat = LinearInterp(a_hat, a)
        for i in range(len(a)):
            apol[i, j] = max(linear_eval(g_hat, a[i]), a[0])
            c[i, j] = R * a[i] + inc[j] - apol[i, j]
# <<< egm_backward


# >>> stationary_distribution
@njit(cache=True)
def forward_loop(lam0, apol, a, P, tol, maxiter):
    mu, lam1 = np.empty_like(lam0), np.empty_like(lam0)
    for n in range(1, maxiter + 1):
        # assets move by the lottery, then income by P
        move_assets(mu, lam0, apol, a)
        lam1[:] = mu @ P
        if np.max(np.abs(lam1 - lam0)) < tol:
            return lam1, True
        lam0, lam1 = lam1, lam0
    return lam0, False


def stationary_distribution(apol, a, P, tol=1e-13, maxiter=100_000):
    """
    Week 4's histogram: iterate lambda_{t+1} = Q' lambda_t until it stops moving, starting
    with everyone at the borrowing limit. The compiled loop is `forward_loop`.
    """
    lam0 = np.zeros(apol.shape, order="F")
    lam0[0, :] = stationary(P)
    lam, converged = forward_loop(lam0, apol, a, P, tol, maxiter)
    if not converged:
        raise RuntimeError(f"the distribution did not converge in {maxiter} iterations")
    return lam
# <<< stationary_distribution


# >>> SteadyState
@dataclass
class SteadyState:
    """
    A stationary equilibrium: the economy, the objects from `setup` in `s`, the
    interest rate r, the wage w, capital demand K and asset supply Ea (equal up to
    the tolerance), the consumption and saving policies, and the distribution `lam`.
    """
    eco: Economy
    s: Setup
    r: float
    w: float
    K: float
    Ea: float
    c: np.ndarray
    apol: np.ndarray
    lam: np.ndarray
# <<< SteadyState


# >>> solve_steady_state
def solve_steady_state(eco=Economy(), tol=1e-10):
    """
    Week 4's equilibrium loop with Z and tau: bisection on r between -delta and 1/beta - 1.
    At each r: capital demand K(r) = N (alpha Z / (r + delta))^(1/(1-alpha)), the wage, the
    household's policy by EGM, the stationary distribution, and asset supply
    Ea = Sum a lambda. Stop when |Ea - K| < tol. The tolerances are tight because the
    transitions start and end here: a steady state that is a little off would show
    up as a drift in every transition.
    """
    beta, gamma, alpha, delta, Z, tau = eco.beta, eco.gamma, eco.alpha, eco.delta, eco.Z, eco.tau
    s = setup(eco)
    y, P, N, a = s.y, s.P, s.N, s.a
    c = np.asfortranarray(0.05 * a[:, None] + y[None, :])      # a first guess for consumption
    c1, apol = np.empty_like(c), np.empty_like(c)
    lo, hi = -delta + 1e-3, 1 / beta - 1 - 1e-5
    for _ in range(200):
        r = (lo + hi) / 2
        # the firm at r, then the household at the prices r and w
        K = N * (alpha * Z / (r + delta)) ** (1 / (1 - alpha))
        R, w = prices(Z, K, N, alpha, delta)
        inc = income(w, tau, y, N)
        for _ in range(100_000):
            egm_backward(c1, apol, c, R, R, inc, a, P, beta, gamma)
            d = np.max(np.abs(c1 - c))
            c, c1 = c1, c
            if d < 1e-12:
                break
        # the distribution and asset supply
        lam = stationary_distribution(apol, a, P)
        Ea = np.sum(a[:, None] * lam)
        if abs(Ea - K) < tol or hi - lo < 1e-14:
            return SteadyState(eco, s, r, w, K, Ea, c, apol, lam)
        # too many assets: r must fall
        if Ea > K:
            hi = r
        else:
            lo = r
    raise RuntimeError("no steady state found")
# <<< solve_steady_state
