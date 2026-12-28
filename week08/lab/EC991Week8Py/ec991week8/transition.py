from collections import namedtuple

import numpy as np

from .aiyagari import egm_backward, income, prices
from .tools import move_assets

# >>> household_backward
Policies = namedtuple("Policies", "c apol")


def household_backward(R, w, ss):
    """
    The households, backwards in time, for given paths of the gross return R_t and
    the wage w_t, t = 1, ..., T. After T prices are back at the steady state, so
    the policy at T + 1 is the steady state's. For t = T, ..., 1, one EGM step gives
    the policy at t from the policy at t + 1, with today's prices and tomorrow's
    return (week 7). Returns the policies c[:, :, t] and apol[:, :, t]. Python counts
    from 0: entry t of a path is date t + 1.
    """
    beta, gamma, tau = ss.eco.beta, ss.eco.gamma, ss.eco.tau
    y, P, N, a = ss.s.y, ss.s.P, ss.s.N, ss.s.a
    T = len(R)
    c = np.zeros((len(a), len(y), T), order="F")              # order F: each date's policy is contiguous
    apol = np.zeros_like(c)
    # tomorrow at T: the steady state
    c_new, R_new = ss.c, 1 + ss.r
    for t in reversed(range(T)):
        egm_backward(c[:, :, t], apol[:, :, t], c_new, R_new, R[t], income(w[t], tau, y, N), a, P, beta, gamma)
        c_new, R_new = c[:, :, t], R[t]
    return Policies(c, apol)
# <<< household_backward


# >>> household_forward
def household_forward(apol, ss):
    """
    The distribution, forwards in time: lam_1 is the steady state's, and
    lam_{t+1} = Q_t' lam_t moves assets by each date's policy (Young's lottery), then
    income by P. Returns the capital households bring into each date,
    A_t = Sum a lam_t for t = 1, ..., T, and the distributions.
    """
    P, a = ss.s.P, ss.s.a
    T = apol.shape[2]
    lam = np.zeros_like(apol)
    lam[:, :, 0] = ss.lam
    mu = np.empty_like(ss.lam)
    for t in range(T - 1):
        move_assets(mu, lam[:, :, t], apol[:, :, t], a)
        lam[:, :, t + 1] = mu @ P
    A = np.array([np.sum(a[:, None] * lam[:, :, t]) for t in range(T)])
    return A, lam
# <<< household_forward


# >>> household_block
def household_block(R, w, ss):
    """
    The household block of the lecture's directed acyclic graph: prices in, assets
    out. Paths of R_t and w_t give the path A_t of the capital households bring
    into each date. A_1 is fixed by the initial distribution.
    """
    return household_forward(household_backward(R, w, ss).apol, ss)[0]
# <<< household_block


# >>> price_paths
def price_paths(K, Z, ss):
    """
    The firm block: r_t = alpha Z_t (K_t/N)^(alpha-1) - delta and w_t = (1-alpha) Z_t (K_t/N)^alpha
    at every date. Returns the paths of R_t = 1 + r_t and w_t.
    """
    return prices(Z, K, ss.s.N, ss.eco.alpha, ss.eco.delta)
# <<< price_paths


# >>> market_clearing
def market_clearing(K, Z, ss):
    """
    The lecture's H(Z, K) = A(Z, K) - K: the firm block, then the household block,
    then the gap between the capital households bring into each date and the
    capital the path K assumed. A transition is a path K with H = 0.
    """
    R, w = price_paths(K, Z, ss)
    return household_block(R, w, ss) - K
# <<< market_clearing


# >>> solve_shooting
Transition = namedtuple("Transition", "K iterations history")


def solve_shooting(ss, Z, omega=0.2, tol=1e-8, maxiter=2_000):
    """
    Week 7's method. Guess the path K (the steady state at every date), compute
    A(Z, K), and move the guess part of the way towards it,
    K <- K + omega (A - K) = omega A + (1 - omega) K, until max_t |A_t - K_t| < tol. Each
    iteration is one pass of households backwards and the distribution forwards.
    Returns the path, the number of iterations and the distance at each one.
    """
    K = np.full(len(Z), ss.Ea)
    history = []
    for n in range(1, maxiter + 1):
        H = market_clearing(K, Z, ss)
        history.append(np.max(np.abs(H)))
        if history[-1] < tol:
            return Transition(K, n, np.array(history))
        K += omega * H
    raise RuntimeError(f"the shooting algorithm did not converge in {maxiter} iterations")
# <<< solve_shooting


# >>> mit_shock_path
def mit_shock_path(T, eps=0.01, rho_Z=0.9):
    """Week 7's MIT shock: log Z_1 = eps, then log Z_t = rho_Z log Z_{t-1}."""
    return np.exp(eps * rho_Z ** np.arange(T))
# <<< mit_shock_path
