from collections import namedtuple

import numpy as np
from numba import njit

from .interpolation import LinearInterp, linear_eval
from .markov import stationary


# >>> young_weights
@njit(cache=True)
def young_weights(a_next, a):
    """
    The lottery of slides 44 and 45: the index k with a[k] <= a' <= a[k+1], and the probability
    p = (a[k+1] - a') / (a[k+1] - a[k]) of going to the point below, so that
    p a[k] + (1 - p) a[k+1] = a' and the mean of assets is preserved. A choice
    outside the grid goes to the nearest end. The index counts from 0.
    """
    # below the grid: all the mass goes to the first point
    if a_next <= a[0]:
        return 0, 1.0
    # above the grid: all the mass goes to the last point
    if a_next >= a[-1]:
        return len(a) - 2, 0.0
    # the index of the grid point just below a'
    k = np.searchsorted(a, a_next, side="right") - 1
    # the point below, and the probability of going to it
    return k, (a[k + 1] - a_next) / (a[k + 1] - a[k])
# <<< young_weights


# >>> policy_on_grid
@njit(cache=True)
def policy_loop(g, a, apol, a_dist):
    for j in range(g.shape[1]):
        f = LinearInterp(a, apol[:, j].copy())
        for i in range(len(a_dist)):
            g[i, j] = min(max(linear_eval(f, a_dist[i]), a_dist[0]), a_dist[-1])


def policy_on_grid(sol, a_dist):
    """
    The saving policy on the distribution grid (slides 59 and 60, Step 4), read off by linear
    interpolation and kept inside [a_dist[0], a_dist[-1]]. When `a_dist` equals the
    policy grid this only applies that cap. The compiled loop is `policy_loop`.
    """
    g = np.empty((len(a_dist), len(sol.y)), order="F")
    policy_loop(g, sol.a, sol.apol, a_dist)
    return g
# <<< policy_on_grid


# >>> build_Q
@njit(cache=True)
def build_Q(g, a, P):
    """
    The transition function as a matrix (slides 41, 42, 46 and 47), for small grids and for
    learning: Q[s, s'] with the state (a[i], y[j]) numbered s = j n_a + i, counting from 0. Row s
    has the lottery probabilities times P[j, m], so at most 2 n_y entries are non-zero.
    `stationary_distribution` does the same thing without storing Q.
    """
    n_a, n_y = g.shape
    Q = np.zeros((n_a * n_y, n_a * n_y))
    for j in range(n_y):
        for i in range(n_a):
            k, p = young_weights(g[i, j], a)
            s = j * n_a + i
            for m in range(n_y):
                Q[s, m * n_a + k] += p * P[j, m]
                Q[s, m * n_a + k + 1] += (1 - p) * P[j, m]
    return Q
# <<< build_Q


# >>> stationary_distribution
Distribution = namedtuple("Distribution", "lam iterations converged")


@njit(cache=True)
def forward_loop(lam0, g, a, P, tol, maxiter):
    n_a, n_y = g.shape
    ks, ps = np.empty_like(g, dtype=np.int64), np.empty_like(g)
    for j in range(n_y):
        for i in range(n_a):
            ks[i, j], ps[i, j] = young_weights(g[i, j], a)
    mu, lam1 = np.empty_like(lam0), np.empty_like(lam0)
    # each pass moves the distribution forward one period
    for n in range(1, maxiter + 1):
        # mu: the mass after saving, before the income shock
        mu[:] = 0.0
        for j in range(n_y):                     # the savings decision
            for i in range(n_a):
                # this state's lottery: the point below and its probability
                k, p = ks[i, j], ps[i, j]
                # share p of the mass goes to the point below
                mu[k, j] += p * lam0[i, j]
                # the rest goes to the point above
                mu[k + 1, j] += (1 - p) * lam0[i, j]
        lam1[:] = mu @ P                         # the income shocks: lam1[k, m] = Sum_j mu[k, j] P[j, m]
        # the largest change between two passes
        d = np.max(np.abs(lam1 - lam0))
        if d < tol:
            return lam1, n, True
        # the new distribution becomes the current one
        lam0, lam1 = lam1, lam0
    return lam0, maxiter, False


def stationary_distribution(g, a, P, lam_start=None, tol=1e-10, maxiter=30_000):
    """
    The invariant distribution lambda (n_a x n_y) by iteration (slides 46 and 47):
    lambda_{t+1} = Q' lambda_t until max |lambda_{t+1} - lambda_t| < `tol`. Q is the
    lottery times P, so one step is done in those two parts without storing Q: first
    move the mass in assets within each income, then apply the income chain with one
    matrix product. `g` is the saving policy on the grid `a`.

    The default start puts everyone at the borrowing limit, with income from the
    stationary distribution of P. This is not only tidy. A policy that lives on the
    grid can have absorbing states, assets where every income chooses a' = a, and any
    mass that starts there stays there, so a uniform start would change the answer.
    Returns lambda (called `lam`, because `lambda` is a reserved word in Python), the
    number of iterations and whether it converged. The compiled loop is `forward_loop`.
    """
    if lam_start is None:
        lam0 = np.zeros(g.shape, order="F")
        lam0[0, :] = stationary(P)
    else:
        lam0 = lam_start.copy(order="F")
    return Distribution(*forward_loop(lam0, np.asfortranarray(g), a, P, tol, maxiter))
# <<< stationary_distribution


# >>> absorbing_states
def absorbing_states(sol):
    """
    The grid points where every income state chooses a' = a, for a solution with its
    policy on the grid. A household that reaches one never leaves. They appear where
    the grid gap is wider than the differences in saving across incomes, so that
    everyone rounds to the same point. Returns their indices; none off the grid.
    """
    if sol.pol is None:
        return []
    return [k for k in range(len(sol.a)) if np.all(sol.pol[k, :] == k)]
# <<< absorbing_states
