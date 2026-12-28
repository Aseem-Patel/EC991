import numpy as np
from numba import njit

from .bellman_interp import build_linear, build_spline
from .household import utility
from .interpolation import linear_eval, spline_eval


# >>> bellman_step_fast
@njit(cache=True)
def bellman_step_fast(V1, pol, V0, hh, a, y, P):
    """
    The grid-search Bellman step of `bellman_step`, with the two shortcuts of
    slides 12 to 15. Monotone policy: work up the asset grid at each income, and start the
    search at the previous state's best choice. Concave objective: stop at the
    first fall. Same arguments, same result, far fewer choices tried.
    """
    beta, gamma, R, w = hh.beta, hh.gamma, hh.R, hh.w
    # EV[k, j]: the expected value of V0 at a_k, given income y_j today
    EV = V0 @ P.T
    n_a, n_y = len(a), len(y)
    # one income today at a time
    for j in range(n_y):
        kstart = 0                           # monotonicity: the lowest choice still possible
        # work up the asset grid at this income
        for i in range(n_a):
            # the best value so far, and the index of the choice that gave it
            best, kbest = -np.inf, kstart
            # try the choices a_k, from the previous state's best upwards
            for k in range(kstart, n_a):
                c = R * a[i] + w * y[j] - a[k]
                if c <= 0:
                    break                    # consumption only falls with k
                v = utility(c, gamma) + beta * EV[k, j]
                if v < best:
                    break                    # concavity: the first fall is past the peak
                best, kbest = v, k
            # store the new value and the index of the best choice
            V1[i, j], pol[i, j] = best, kbest
            # the next, richer state starts its search here
            kstart = kbest
# <<< bellman_step_fast


# >>> howard_update
@njit(cache=True)
def howard_on_grid(W, pol, hh, a, y, P, n_H):
    beta, gamma, R, w = hh.beta, hh.gamma, hh.R, hh.w
    n_a, n_y = len(a), len(y)
    # utility under the fixed policy: it never changes, so compute it once
    U = np.empty_like(W)
    for j in range(n_y):
        for i in range(n_a):
            U[i, j] = utility(R * a[i] + w * y[j] - a[pol[i, j]], gamma)
    # n_H cheap updates, with no maximisation
    for _ in range(n_H):
        EV = W @ P.T
        for j in range(n_y):
            for i in range(n_a):
                # utility today + discounted expected value at the fixed choice
                W[i, j] = U[i, j] + beta * EV[pol[i, j], j]


@njit
def howard_off_grid(W, apol, hh, a, y, P, n_H, build, evaluate):
    beta, gamma, R, w = hh.beta, hh.gamma, hh.R, hh.w
    n_a, n_y = len(a), len(y)
    # utility under the fixed policy: it never changes, so compute it once
    U = np.empty_like(W)
    for j in range(n_y):
        for i in range(n_a):
            U[i, j] = utility(R * a[i] + w * y[j] - apol[i, j], gamma)
    # n_H cheap updates, with no maximisation
    for _ in range(n_H):
        EV = W @ P.T
        for j in range(n_y):
            # the expectation at this income, as a function of a'
            E_hat = build(a, EV[:, j].copy())
            for i in range(n_a):
                # read the expectation at the off-grid choice apol[i, j]
                W[i, j] = U[i, j] + beta * evaluate(E_hat, apol[i, j])


def howard_update(W, pol, hh, a, y, P, n_H, interp="linear"):
    """
    Howard's evaluation step (slides 9 to 11): hold the saving policy fixed and update the
    value estimate `W` in place `n_H` times, with no maximisation,

        W^{k+1}[i, j] = u(R a_i + w y_j - g[i, j]) + beta Sum_m P[j, m] W^k(g[i, j], y_m).

    `pol` is either the grid index of the choice (from a grid search) or a' itself
    (chosen off the grid). In the second case W is interpolated at g. Interpolating
    the column EV[:, j] gives the same number as interpolating each W[:, m] and
    weighting by P[j, m], because both interpolants are linear in the stored values.
    This function picks the compiled loop: `howard_on_grid` or `howard_off_grid`.
    """
    if pol.dtype == np.int64:
        howard_on_grid(W, pol, hh, a, y, P, n_H)
        return
    # choose the interpolant: linear or cubic spline
    if interp not in ("linear", "cubic"):
        raise ValueError('interp must be "linear" or "cubic"')
    build, evaluate = {"linear": (build_linear, linear_eval), "cubic": (build_spline, spline_eval)}[interp]
    howard_off_grid(W, pol, hh, a, y, P, n_H, build, evaluate)
# <<< howard_update
