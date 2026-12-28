import numpy as np
from numba import njit

from .interpolation import LinearInterp, linear_eval
from .vfi import Solution


# >>> marginal_utility
@njit(cache=True)
def marginal_utility(c, gamma):
    """
    CRRA marginal utility u'(c) = c^(-gamma). Its inverse, u'^(-1)(m) = m^(-1/gamma), is
    `inverse_marginal_utility`. The inverse exists in closed form, which is what
    makes EGM cheap (slides 32 and 33).
    """
    return c ** (-gamma)


@njit(cache=True)
def inverse_marginal_utility(m, gamma):
    """The consumption at which marginal utility equals m: u'^(-1)(m) = m^(-1/gamma)."""
    return m ** (-1 / gamma)
# <<< marginal_utility


# >>> endogenous_assets
@njit(cache=True)
def endogenous_assets(c_tilde, a_next, wy, R):
    """
    Step 4 of EGM (slide 27): the assets a_hat the household must hold today to consume
    c_tilde and carry a' = `a_next` into tomorrow, from the budget constraint
    c_tilde + a' = R a_hat + wy.
    """
    return (c_tilde + a_next - wy) / R
# <<< endogenous_assets


# >>> egm_step
@njit(cache=True)
def egm_step(c1, apol, c0, hh, a, y, P):
    """
    One EGM update of the consumption policy c0 on the grid `a` (slides 25 to 28).
    Read each grid point as tomorrow's assets a'_i. For every pair (a'_i, y_j):

    1. the right-hand side of the Euler equation, RHS = beta R Sum_m P[j, m] u'(c0[i, m]);
       the sums for every i and j are one matrix product, as in `bellman_step`;
    2. consumption today, c_tilde = u'^(-1)(RHS);
    3. the endogenous grid, a_hat = (c_tilde + a'_i - w y_j) / R.

    At each income the pairs (a_hat_i, a'_i) trace out the saving policy. Interpolate it
    back onto the grid, set a' = a_1 wherever the result falls below the borrowing
    limit, and recover consumption from the budget constraint. c1 and apol are
    filled in place.
    """
    beta, gamma, R, w = hh.beta, hh.gamma, hh.R, hh.w
    # read a[i] as tomorrow's assets: row i of EMU is the choice a'_i
    EMU = marginal_utility(c0, gamma) @ P.T      # EMU[i, j] = Sum_m P[j, m] u'(c0[i, m])
    # empty vector for the generated assets at one income
    a_hat = np.empty_like(a)
    # one income today at a time
    for j in range(len(y)):
        # each grid point is a choice of tomorrow's assets
        for i in range(len(a)):
            # invert the Euler equation: consumption today, with no root finder
            c_tilde = inverse_marginal_utility(beta * R * EMU[i, j], gamma)
            # budget constraint: the assets today that lead to this a'
            a_hat[i] = endogenous_assets(c_tilde, a[i], w * y[j], R)
        g_hat = LinearInterp(a_hat, a)           # a' as a function of today's assets
        # back on the grid: a[i] now means today's assets
        for i in range(len(a)):
            apol[i, j] = max(linear_eval(g_hat, a[i]), a[0])   # the borrowing constraint (slide 28)
            # consumption from the budget constraint
            c1[i, j] = R * a[i] + w * y[j] - apol[i, j]
# <<< egm_step


# >>> solve_egm
def solve_egm(hh, a, y, P, c_start=None, tol=1e-7, maxiter=5000):
    """
    Iterate `egm_step` until max |c^{n+1} - c^n| < `tol` (slide 27, Step 6). The
    first guess is `c_start`, or else consuming the interest and labour income, as
    in `initial_guess`. Returns a `Solution` with `V = None`.
    """
    if c_start is None:
        c0 = np.asfortranarray(max(hh.r, 0.0) * a[:, None] + hh.w * y[None, :])
    else:
        c0 = c_start.copy(order="F")
    c1, apol = np.empty_like(c0), np.empty_like(c0)
    distances = []
    for n in range(1, maxiter + 1):
        egm_step(c1, apol, c0, hh, a, y, P)
        d = np.max(np.abs(c1 - c0))
        distances.append(d)
        if d < tol:
            return Solution(a, y, None, None, apol, c1, n, np.array(distances))
        c0, c1 = c1, c0
    raise RuntimeError(f"EGM did not converge in {maxiter} iterations")
# <<< solve_egm
