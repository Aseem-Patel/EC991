from collections import namedtuple

import numpy as np
from numba import njit

from .egm import inverse_marginal_utility, marginal_utility
from .interpolation import LinearInterp, linear_eval

# >>> euler_error
EulerError = namedtuple("EulerError", "c_EE eps")


@njit(cache=True)
def euler_error(c, c_next, probs, beta, R, gamma):
    """
    The error eps of slide 34 at one state. `c` is today's consumption and `c_next[m]` is
    tomorrow's in income state m, with probability `probs[m]`. The consumption the
    Euler equation implies is c^EE = u'^(-1)(beta R Sum_m probs[m] u'(c_next[m])), and
    eps = 1 - c^EE / c. Returns both.
    """
    # the consumption the Euler equation implies, given tomorrow's consumption
    EMU = 0.0
    for m in range(len(c_next)):
        EMU += probs[m] * marginal_utility(c_next[m], gamma)
    c_EE = inverse_marginal_utility(beta * R * EMU, gamma)
    # eps = 0 means the Euler equation holds exactly
    return EulerError(c_EE, 1 - c_EE / c)
# <<< euler_error


# >>> euler_errors
EulerErrors = namedtuple("EulerErrors", "max_log10 mean_log10 errors")


@njit(cache=True)
def error_loop(a, y, cpol, x_test, hh, P):
    beta, gamma, R, w = hh.beta, hh.gamma, hh.R, hh.w
    n_y = len(y)
    gc = [LinearInterp(a, cpol[:, m].copy()) for m in range(n_y)]
    errs = []
    c_next = np.empty(n_y)
    # every income, at equally spaced test assets x off the solution grid
    for j in range(n_y):
        for x in x_test:
            # the policy's consumption at x, by interpolation
            c = linear_eval(gc[j], x)
            # budget constraint: tomorrow's assets
            a_next = R * x + w * y[j] - c
            if a_next <= a[0] + 1e-10:
                continue                         # the constraint binds
            # tomorrow's consumption at a' in each income, with row j of P as the probabilities
            for m in range(n_y):
                c_next[m] = linear_eval(gc[m], a_next)
            errs.append(abs(euler_error(c, c_next, P[j], beta, R, gamma).eps))
    return np.array(errs)


def euler_errors(sol, hh, P, n_test=2000, a_hi=50.0):
    """
    The Euler errors of a solution on a different grid from the one it was solved on
    (slides 34 and 35): `n_test` equally spaced assets on [a_1, a_hi] at every income. The
    policies are read off by linear interpolation. States where the borrowing
    constraint binds are left out, because the Euler equation holds there only as an
    inequality. Returns the largest and the mean of log10 |eps|, and all the errors.
    The compiled loop is `error_loop`.
    """
    errs = error_loop(sol.a, sol.y, sol.cpol, np.linspace(sol.a[0], a_hi, n_test), hh, P)
    logs = np.log10(np.maximum(errs, 1e-16))
    return EulerErrors(np.max(logs), np.sum(logs) / len(logs), errs)
# <<< euler_errors
