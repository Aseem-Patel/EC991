from collections import namedtuple

import numpy as np
from numba import njit


# >>> w_from_r
def w_from_r(r, alpha=0.33, delta=0.05):
    """
    The wage that goes with the interest rate r under Cobb-Douglas production
    Y = K^alpha L^(1-alpha). The firm's first-order condition for capital,
    r = alpha (K/L)^(alpha-1) - delta, gives K/L = (alpha / (r + delta))^(1/(1-alpha)); the one for
    labour gives w = (1-alpha) (K/L)^alpha. The equilibrium loop reuses this function as r is updated.
    """
    return (1 - alpha) * (alpha / (r + delta)) ** (alpha / (1 - alpha))
# <<< w_from_r


# >>> Household
class Household(namedtuple("Household", "beta gamma phi r w R")):
    """
    Parameters of the household problem with income risk,

        V(a, y) = max_{a' >= -phi} u(R a + w y - a') + beta E[V(a', y') | y],

    with CRRA utility of curvature gamma and R = 1 + r. The defaults are beta = 0.96,
    gamma = 2, phi = 0 and r = 0.03; w follows from r. (At r = 0.04,
    beta R = 0.9984 and with the lab's income process the high-income household keeps
    saving up to any upper bound of the asset grid; at r = 0.03 it stops near 25,
    inside the lab grid [0, 50].) R is filled in
    from r: pass r, not R. phi is the borrowing limit of the slides, a_1 = -phi.
    """
    __slots__ = ()

    def __new__(cls,
                beta=0.96,             # discount factor
                gamma=2.0,             # CRRA curvature; gamma = 1 is log
                phi=0.0,               # borrowing limit: a' >= -phi
                r=0.03,                # net interest rate
                w=None,                # wage; by default from the firm's first-order condition
                R=None):               # gross interest rate, filled in from r
        w = w_from_r(r) if w is None else w
        R = 1 + r if R is None else R
        return super().__new__(cls, beta, gamma, phi, r, w, R)
# <<< Household


# >>> utility
@njit(cache=True)
def utility(c, gamma):
    """
    CRRA felicity u(c) = (c^(1-gamma) - 1) / (1 - gamma), with u(c) = log(c) when gamma = 1.
    Only ever called with c > 0: the Bellman step skips infeasible choices.
    """
    return np.log(c) if gamma == 1 else (c ** (1 - gamma) - 1) / (1 - gamma)
# <<< utility
