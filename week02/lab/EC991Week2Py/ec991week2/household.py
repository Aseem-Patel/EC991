from typing import NamedTuple

import numpy as np
from numba import njit


# >>> Household
class Household(NamedTuple):
    """
    Parameters of the deterministic saving problem

        V(a) = max_{a' >= -phi} u(y + R a - a') + beta V(a')

    with CRRA utility of curvature gamma. Defaults follow Moll's vfi_deterministic.m
    (rho = 0.05 so beta = 1/1.05, r = 0.03), which gives beta R < 1: the household
    decumulates towards the borrowing limit.
    """
    beta: float = 1 / 1.05   # discount factor
    R: float = 1.03          # gross interest rate, 1 + r
    y: float = 1.0           # constant income (wage normalised to one)
    phi: float = 0.02        # borrowing limit: a' >= -phi
    gamma: float = 2.0       # CRRA curvature; gamma = 1 is log
# <<< Household


# >>> utility
@njit(cache=True)
def utility(c, gamma):
    """
    CRRA felicity u(c) = (c^(1-gamma) - 1) / (1 - gamma), with u(c) = log(c) when gamma = 1.
    Only ever called with c > 0: the Bellman step skips infeasible choices.
    """
    return np.log(c) if gamma == 1 else (c ** (1 - gamma) - 1) / (1 - gamma)


@njit(cache=True)
def marginal_utility(c, gamma):
    """u'(c) = c^(-gamma). Used only to test the Euler equation along a simulated path."""
    return c ** (-gamma)
# <<< utility
