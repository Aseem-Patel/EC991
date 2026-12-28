from collections import namedtuple

import numpy as np

from .interpolation import LinearInterp
from .markov import chain_moments

# >>> chain_vs_ar1
ChainVsAR1 = namedtuple("ChainVsAR1", "sd_chain sd_ar1 autocorr_chain autocorr_ar1")


def chain_vs_ar1(logy, P, rho, sigma):
    """
    The chain's standard deviation and autocorrelation next to the AR(1)'s,
    sigma/sqrt(1-rho^2) and rho (week 3 slide 28).
    """
    m = chain_moments(logy, P)
    return ChainVsAR1(m.sd, sigma / np.sqrt(1 - rho**2), m.autocorr, rho)
# <<< chain_vs_ar1


# >>> policy_monotone
Monotone = namedtuple("Monotone", "in_a in_y")


def policy_monotone(sol):
    """
    Theory says the saving policy a'(a, y) increases in assets and in income.
    Returns whether it does on the grid, in each direction.
    """
    in_a = bool(np.all(np.diff(sol.apol, axis=0) >= 0))
    in_y = bool(np.all(np.diff(sol.apol, axis=1) >= 0))
    return Monotone(in_a, in_y)
# <<< policy_monotone


# >>> compare_policies
PolicyGap = namedtuple("PolicyGap", "gap a j")


def compare_policies(sol_a, sol_b, a_hi=np.inf):
    """
    Largest gap between two saving policies, for each income level. The policy
    of `sol_b` is read off at the asset points of `sol_a` by linear interpolation,
    so the two solutions may use different grids. Returns the largest gap over
    all states, and the asset level and the index of the income level where it occurs.
    `a_hi` leaves out the states above that asset level, where the grid is coarse and
    hardly anyone lives.
    """
    gap, where = 0.0, (sol_a.a[0], 0)
    keep = sol_a.a <= a_hi
    for j in range(len(sol_a.y)):
        g = np.abs(sol_a.apol[keep, j] - LinearInterp(sol_b.a, sol_b.apol[:, j])(sol_a.a[keep]))
        i = np.argmax(g)
        if g[i] > gap:
            gap, where = g[i], (sol_a.a[i], j)
    return PolicyGap(float(gap), float(where[0]), where[1])
# <<< compare_policies
