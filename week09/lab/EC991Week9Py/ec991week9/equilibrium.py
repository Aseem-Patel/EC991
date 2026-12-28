from dataclasses import dataclass

import numpy as np

from .distribution import stationary_density
from .huggett import HJBSolution, solve_hjb


# >>> asset_supply
def asset_supply(sol, g):
    """
    S(r) = int a g_1(a) da + int a g_2(a) da, on the grid da Sum_i a_i (g_1(a_i) + g_2(a_i)):
    the bonds households want to hold at interest rate r. In equilibrium S(r) = 0,
    since bonds are in zero net supply.
    """
    return sol.da * np.sum(sol.a * (g[:, 0] + g[:, 1]))
# <<< asset_supply


# >>> Equilibrium
@dataclass
class Equilibrium:
    """
    The stationary equilibrium: the interest rate r, the household solution at r,
    the density g, asset supply S(r) (zero up to the tolerance), and the bisection
    history of (r, S(r)) pairs.
    """
    r: float
    sol: HJBSolution
    g: np.ndarray
    S: float
    history: list
# <<< Equilibrium


# >>> solve_equilibrium
def solve_equilibrium(m, rmin=0.0, rmax=0.049, tol=1e-6, maxiter=60):
    """
    The bisection method of the lecture: at the midpoint r of [rmin, rmax], solve
    the HJB equation, the stationary density and S(r); raise r when S(r) < 0
    (households want to borrow on net), lower it when S(r) > 0. Each HJB solve
    starts from the previous solution. Stops when |S(r)| < tol. rmax stays below
    rho: at r = rho households would save without limit.
    """
    lo, hi = rmin, rmax
    V = None
    history = []
    for _ in range(maxiter):
        r = (lo + hi) / 2
        sol = solve_hjb(m, r, V0=V)
        g = stationary_density(sol)
        S = asset_supply(sol, g)
        history.append((r, S))
        if abs(S) < tol:
            break
        if S < 0:
            lo = r
        else:
            hi = r
        V = sol.V
    return Equilibrium(r, sol, g, S, history)
# <<< solve_equilibrium
