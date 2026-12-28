from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from .bellman_interp import bellman_step_interp
from .distribution import policy_on_grid, stationary_distribution
from .egm import solve_egm
from .grids import asset_grid
from .household import Household, w_from_r
from .markov import rouwenhorst, stationary
from .vfi import Solution, solve_vfi
from .vfi_speedups import bellman_step_fast


# >>> Economy
class Economy(namedtuple("Economy", "beta gamma phi alpha delta rho sigma n_y n_a a_max nu n_dist nu_dist")):
    """
    Everything fixed before the interest rate loop (slides 55 and 56): preferences, the firm,
    the AR(1) for log income (log y' = rho log y + sigma eps, Rouwenhorst with n_y states) and
    the two asset grids. The defaults are the lab grid, 300 x 7 on [0, 250], where the
    distribution uses the policy grid. `dense_economy()` is the grid behind the
    lecture's figures.
    """
    __slots__ = ()

    def __new__(cls, beta=0.96, gamma=2.0, phi=0.0,          # preferences and the borrowing limit
                alpha=0.33, delta=0.05,                      # the firm
                rho=0.9, sigma=0.1, n_y=7,                   # income
                n_a=300, a_max=250.0, nu=0.025,              # the policy grid
                n_dist=None, nu_dist=None):                  # the distribution grid: by default the policy grid
        n_dist = n_a if n_dist is None else n_dist
        nu_dist = nu if nu_dist is None else nu_dist
        return super().__new__(cls, beta, gamma, phi, alpha, delta, rho, sigma, n_y, n_a, a_max, nu, n_dist, nu_dist)


def dense_economy(**kwargs):
    return Economy(**({"n_a": 1000, "nu": 0.008, "n_dist": 5000, "nu_dist": 0.0016} | kwargs))
# <<< Economy


# >>> setup
Setup = namedtuple("Setup", "y P pi N a a_dist")


def setup(econ):
    """
    The objects that stay fixed as r is updated (slides 55 and 56): the income states y, their
    transition matrix P and stationary distribution pi, labour supply N = Sum_j y_j pi_j,
    the policy grid `a` and the distribution grid `a_dist`.
    """
    logy, P = rouwenhorst(econ.n_y, econ.rho, econ.sigma)
    y = np.exp(logy)
    pi = stationary(P)
    a = asset_grid(econ.n_a, econ.a_max, phi=econ.phi, nu=econ.nu)
    if econ.n_dist == econ.n_a and econ.nu_dist == econ.nu:
        a_dist = a
    else:
        a_dist = asset_grid(econ.n_dist, econ.a_max, phi=econ.phi, nu=econ.nu_dist)
    return Setup(y, P, pi, np.sum(y * pi), a, a_dist)
# <<< setup


# >>> capital_demand
def capital_demand(r, N, alpha=0.33, delta=0.05):
    """
    Step 2 (slides 55 and 56): capital demand K(r) = (alpha / (r + delta))^(1/(1-alpha)) N from the firm's
    first-order condition. The wage that goes with it is `w_from_r(r, alpha, delta)`.
    """
    return (alpha / (r + delta)) ** (1 / (1 - alpha)) * N
# <<< capital_demand


# >>> solve_household
def solve_household(hh, s, method="egm", n_H=50, start=None):
    """
    Step 3 (slides 57 and 58), the one thing the methods change. Every method returns a
    `Solution` holding the saving policy, which is all Step 4 needs.

      "vfi_grid"           VFI by grid search, no interpolation (week 3)
      "vfi_fast"           grid search with monotonicity, concavity and Howard's updates
      "vfi_interp"         VFI by interpolating V and optimising with Brent (week 3)
      "vfi_interp_howard"  the same with Howard's updates, once the distance is below 0.01
      "egm"                the endogenous grid method

    `start` is an earlier `Solution`: the new solve starts from its V or its c.
    """
    a, y, P = s.a, s.y, s.P
    V_start = None if start is None else start.V
    if method == "egm":
        return solve_egm(hh, a, y, P, c_start=None if start is None else start.cpol)
    if method == "vfi_grid":
        return solve_vfi(hh, a, y, P, V_start=V_start)
    if method == "vfi_fast":
        return solve_vfi(hh, a, y, P, step=bellman_step_fast, n_H=n_H, V_start=V_start)
    if method == "vfi_interp":
        return solve_vfi(hh, a, y, P, step=bellman_step_interp, V_start=V_start)
    if method == "vfi_interp_howard":
        return solve_vfi(hh, a, y, P, step=bellman_step_interp, n_H=n_H, howard_from=0.01, V_start=V_start)
    raise ValueError(f"unknown method {method}")
# <<< solve_household


# >>> excess_demand
ExcessDemand = namedtuple("ExcessDemand", "Phi Ea K w r hh sol g lam converged")


def excess_demand(r, econ, s, method="egm", start=None, lam_start=None, n_H=50):
    """
    Steps 2 to 5 at one interest rate (slides 55 to 60): prices, the household problem,
    the stationary distribution on `a_dist`, and Phi(r) = E a(r) - K(r), asset supply
    minus capital demand. Returns all of them, and whether the distribution converged.
    """
    K = capital_demand(r, s.N, econ.alpha, econ.delta)              # Step 2
    w = w_from_r(r, econ.alpha, econ.delta)
    # the household at these prices
    hh = Household(beta=econ.beta, gamma=econ.gamma, phi=econ.phi, r=r, w=w)
    sol = solve_household(hh, s, method, n_H, start)                # Step 3
    g = policy_on_grid(sol, s.a_dist)                               # Step 4
    # the stationary distribution under this policy
    dist = stationary_distribution(g, s.a_dist, s.P, lam_start)
    # asset supply: each asset level times the mass at that level
    Ea = np.sum(s.a_dist * np.sum(dist.lam, axis=1))                # Step 5
    return ExcessDemand(Ea - K, Ea, K, w, r, hh, sol, g, dist.lam, dist.converged)
# <<< excess_demand


# >>> Equilibrium
@dataclass
class Equilibrium:
    """
    The equilibrium found by `solve_equilibrium`: the prices and aggregates, the
    household `Household`, its `Solution`, the policy `g` and distribution `lam` on the
    distribution grid, the objects from `setup` in `s`, and `history`, the (r, Phi) tried
    at every step, in order.
    """
    econ: Economy
    method: str
    r: float
    w: float
    K: float
    Ea: float
    Phi: float
    hh: Household
    sol: Solution
    g: np.ndarray
    lam: np.ndarray
    s: Setup
    history: list
# <<< Equilibrium


# >>> solve_equilibrium
def solve_equilibrium(econ=Economy(), method="egm", bracket=None, tol_Phi=1e-3, tol_r=1e-6,
                      warm_start=True, n_H=50, callback=None):
    """
    The equilibrium interest rate by bisection (slides 59 and 60, Step 6). The initial bracket
    is the theory's (backup slide): just above -delta and just below 1/beta - 1. If Phi(r) > 0,
    assets exceed capital demand, so r falls; if Phi(r) < 0 it rises. Stop when
    |Phi| < `tol_Phi` or the bracket is narrower than `tol_r`. The second test matters for
    grid search, whose Phi(r) moves in jumps and may never come that close to zero.
    `warm_start` starts each solve from the previous r's policy and, off the grid, its
    distribution. A policy on the grid does not reuse the distribution, because mass
    left on an absorbing state would stay there (see `absorbing_states`). Far above the
    equilibrium a grid-search distribution may never settle as that mass leaks away;
    Phi still has the right sign there, so the search goes on, but the final r must
    have converged. `callback(r, Phi)` is called at every r, so a script can print as it goes.
    """
    if bracket is None:
        bracket = (-econ.delta + 0.001, 1 / econ.beta - 1 - 0.001)
    s = setup(econ)
    history = []
    last = None

    def evaluate(r):
        nonlocal last
        prev = last if warm_start else None
        e = excess_demand(r, econ, s, method, n_H=n_H, start=None if prev is None else prev.sol,
                          lam_start=None if prev is None or prev.sol.pol is not None else prev.lam)
        last = e
        history.append((r, e.Phi))
        if callback is not None:
            callback(r, e.Phi)
        return e

    # the two ends of the bracket for r
    lo, hi = bracket
    # solve the whole model at both ends
    elo, ehi = evaluate(lo), evaluate(hi)
    # stop if the equilibrium is not inside the bracket
    if not elo.Phi < 0 < ehi.Phi:
        raise ValueError(f"Phi does not change sign on the bracket: Phi({lo}) = {elo.Phi}, Phi({hi}) = {ehi.Phi}")
    # keep the r with the smallest |Phi| so far
    best = elo if abs(elo.Phi) < abs(ehi.Phi) else ehi
    # halve the bracket until either stopping rule is met
    while hi - lo > tol_r and abs(best.Phi) > tol_Phi:
        # solve the whole model at the midpoint
        e = evaluate((lo + hi) / 2)
        if abs(e.Phi) < abs(best.Phi):
            best = e
        # Phi > 0: too many assets, so r must fall. Otherwise it must rise
        if e.Phi > 0:
            hi = e.r
        else:
            lo = e.r
    if not best.converged:
        raise RuntimeError(f"the distribution did not converge at the equilibrium r = {best.r}")
    return Equilibrium(econ, method, best.r, best.w, best.K, best.Ea, best.Phi, best.hh, best.sol,
                       best.g, best.lam, s, history)
# <<< solve_equilibrium
