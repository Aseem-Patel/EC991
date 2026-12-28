from dataclasses import dataclass

import numpy as np

from .bellman import FirmSolution, exit_lottery, exit_threshold
from .distribution import exit_transition, stationary_measure
from .entry import solve_price
from .industry import Industry, Setup, setup


# >>> mass_of_entrants
def mass_of_entrants(p, y, mu1, D_bar):
    """
    Step 6 (lecture slides 65 and 66). The measure is linear in M, mu = M mu1 with mu1 the
    measure for one unit of entrants, so goods market clearing D(p) = Sum_i y_i mu_i
    gives M directly:

        M = D(p) / Sum_i y(z_i; p) mu1_i,   D(p) = D_bar / p.

    With this demand M is always positive, so the no-entry case of slides 67 to 69 does not
    arise; `solve_equilibrium` still checks.
    """
    return (D_bar / p) / np.sum(y * mu1)
# <<< mass_of_entrants


# >>> Equilibrium
@dataclass
class Equilibrium:
    """
    The stationary equilibrium found by `solve_equilibrium`: the price `p`, the mass
    of entrants `M`, the measure of firms `mu` on the grid, the incumbent's solution
    `sol` (V, exit rule on the grid), the exit shares `chi` that the measure uses (0 or 1
    with `exit="grid"`; one fractional cell with `exit="lottery"`), the static
    decisions `n`, `y`, `pi`, the exit threshold
    `z_tilde`, the value of entry `Ve` (zero up to the tolerance), the objects from `setup`
    in `s`, and `history`, the (p, V^e) tried in order.
    """
    ind: Industry
    method: str
    exit: str
    p: float
    M: float
    mu: np.ndarray
    sol: FirmSolution
    chi: np.ndarray
    n: np.ndarray
    y: np.ndarray
    pi: np.ndarray
    z_tilde: float
    Ve: float
    s: Setup
    history: list
# <<< Equilibrium


# >>> solve_equilibrium
def solve_equilibrium(ind=Industry(), method="vfi", exit="grid", **kwargs):
    """
    The stationary equilibrium in two blocks (slides 54 and 55): first the price from free
    entry alone (Steps 1 to 4, `solve_price`), then the mass of entrants from the
    goods market (Steps 5 and 6). The price block never needs M or mu: that is what
    makes the model easy to solve. `method` is passed to `solve_firm`; other keywords
    to `solve_price`. `exit="lottery"` splits the grid cell that straddles the exit
    threshold between exit and stay (`exit_lottery`); the price is unchanged, since
    it depends only on V.
    """
    if exit not in ("grid", "lottery"):
        raise ValueError('exit must be "grid" or "lottery"')
    # the grid z, the transition matrix F and the entrants' probabilities g
    s = setup(ind)
    # Steps 1 to 4: the price at which free entry holds
    e, history = solve_price(ind, s, method=method, **kwargs)
    # the exit rule the measure uses: 0 or 1 on the grid, or with the lottery cell
    chi = e.sol.chi.astype(float) if exit == "grid" else exit_lottery(e.sol, s.z)
    # Step 5: remove the exiters' rows from F, then the measure for one unit of entrants
    F_hat = exit_transition(s.F, chi)
    mu1 = stationary_measure(F_hat, s.g)
    # Step 6: the mass of entrants that clears the goods market
    M = mass_of_entrants(e.p, e.dec.y, mu1, ind.D_bar)
    if M <= 0:
        raise RuntimeError(f"no entry at p = {e.p}: see slides 67 to 69")
    # store everything, with the measure scaled up: mu = M mu1
    return Equilibrium(ind, method, exit, e.p, M, M * mu1, e.sol, chi, e.dec.n, e.dec.y, e.dec.pi,
                       exit_threshold(e.sol, s.z).z_tilde, e.Ve, s, history)
# <<< solve_equilibrium
