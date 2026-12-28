from dataclasses import dataclass

import numpy as np

from .distribution import stationary_distribution
from .economy import Economy, Setup, setup
from .entry import solve_price
from .firm import FirmSolution


# >>> output_per_firm
def output_per_firm(sol, s, eco):
    """
    Net output of a firm in state (z_i, m = n_k), after it chooses n = n^d(z_i, n_k):
    z_i n^eta - c_f.
    """
    return s.z[:, None] * s.n[sol.pol] ** eco.eta - eco.c_f
# <<< output_per_firm


# >>> Equilibrium
@dataclass
class Equilibrium:
    """
    The stationary equilibrium: the economy `eco`, the price `p`, the mass of entrants
    `M`, the measure `mu[i, k]` of firms that start the period with productivity z_i and
    inherited employment m = n_k, the incumbent's solution `sol`, the objects from `setup` in
    `s`, the value of entry `Ve` (zero up to the tolerance) and the (p, V^e) tried.
    """
    eco: Economy
    p: float
    M: float
    mu: np.ndarray
    sol: FirmSolution
    s: Setup
    Ve: float
    history: list
# <<< Equilibrium


# >>> solve_equilibrium
def solve_equilibrium(eco=Economy(), **kwargs):
    """
    The stationary equilibrium, in the steps of tutorial slides 15 to 18:

      1. Solve the firm's problem at a trial price, and
      2. adjust the price by bisection until free entry holds (`solve_price`).
      3. Compute the measure for one unit of entrants, mu(p, 1)
         (`stationary_distribution`), then the mass of entrants from the goods
         market. Demand is C = D_bar / p and the measure scales with M, so

          M = (D_bar / p) / Sum_{i,k} mu(p, 1)_{ik} [z_i n^d(z_i, n_k)^eta - c_f].

    The labour market then clears by accounting: Pi = p Y - N^d - T and p Y = D_bar give
    N^d = D_bar - Pi - T, the household's labour supply. `aggregates` checks it.
    Keywords go to `solve_price`.
    """
    # the grids z and n, the transition matrix F and the entrants' probabilities g
    s = setup(eco)
    # 1 and 2: the firm's problem at each trial price, and the price at which free entry holds
    e, history = solve_price(eco, s, **kwargs)
    # 3: the measure for one unit of entrants ...
    mu1 = stationary_distribution(e.sol, s)
    # ... then the mass of entrants that clears the goods market, C = D_bar / p
    Y1 = np.sum(output_per_firm(e.sol, s, eco) * mu1)
    if Y1 <= 0:
        raise RuntimeError(f"output per unit of entrants is not positive at p = {e.p}")
    M = (eco.D_bar / e.p) / Y1
    # store everything, with the measure scaled up: mu = M mu1
    return Equilibrium(eco, e.p, M, M * mu1, e.sol, s, e.Ve, history)
# <<< solve_equilibrium
