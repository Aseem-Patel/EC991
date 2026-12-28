"""
EC991 week 2 lab: the deterministic saving problem by value function
iteration, and its finite-horizon version by backward induction.

The files are in the order of the lab slides:

  household.py   parameters (beta, R, y, phi, gamma) and the CRRA utility function
  grid.py        the asset grid, a_1 = -phi
  bellman.py     one application of the Bellman operator T: the double loop
  vfi.py         iterate T to its fixed point (infinite horizon)
  backward.py    walk T back from the terminal date (finite horizon)
  simulate.py    follow the policy forward from a starting asset level
  checks.py      predictions from theory and the cake-eating closed form

Nothing here plots. Plotting lives in the run scripts and the notebook.
"""
from .household import Household, utility, marginal_utility
from .grid import asset_grid
from .bellman import bellman_step
from .vfi import Solution, initial_guess, solve_vfi
from .backward import FiniteSolution, solve_backward
from .simulate import simulate, simulate_finite
from .checks import euler_residuals, cake_eating_consumption, cake_eating_path, life_cycle_income
