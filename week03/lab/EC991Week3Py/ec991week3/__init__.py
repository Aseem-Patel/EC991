"""
EC991 week 3 lab: the household problem with income risk, solved by value
function iteration on a grid of assets and a Markov chain for income.

The files are in the order of the tutorial slides:

  household.py   parameters (beta, gamma, phi, r, w), R = 1 + r, CRRA utility, w_from_r
  grids.py       the asset grid, equal or growth-rate spacing, a_1 = -phi
  markov.py      Tauchen and Rouwenhorst, the stationary distribution, chain
                 moments, and a chain simulated from given shocks
  bellman.py     one Bellman step by brute-force grid search: V P' and the loop
  interpolation.py  linear interpolation and the natural cubic spline
  optimise.py    golden-section search and Brent's method (maximisation)
  bellman_interp.py one Bellman step by interpolate-then-optimise
  vfi.py         iterate either step to its fixed point
  checks.py      chain against AR(1), monotone policy, gap between two policies

Nothing here plots or prints. Plotting lives in the run scripts and the notebook.
"""
from .household import Household, utility, w_from_r
from .grids import asset_grid
from .markov import normal_cdf, tauchen, rouwenhorst, stationary, chain_moments, simulate_chain
from .bellman import bellman_step
from .interpolation import LinearInterp, CubicSpline, linear_eval, spline_eval
from .optimise import golden_section, brent
from .bellman_interp import bellman_step_interp
from .vfi import Solution, initial_guess, solve_vfi
from .checks import chain_vs_ar1, policy_monotone, compare_policies
