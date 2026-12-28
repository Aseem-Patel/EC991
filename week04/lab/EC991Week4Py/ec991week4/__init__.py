"""
EC991 week 4 lab: the Aiyagari equilibrium. The loop is written once; only the
household step changes, between value function iteration with and without
interpolation and the endogenous grid method.

From week 3, with the slide numbers still those of the week 3 tutorial:

  household.py   parameters (beta, gamma, phi, r, w), R = 1 + r, CRRA utility, w_from_r
  grids.py       the asset grid, equal or growth-rate spacing, a_1 = -phi
  markov.py      Tauchen and Rouwenhorst, the stationary distribution, chain
                 moments, and a chain simulated from given shocks
  bellman.py     one Bellman step by brute-force grid search: V P' and the loop
  interpolation.py  linear interpolation and the natural cubic spline
  optimise.py    golden-section search and Brent's method (maximisation)
  bellman_interp.py one Bellman step by interpolate-then-optimise
  checks.py      chain against AR(1), monotone policy, gap between two policies

New this week, in the order of the lecture slides:

  vfi_speedups.py  monotonicity and concavity in the grid search; Howard's updates
  vfi.py         iterate any Bellman step to its fixed point (from week 3, now
                 with Howard's updates and a warm start)
  egm.py         the endogenous grid method
  euler_errors.py  how accurate is a solution?
  distribution.py  the histogram: Young's lottery, Q, the stationary distribution
  simulate.py    the same distribution by Monte Carlo
  equilibrium.py the economy, the methods behind one name, the loop on r
  statistics.py  the table of model statistics, MPCs, densities, the joint table

Nothing here plots or prints. Plotting lives in the run scripts and the notebook.
"""
from .household import Household, utility, w_from_r
from .grids import asset_grid
from .markov import normal_cdf, tauchen, rouwenhorst, stationary, chain_moments, simulate_chain
from .bellman import bellman_step
from .interpolation import LinearInterp, CubicSpline, linear_eval, spline_eval
from .optimise import golden_section, brent
from .bellman_interp import bellman_step_interp
from .vfi_speedups import bellman_step_fast, howard_update
from .vfi import Solution, initial_guess, solve_vfi
from .egm import marginal_utility, inverse_marginal_utility, endogenous_assets, egm_step, solve_egm
from .euler_errors import euler_error, euler_errors
from .distribution import young_weights, policy_on_grid, build_Q, stationary_distribution, absorbing_states
from .simulate import simulate_panel
from .equilibrium import (Economy, dense_economy, setup, capital_demand, solve_household, excess_demand,
                          Equilibrium, solve_equilibrium)
from .statistics import percentile, wealth_inequality, model_stats, mpc, conditional_density, joint_table, panel_table
from .checks import chain_vs_ar1, policy_monotone, compare_policies
