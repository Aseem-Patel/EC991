"""
EC991 week 8 lab: sequence-space Jacobians and continuous-time methods.

Shared tools, from weeks 3, 4 and 7:

  markov.py       Rouwenhorst and the stationary distribution
  tools.py        the asset grid, linear interpolation, CRRA marginal utility,
                  Young's lottery
  aiyagari.py     week 7's economy, one EGM step backwards in time, the steady
                  state

Part A, the sequence-space Jacobian (lecture, Part 1):

  transition.py   the household block (households backwards, the distribution
                  forwards), the firm block, H(Z, K) = A - K, and week 7's
                  shooting algorithm
  ssj.py          the household Jacobians directly and by the fake news
                  algorithm, the chain rule to H_K and H_Z, linear impulse
                  responses, and the quasi-Newton method

Part B, continuous time (lecture, Part 2):

  hjb.py          the growth model's HJB equation on a grid: the upwind scheme,
                  the explicit and the implicit methods

Nothing here plots, prints or times. That lives in the run scripts.
"""
from .markov import rouwenhorst, stationary
from .tools import (asset_grid, LinearInterp, linear_eval, marginal_utility, inverse_marginal_utility,
                    young_weights, move_assets)
from .aiyagari import (Economy, setup, prices, income, egm_backward, stationary_distribution, SteadyState,
                       solve_steady_state)
from .transition import (household_backward, household_forward, household_block, price_paths, market_clearing,
                         solve_shooting, mit_shock_path)
from .ssj import (jacobian_direct, expectation_step, jacobian_fake_news, SSJ, ssj_jacobians, linear_irf,
                  solve_newton)
from .hjb import (Growth, steady_state_capital, capital_grid, utility, upwind, hjb_residual, initial_guess,
                  HJBSolution, cfl_step, hjb_explicit, drift_matrix, hjb_implicit, capital_path)
