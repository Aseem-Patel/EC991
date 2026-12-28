"""
EC991 week 5 lab: the Hopenhayn (1992) model of industry dynamics. Firms differ
in productivity, which follows a Markov chain; they pay a fixed cost to stay
and an entry cost to come in. The equilibrium has two blocks: the price comes
from free entry alone, then the mass of entrants from the goods market.

From week 3, as they were:

  markov.py       the normal CDF, Tauchen (now around a mean), the stationary
                  distribution, and a discretised normal for the entrants

New this week, in the order of the lecture slides:

  static.py       the static economy: the efficient allocation, aggregate TFP,
                  misallocation from wedges, the planner's choice of entry
  industry.py     the parameters, the grid and chain, the static profit problem
  bellman.py      the incumbent's Bellman equation: VFI, Howard, policy iteration,
                  and the exit threshold between grid points
  entry.py        the value of entry and the price that makes it zero
  distribution.py the measure of firms: exits, entrants, cohorts
  equilibrium.py  the mass of entrants and the equilibrium
  statistics.py   the table, the size distribution, the age profile
  simulate.py     a panel of individual firms simulated from the equilibrium

Nothing here plots or prints. Plotting lives in the run scripts and the notebook.
"""
from .markov import normal_cdf, tauchen, stationary, discretise_normal
from .static import efficient_allocation, aggregate_tfp, allocation_with_wedges, misallocation, planner_entry
from .industry import Industry, setup, static_decisions
from .bellman import (bellman_step, FirmSolution, evaluate_policy, solve_firm, solve_policy_iteration,
                      exit_threshold, exit_lottery)
from .entry import entry_value, solve_price
from .distribution import exit_transition, stationary_measure, cohorts
from .equilibrium import mass_of_entrants, Equilibrium, solve_equilibrium
from .statistics import industry_stats, size_distribution, age_profile
from .simulate import simulate_panel
