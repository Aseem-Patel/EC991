"""
EC991 week 6 lab: Hopenhayn and Rogerson (1993). The week 5 industry, with three
changes: firing a worker costs tau, so inherited employment is a state; the household
supplies labour; and the fixed cost is paid in output. Firing costs open an
inaction region, in which firms keep their workers although their productivity
has changed, so marginal products differ across firms: misallocation.

From weeks 3 and 5, as they were:

  markov.py        the normal CDF, Tauchen around a mean, the stationary distribution

New this week, in the order of the tutorial slides:

  economy.py       the parameters, the grids for z and n, the firing cost
  firm.py          the incumbent's Bellman equation over (z, m), with m inherited
                   employment: the choice of n by exhaustive search over the
                   grid, VFI, the inaction region;
                   a faster search with the same answer, for comparison
  entry.py         the value of entry and the price that makes it zero
  distribution.py  the law of motion over (z, m) and its stationary measure
  equilibrium.py   the mass of entrants and the equilibrium
  aggregates.py    output, labour, taxes, profits, job flows; misallocation

Nothing here plots or prints. Plotting lives in the run scripts and the notebook.
"""
from .markov import normal_cdf, tauchen, stationary
from .economy import Economy, setup, firing_cost
from .firm import (choice_value, best_employment, best_employment_fast, bellman_step, FirmSolution, solve_firm,
                   inaction_region)
from .entry import entry_value, solve_price
from .distribution import law_of_motion, stationary_distribution
from .equilibrium import output_per_firm, Equilibrium, solve_equilibrium
from .aggregates import aggregates, misallocation, size_distribution
