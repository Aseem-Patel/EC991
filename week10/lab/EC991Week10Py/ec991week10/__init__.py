"""
EC991 week 10 lab: growth through creative destruction.

Part A, one product line (the lecture, Aghion and Howitt 1992):

  aghion_howitt.py  the economy's parameters; the monopoly and the limit price;
                    wages and profits given the technology; the value of an
                    innovation; the return to research R(z), equilibrium
                    research employment by formula and by bisection; the two
                    growth rates; the planner's welfare and allocation
  innovations.py    innovations as Poisson arrivals: exact waiting times, the
                    dates and the count of innovations on a history, and the
                    value of an innovation and lifetime utility by simulation

Part B, many product lines owned by firms (Klette and Kortum 2004):

  klette_kortum.py  the parameters, the balanced growth path in closed form
                    and the stationary firm-size distribution
  firm_dynamics.py  a firm's moves between sizes as a matrix A: the firm's
                    Bellman equation on a grid of sizes, the size distribution
                    from A'mu + entry = 0, and firms simulated one by one
  economy.py        an economy of J product lines simulated one innovation at
                    a time: growth, entry, exit and the size distribution

Nothing here plots, prints or times. That lives in the run scripts.
"""
from .aghion_howitt import (AghionHowitt, monopoly_price, limit_price, markup, is_drastic, static_equilibrium,
                            innovation_value, profit_ratio, research_return, research_employment, solve_research,
                            growth_rate, expected_output_growth, welfare, planner_research)
from .innovations import (waiting_time, waiting_times, innovation_dates, innovation_counts, count_by,
                          discounted_profits, discounted_consumption)
from .klette_kortum import (KletteKortum, profit_share, incumbent_intensity, BGP, solve_bgp, bellman_residual,
                            size_distribution, firm_mass, firm_shares)
from .firm_dynamics import (size_generator, solve_firm_value, stationary_sizes, simulate_firms, expected_size,
                            size_variance, exit_probability)
from .economy import simulate_economy, size_shares
