from collections import namedtuple

import numpy as np
from numba import njit

Panel = namedtuple("Panel", "firm year iz z n y age exit")


# >>> simulate_panel
@njit(cache=True)
def next_states(Fcum, iz, u):
    """
    Next year's grid index for every firm: firm f is at row iz[f] of F, and its uniform draw
    u[f] picks the first index where the row's cumulative probabilities reach it.
    """
    n_z = Fcum.shape[1]
    iz_next = np.zeros_like(iz)
    for f in range(len(iz)):
        iz_next[f] = min(np.searchsorted(Fcum[iz[f]], u[f]), n_z - 1)
    return iz_next


def simulate_panel(eq, T=10, N=1000, burn_in=100, rng=None):
    """
    A panel of individual firms simulated from the equilibrium `eq`, for `T` years.
    Each year has the timing of the law of motion mu' = F_hat' mu + M g:

      1. entrants arrive, each drawing its productivity from g, and produce at age 0;
      2. every firm produces n(z), y(z) at the equilibrium price;
      3. each firm exits with probability chi(z) (0 or 1 on the grid, a share in the
         lottery cell);
      4. survivors draw next year's productivity from row z of F, and age by one year.

    The number of entrants per year is N M / Sum mu, so the industry settles at about
    N firms. The simulation starts from an empty industry and runs `burn_in` years
    before recording, so the firms' ages are known and the cross-section has reached
    the stationary measure. Returns the panel as columns, one row per firm and year:
    `firm` (an id), `year` (1 to T), `iz` (grid index, counted from 0), `z`, `n`, `y`, `age` and
    `exit` (True if the firm leaves at the end of that year).
    """
    rng = np.random.default_rng() if rng is None else rng
    # entrants per year, so that the industry holds about N firms
    n_entrants = round(N * eq.M / np.sum(eq.mu))
    # cumulative probabilities: a uniform draw u picks the first index where the sum exceeds u
    G = np.cumsum(eq.s.g)
    Fcum = np.cumsum(eq.s.F, axis=1)
    # the firms alive at the start of the year: id, grid index, age
    ids, iz, age = (np.zeros(0, dtype=np.int64) for _ in range(3))
    next_id = 1
    # the panel, one block of rows per recorded year
    panel = []
    for t in range(1, burn_in + T + 1):
        # 1. entrants arrive, draw z from g, and start at age 0
        ids = np.append(ids, np.arange(next_id, next_id + n_entrants))
        iz = np.append(iz, np.minimum(np.searchsorted(G, rng.random(n_entrants)), len(G) - 1))
        age = np.append(age, np.zeros(n_entrants, dtype=np.int64))
        next_id += n_entrants
        # 3. each firm draws its exit decision: exit with probability chi at its grid point
        leaves = rng.random(len(iz)) < eq.chi[iz]
        # 2. after the burn-in, record what every firm produces this year
        if t > burn_in:
            year = np.full(len(ids), t - burn_in)
            panel.append((ids, year, iz, eq.s.z[iz], eq.n[iz], eq.y[iz], age, leaves))
        # 4. survivors move to next year's productivity, drawn from their row of F, and age
        stay = ~leaves
        ids, age = ids[stay], age[stay] + 1
        iz = next_states(Fcum, iz[stay], rng.random(np.sum(stay)))
    return Panel(*(np.concatenate(column) for column in zip(*panel)))
# <<< simulate_panel
