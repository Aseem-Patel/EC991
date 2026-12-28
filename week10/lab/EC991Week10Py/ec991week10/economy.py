from dataclasses import dataclass

import numpy as np
from numba import njit

from .innovations import waiting_time
from .klette_kortum import KletteKortum


# >>> simulate_economy
@dataclass
class Economy:
    """
    A simulated economy. For the years 0, ..., T: log Q_t - log Q_0 = (innovations
    so far / J) log gamma and the number of firms. For each year the numbers of
    entrants and exits: entry[t] counts those between the dates t and t + 1. The
    number of lines of every firm alive at T, and the share of innovations made by
    incumbents.
    """
    years: np.ndarray
    logQ: np.ndarray
    firms: np.ndarray
    entry: np.ndarray
    exit: np.ndarray
    lines: np.ndarray
    incumbent_share: float
    J: int


def simulate_economy(*args, J=10_000, T=300, seed=1):
    """
    Called as simulate_economy(z, z_e, gamma) or as simulate_economy(m, b), with m a
    `KletteKortum` and b its balanced growth path.

    A Klette-Kortum economy with J product lines, one innovation at a time. Each
    line is hit at rate x = z + z_e, so the next innovation anywhere arrives at
    rate J x. When it does:

        1. it lands on a line drawn at random; that line climbs one rung
        2. with probability z / x the innovator is an incumbent: the owner of a
           second line drawn at random, so a firm with n lines is n times as
           likely as a firm with one; otherwise it is an entrant, a new firm
        3. the innovator takes the line, and the previous owner loses it and exits
           if it was its last

    At date 0 every line belongs to a different firm. Returns an `Economy`.
    """
    if isinstance(args[0], KletteKortum):
        m, b = args
        z, z_e, gamma = b.z, b.z_e, m.gamma
    else:
        z, z_e, gamma = args
    results = draw_economy(z, z_e, gamma, J, T, np.random.default_rng(seed))
    return Economy(np.arange(T + 1), *results, J)


@njit(cache=True)
def draw_economy(z, z_e, gamma, J, T, rng):
    x = z + z_e
    owner = np.arange(J)                       # owner[j]: the firm that produces line j
    lines = [1] * J                            # lines[f]: the number of lines of firm f
    logQ, firms = np.zeros(T + 1), np.full(T + 1, J)
    entry, exit = np.zeros(T, dtype=np.int64), np.zeros(T, dtype=np.int64)
    innovations, by_incumbents, alive = 0, 0, J
    t, year = waiting_time(J * x, rng), 1
    while year <= T:
        if t > year:                           # year passes before the next innovation: record
            logQ[year] = innovations / J * np.log(gamma)
            firms[year] = alive
            year += 1
            continue
        j = rng.integers(0, J)                 # step 1: the line that is improved
        if rng.random() < z / x:               # step 2: who innovates
            f = owner[rng.integers(0, J)]
            by_incumbents += 1
        else:
            lines.append(0)
            f = len(lines) - 1
            entry[year - 1] += 1
            alive += 1
        old = owner[j]                         # step 3: the line changes hands
        if f != old:
            owner[j] = f
            lines[f] += 1
            lines[old] -= 1
            if lines[old] == 0:
                exit[year - 1] += 1
                alive -= 1
        innovations += 1
        t += waiting_time(J * x, rng)
    alive_at_T = np.array([n for n in lines if n > 0])
    return logQ, firms, entry, exit, alive_at_T, by_incumbents / max(innovations, 1)
# <<< simulate_economy


# >>> size_shares
def size_shares(lines, N):
    """
    The share of firms with exactly n lines, for n = 1, ..., N, in a vector that
    holds each firm's number of lines.
    """
    return np.array([np.sum(lines == n) for n in range(1, N + 1)]) / len(lines)
# <<< size_shares
