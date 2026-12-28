from collections import namedtuple

import numpy as np


# >>> percentile
def percentile(a, lam_a, p):
    """
    The asset level below which a share p of households lie, from the marginal
    distribution lam_a on the grid `a`, interpolating the cumulative distribution
    between grid points. The first grid point if p is below the mass there.
    """
    cdf = np.cumsum(lam_a)
    if p <= cdf[0]:
        return a[0]
    k = np.searchsorted(cdf, p) - 1
    if k >= len(a) - 1:
        return a[-1]
    return a[k] + (p - cdf[k]) / (cdf[k + 1] - cdf[k]) * (a[k + 1] - a[k])
# <<< percentile


# >>> wealth_inequality
Inequality = namedtuple("Inequality", "gini top10 top1")


def wealth_inequality(a, lam_a):
    """
    The Gini coefficient of wealth and the shares of it held by the top 10% and the
    top 1%, on the grid `a` with masses lam_a. Top shares split the mass of the node
    where the cut falls, so they do not jump with the grid.
    """
    total = np.sum(a * lam_a)
    S, area = 0.0, 0.0                           # wealth, area under the Lorenz curve
    for i in range(len(a)):
        S1 = S + a[i] * lam_a[i] / total
        area += lam_a[i] * (S + S1) / 2
        S = S1

    def top(q):
        mass, wealth = 0.0, 0.0
        for i in reversed(range(len(a))):
            if mass >= q:
                break
            take = min(lam_a[i], q - mass)
            mass += take
            wealth += take * a[i]
        return wealth / total

    return Inequality(1 - 2 * area, top(0.10), top(0.01))
# <<< wealth_inequality


# >>> model_stats
Stats = namedtuple("Stats", "r w K Ea N K_N Y A_Y at_limit constrained mean_a std_a p25 p50 p95 p99 gini top10 top1")


def model_stats(eq):
    """
    The statistics of slide 63. `at_limit` is the mass at the first grid point; it
    depends on the grid, because the lottery sends mass there
    from just above. `constrained` is the mass of households whose policy actually
    chooses a' = a_1.
    """
    alpha = eq.econ.alpha
    a_dist, N = eq.s.a_dist, eq.s.N
    lam_a = np.sum(eq.lam, axis=1)
    Y = eq.K**alpha * N ** (1 - alpha)
    mean_a = np.sum(a_dist * lam_a)
    return Stats(r=eq.r, w=eq.w, K=eq.K, Ea=eq.Ea, N=N, K_N=eq.K / N, Y=Y, A_Y=eq.Ea / Y,
                 at_limit=lam_a[0], constrained=np.sum(eq.lam[eq.g <= a_dist[0]]),
                 mean_a=mean_a, std_a=np.sqrt(np.sum(lam_a * (a_dist - mean_a) ** 2)),
                 p25=percentile(a_dist, lam_a, 0.25), p50=percentile(a_dist, lam_a, 0.50),
                 p95=percentile(a_dist, lam_a, 0.95), p99=percentile(a_dist, lam_a, 0.99),
                 **wealth_inequality(a_dist, lam_a)._asdict())
# <<< model_stats


# >>> mpc
def mpc(sol, hh):
    """
    The marginal propensity to consume out of a windfall (slide 64), by finite
    differences on the grid: MPC[i, j] = (c[i+1, j] - c[i, j]) / (R (a[i+1] - a[i])),
    because a unit of extra assets today is R units of extra resources. It belongs
    to the interval starting at a[i], and is one where the household consumes all of
    any extra resources.
    """
    return np.diff(sol.cpol, axis=0) / (hh.R * np.diff(sol.a)[:, None])
# <<< mpc


# >>> conditional_density
Density = namedtuple("Density", "a density at_limit")


def conditional_density(lam, a, j):
    """
    The density of assets given income state j on the interior grid points: mass at
    each node, divided by the income state's mass and by the width of the node's bin,
    half the gap on each side. Dividing by the width matters on a growth-rate grid,
    where the mass per node also reflects how far apart the nodes are. The first node
    holds a point mass, not a density, so it is returned separately: `at_limit`, the
    share of that income state at the first node.
    """
    total = np.sum(lam[:, j])
    width = (a[2:] - a[:-2]) / 2
    return Density(a[1:-1], lam[1:-1, j] / (total * width), lam[0, j] / total)
# <<< conditional_density


# >>> joint_table
def joint_table(lam, a, edges):
    """
    The joint distribution of wealth and income in a table: entry [b, j] is the mass
    with edges[b] <= a < edges[b+1] and income state j. The columns sum to the stationary
    distribution of income and everything sums to one.
    """
    T = np.zeros((len(edges) - 1, lam.shape[1]))
    b = np.clip(np.searchsorted(edges, a, side="right") - 1, 0, len(edges) - 2)   # the bin of each grid point
    for i in range(len(a)):
        T[b[i], :] += lam[i, :]
    return T
# <<< joint_table


# >>> panel_table
def panel_table(panel, edges, n_y):
    """The same table as `joint_table`, from the households of `simulate_panel`."""
    T = np.zeros((len(edges) - 1, n_y))
    b = np.clip(np.searchsorted(edges, panel.a, side="right") - 1, 0, len(edges) - 2)   # the bin of each household
    np.add.at(T, (b, panel.j), 1 / len(panel.a))
    return T
# <<< panel_table
