from collections import namedtuple

import numpy as np

from .distribution import cohorts, exit_transition

IndustryStats = namedtuple("IndustryStats", "p M z_tilde firms entry_rate exit_rate Y demand avg_size mean_age "
                                            "N_prod N_fixed N_entry N profits")
SizeDistribution = namedtuple("SizeDistribution", "firms employment")
AgeProfile = namedtuple("AgeProfile", "age survival avg_size exit_rate")


# >>> industry_stats
def industry_stats(eq):
    """
    The equilibrium's statistics (tutorial slides 21 and 22). Prices and the entry margin:
    the price p, the mass of entrants M, the exit threshold z_tilde. The industry: the
    number of firms Sum mu; the entry rate M / Sum mu, which equals the exit rate in a
    stationary equilibrium; output Y = Sum y mu, which equals demand D_bar / p; average
    firm size in production workers; mean firm age. Labour, by use: production
    Sum n mu, the fixed cost c_f Sum mu paid by every producing firm, and entry c_e M.
    """
    mu, n, y, pi, M, p = eq.mu, eq.n, eq.y, eq.pi, eq.M, eq.p
    c_e, c_f = eq.ind.c_e, eq.ind.c_f
    firms = np.sum(mu)
    F_hat = exit_transition(eq.s.F, eq.chi)
    # mean age: Sum_a a (F_hat')^a g / Sum_a (F_hat')^a g, both sums in closed form
    A = np.eye(len(mu)) - F_hat.T
    x = np.linalg.solve(A, eq.s.g)
    mean_age = np.sum(np.linalg.solve(A, F_hat.T @ x)) / np.sum(x)
    N_prod = np.sum(n * mu)
    return IndustryStats(p=p, M=M, z_tilde=eq.z_tilde, firms=firms, entry_rate=M / firms,
                         exit_rate=np.sum(eq.chi * mu) / firms, Y=np.sum(y * mu), demand=eq.ind.D_bar / p,
                         avg_size=N_prod / firms, mean_age=mean_age, N_prod=N_prod, N_fixed=c_f * firms,
                         N_entry=c_e * M, N=N_prod + c_f * firms + c_e * M, profits=np.sum(pi * mu))
# <<< industry_stats


# >>> size_distribution
def size_distribution(eq, edges):
    """
    Shares of firms and of employment by size class, size meaning production
    workers n(z): bin k holds firms with edges[k] <= n < edges[k+1]. Returns the two
    vectors of shares; each sums to one.
    """
    firms, emp = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for i in range(len(eq.mu)):
        k = np.searchsorted(edges, eq.n[i], side="right") - 1
        if not 0 <= k < len(edges) - 1:
            continue
        firms[k] += eq.mu[i]
        emp[k] += eq.mu[i] * eq.n[i]
    return SizeDistribution(firms=firms / np.sum(eq.mu), employment=emp / np.sum(eq.mu * eq.n))
# <<< size_distribution


# >>> age_profile
def age_profile(eq, A):
    """
    What happens to a cohort of entrants as it ages (lecture slides 78 to 80), for a = 0, ..., A:
    `survival`, the share of the cohort still producing at age a; `avg_size`, mean
    production workers of the survivors; `exit_rate`, the share of age-a firms that
    exit at the end of the year.
    """
    F_hat = exit_transition(eq.s.F, eq.chi)
    C = cohorts(F_hat, eq.s.g, A)
    mass = np.sum(C, axis=0)
    return AgeProfile(age=np.arange(A + 1), survival=mass / mass[0], avg_size=eq.n @ C / mass,
                      exit_rate=eq.chi @ C / mass)
# <<< age_profile
