from collections import namedtuple

import numpy as np

from .tools import gini, top_share

# >>> aggregate_series
Series = namedtuple("Series", "t Z N K Y I C")


def aggregate_series(eq):
    """
    The aggregate time series after the burn-in: productivity Z_t, capital K_t,
    labour N_t = N(Z_t), output Y_t = Z_t K_t^alpha N_t^(1-alpha), investment
    I_t = K_{t+1} - (1 - delta) K_t and consumption C_t = Y_t - I_t (the goods market).
    The last date is dropped, because I_t needs K_{t+1}.
    """
    eco, K = eq.eco, eq.K
    t = np.arange(eco.T_burn, len(K) - 1)
    Z = eco.Z[eq.zpath[t]]
    N = eq.s.N[eq.zpath[t]]
    Y = Z * K[t] ** eco.alpha * N ** (1 - eco.alpha)
    I = K[t + 1] - (1 - eco.delta) * K[t]
    return Series(t, Z, N, K[t], Y, I, Y - I)
# <<< aggregate_series


# >>> business_cycle_stats
BusinessCycle = namedtuple("BusinessCycle", "mean_K corr_CY sd_I corr_YY4 mean_Y sd_logY")


def business_cycle_stats(eq):
    """
    The columns of slide 44 (Krusell and Smith's Table 2): the mean of K,
    corr(C_t, Y_t), the standard deviation of I_t and corr(Y_t, Y_{t-4}), from the
    levels of the simulated series.
    """
    x = aggregate_series(eq)

    def sd(v):
        return np.std(v, ddof=1)

    def corr(u, v):
        return np.sum((u - np.mean(u)) * (v - np.mean(v))) / ((len(u) - 1) * sd(u) * sd(v))

    return BusinessCycle(np.mean(x.K), corr(x.C, x.Y), sd(x.I), corr(x.Y[4:], x.Y[:-4]), np.mean(x.Y), sd(np.log(x.Y)))
# <<< business_cycle_stats


# >>> wealth_stats
Wealth = namedtuple("Wealth", "top1 top5 top10 top20 top30 at_limit gini")


def wealth_stats(eq):
    """
    The wealth distribution at the end of the simulation (slide 43): the shares of
    wealth held by the top 1, 5, 10, 20 and 30%, the share of households at the
    borrowing limit, and the Gini coefficient. The distribution's mass over assets
    is `lam` summed over endowments.
    """
    a, m = eq.s.a_dist, np.sum(eq.lam, axis=1)
    top = [100 * top_share(a, m, x) for x in (0.01, 0.05, 0.10, 0.20, 0.30)]
    return Wealth(*top, at_limit=m[0] / np.sum(m), gini=gini(a, m))
# <<< wealth_stats
