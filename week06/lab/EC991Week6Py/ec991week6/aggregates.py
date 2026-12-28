from collections import namedtuple

import numpy as np

Aggregates = namedtuple("Aggregates", "p M B Y C Nd Ns N_prod N_entry T Pi entry_rate exit_rate avg_size avg_z "
                                      "job_creation job_destruction")
Misallocation = namedtuple("Misallocation", "mpl_gap mpl_gap_emp Omega output_lost share_inactive")
SizeDistribution = namedtuple("SizeDistribution", "cutoffs firms employment")


# >>> aggregates
def aggregates(eq):
    """
    The equilibrium's aggregates (tutorial slides 11 to 13), with m = n_k the employment a
    firm inherits and n = n^d(z_i, n_k) the employment it chooses:

        Y   = Sum mu(z, m) (z n^eta - c_f)                       output, net of fixed costs
        N^d = Sum mu(z, m) n + M c_e                             labour demand: production and entry
        T   = Sum mu(z, m) tau (max{0, m - n} + chi(z, m) n)     firing taxes, rebated to the household
        Pi  = p Y - N^d - T                                      profits net of entry costs
        C   = D_bar / p,   N^s = D_bar - Pi - T                  the household

    Goods market clearing, Y = C, holds by construction of M; labour market clearing,
    N^s = N^d, then follows from the household's budget. Also: the number of firms B,
    entry and exit rates, average size and productivity, and job flows. Job creation
    is the sum of hires; job destruction the sum of separations, by continuing firms
    and by exiting firms (which fire all their n workers). In a stationary
    equilibrium the two are equal.
    """
    mu, M, p, s, sol = eq.mu, eq.M, eq.p, eq.s, eq.sol
    eta, c_f, c_e, tau, D_bar = eq.eco.eta, eq.eco.c_f, eq.eco.c_e, eq.eco.tau, eq.eco.D_bar
    # every state (z_i, n_k): inherited m along the columns, chosen n, productivity z along the rows
    n_old = s.n[None, :]                           # m = n_k, inherited employment
    n_new = s.n[sol.pol]                           # n, chosen employment
    z = s.z[:, None]
    # the number of firms, and output net of fixed costs
    B = np.sum(mu)
    Y = np.sum(mu * (z * n_new**eta - c_f))
    # labour demand: workers in production, and workers who create the entrants
    N_prod = np.sum(mu * n_new)
    N_entry = c_e * M
    Nd = N_prod + N_entry
    # firing taxes: on workers let go by continuing firms, and on all n at firms that exit
    T = tau * np.sum(mu * (np.maximum(0.0, n_old - n_new) + sol.chi * n_new))
    Pi = p * Y - Nd - T
    # the household: demand, and the labour supply its budget implies
    C = D_bar / p
    Ns = D_bar - Pi - T
    # job flows: hires, and separations (including every worker at an exiting firm)
    JC = np.sum(mu * np.maximum(0.0, n_new - n_old))
    JD = np.sum(mu * (np.maximum(0.0, n_old - n_new) + sol.chi * n_new))
    return Aggregates(p=p, M=M, B=B, Y=Y, C=C, Nd=Nd, Ns=Ns, N_prod=N_prod, N_entry=N_entry, T=T, Pi=Pi,
                      entry_rate=M / B, exit_rate=np.sum(mu * sol.chi) / B,
                      avg_size=N_prod / B, avg_z=np.sum(mu * z) / B,
                      job_creation=JC / N_prod, job_destruction=JD / N_prod)
# <<< aggregates


# >>> misallocation
def misallocation(eq):
    """
    How far the allocation of labour is from the efficient one (tutorial slides 35 to 37).

    Without firing costs every firm hires until p z f'(n) = 1: the marginal product
    of labour equals the real wage 1/p everywhere. With them, firms inside the
    inaction region keep n = m, and the marginal products spread out. Two measures:

    `mpl_gap`: the average over firms of

        |z f'(n) - 1/p| / (1/p) x 100 = |p eta z n^(eta-1) - 1| x 100,   n = n^d(z, m),

    with weights mu(z, m), over firms with n > 0 (at n = 0 the marginal product is
    infinite).
    `mpl_gap_emp` weights each firm by its employment instead.

    `output_lost`: week 5's Omega, applied to the equilibrium. Take the same firms and the
    same production labour N = Sum mu(z, m) n, reallocate the workers so that marginal
    products are equal, and compare output:

        Omega = Sum mu(z, m) z n^eta / (Z N^eta),   Z = (Sum mu(z, m) z^{1/(1-eta)})^{1-eta},
        output_lost = 100 (1 - Omega).

    `share_inactive`: the share of firms (n > 0) that keep their inherited employment, n = m.
    """
    mu, p, s, sol, eta = eq.mu, eq.p, eq.s, eq.sol, eq.eco.eta
    n_new = s.n[sol.pol]                               # chosen n at every state
    z = np.repeat(s.z[:, None], len(s.n), axis=1)
    # the MPL gap, over firms with n > 0 (at n = 0 the marginal product is infinite)
    pos = n_new > 0
    gap = np.abs(p * eta * z[pos] * n_new[pos] ** (eta - 1) - 1) * 100
    mpl_gap = np.sum(mu[pos] * gap) / np.sum(mu[pos])
    mpl_gap_emp = np.sum(mu[pos] * n_new[pos] * gap) / np.sum(mu[pos] * n_new[pos])
    # Omega: actual output over Z N^eta, the output of the same firms and workers allocated efficiently
    N = np.sum(mu * n_new)
    Z = np.sum(mu * z ** (1 / (1 - eta))) ** (1 - eta)
    Omega = np.sum(mu * z * n_new**eta) / (Z * N**eta)
    # inactive: firms whose chosen n is the n they inherited
    stays = sol.pol == np.arange(len(s.n))
    share_inactive = np.sum(mu[pos & stays]) / np.sum(mu[pos])
    return Misallocation(mpl_gap, mpl_gap_emp, Omega, 100 * (1 - Omega), share_inactive)
# <<< misallocation


# >>> size_distribution
def size_distribution(eq, cutoffs):
    """
    Cumulative shares of firms and of employment in firms with at most each cutoff
    of workers n, for example 10, 20, 50, 100 and 1000.
    """
    n_new = eq.s.n[eq.sol.pol]                         # chosen n at every state
    emp = eq.mu * n_new                                # employment at every state
    # the shares of firms and of workers at states with n <= each cutoff
    firms = np.array([np.sum(eq.mu[n_new <= c]) / np.sum(eq.mu) for c in cutoffs])
    employment = np.array([np.sum(emp[n_new <= c]) / np.sum(emp) for c in cutoffs])
    return SizeDistribution(cutoffs, firms, employment)
# <<< size_distribution
