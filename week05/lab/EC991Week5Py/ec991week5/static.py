"""
The static economy of the lecture's first part: a fixed set of firms, labour
the only input, y = z n^eta with 0 < eta < 1. Every function takes the firms'
productivities z and, where it matters, their weights m (the mass of firms at
each z, all ones for a list of firms).
"""
from collections import namedtuple

import numpy as np

Allocation = namedtuple("Allocation", "n y Y")
PlannerEntry = namedtuple("PlannerEntry", "N_p M Y")


# >>> efficient_allocation
def efficient_allocation(z, N, eta, m=1.0):
    """
    The planner's split of N workers across firms (lecture slide 17): marginal
    products are equal, eta z_i n_i^(eta-1) = mu, so n_i is proportional to z_i^(1/(1-eta)).
    Returns the employment of each firm, its output and total output Y.
    """
    # each firm's weight: employment is proportional to z^(1/(1-eta))
    s = z ** (1 / (1 - eta))
    # share out the N workers in proportion to the weights
    n = N * s / np.sum(m * s)
    # output of each firm, then total output over all firms
    y = z * n**eta
    return Allocation(n, y, Y=np.sum(m * y))
# <<< efficient_allocation


# >>> aggregate_tfp
def aggregate_tfp(z, eta, m=1.0):
    """
    Aggregate TFP in Y = Z N^eta (slides 20 and 21): Z = (Sum_i m_i z_i^(1/(1-eta)))^(1-eta). Firms
    with high z count for more than their share, because they hire more: Z is a
    power mean of productivity, scaled by the number of firms.
    """
    return np.sum(m * z ** (1 / (1 - eta))) ** (1 - eta)
# <<< aggregate_tfp


# >>> allocation_with_wedges
def allocation_with_wedges(z, tau, N, eta, m=1.0):
    """
    Firms facing wedges tau_i (slides 25 and 26) hire until eta (1 + tau_i) z_i n_i^(eta-1) = w.
    The wage clears the labour market, so n_i is proportional to ((1 + tau_i) z_i)^(1/(1-eta)).
    Returns employment, output and total output.
    """
    # hiring as if productivity were (1 + tau) z ...
    n = efficient_allocation((1 + tau) * z, N, eta, m).n
    # ... but producing with the true z
    y = z * n**eta
    return Allocation(n, y, Y=np.sum(m * y))
# <<< allocation_with_wedges


# >>> misallocation
def misallocation(z, tau, eta, m=1.0):
    """
    The misallocation term Omega in Y = Z Omega N^eta (slides 27 and 28), Omega in (0, 1]. With
    x_i = z_i^(1/(1-eta)) and t_i = 1 + tau_i:

        Omega = Sum m x t^(eta/(1-eta)) / [ (Sum m x t^(1/(1-eta)))^eta (Sum m x)^(1-eta) ]

    Omega = 1 when every firm faces the same wedge, which then moves only the wage.
    """
    # x_i = z_i^(1/(1-eta)): how much firm i would hire without wedges
    x = z ** (1 / (1 - eta))
    # t_i = 1 + tau_i: how much the wedge scales firm i's productivity when hiring
    t = 1 + tau
    # numerator: output with wedges; denominator: the same labour, allocated efficiently
    return np.sum(m * x * t ** (eta / (1 - eta))) / (np.sum(m * x * t ** (1 / (1 - eta))) ** eta * np.sum(m * x) ** (1 - eta))
# <<< misallocation


# >>> planner_entry
def planner_entry(N, c_e, eta, Z=1.0):
    """
    Slides 35 to 39: each firm costs c_e workers to create, so the planner chooses
    the number of firms M and production workers N_p to maximise Z M^(1-eta) N_p^eta
    subject to c_e M + N_p = N. Solution: N_p = eta N and M = (1-eta) N / c_e, and output
    Y = Z eta^eta (1-eta)^(1-eta) c_e^(-(1-eta)) N.
    """
    N_p = eta * N
    M = (1 - eta) * N / c_e
    return PlannerEntry(N_p, M, Y=Z * M ** (1 - eta) * N_p**eta)
# <<< planner_entry
