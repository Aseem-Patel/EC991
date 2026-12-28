from collections import namedtuple

import numpy as np
from numba import vectorize


# >>> normal_cdf
@vectorize(["float64(float64)"], cache=True)
def normal_cdf(x):
    """
    Standard normal CDF Phi(x), by Abramowitz and Stegun 7.1.26 (absolute error
    below 1.5e-7). The same formula as in the Julia package, so that both give the
    same numbers; `scipy.stats.norm.cdf` is the library version.
    Written for one number; `@vectorize` makes it work on arrays too.
    """
    z = abs(x) / np.sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    erfz = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * np.exp(-z**2)
    return (1 + erfz) / 2 if x >= 0 else (1 - erfz) / 2
# <<< normal_cdf


# >>> tauchen
def tauchen(n_y, rho, sigma, m=3.0):
    """
    Tauchen's method for log y' = rho log y + sigma eps, eps ~ N(0, 1). Returns the grid
    logy = [log y_1, ..., log y_{n_y}], equally spaced at distance d with
    -log y_1 = log y_{n_y} = m sigma/sqrt(1-rho^2), and the transition matrix P, with P[j, k]
    the probability that log y' falls in the bin around log y_k given log y_j; the
    two outer bins run to -inf and +inf.
    """
    logy_max = m * sigma / np.sqrt(1 - rho**2)
    logy = np.linspace(-logy_max, logy_max, n_y)
    d = logy[1] - logy[0]
    P = np.zeros((n_y, n_y))
    for j in range(n_y):
        mu = rho * logy[j]                    # mean of log y' given log y_j
        P[j, 0] = normal_cdf((logy[0] - mu + d / 2) / sigma)
        P[j, -1] = 1 - normal_cdf((logy[-1] - mu - d / 2) / sigma)
        for k in range(1, n_y - 1):
            P[j, k] = normal_cdf((logy[k] - mu + d / 2) / sigma) - normal_cdf((logy[k] - mu - d / 2) / sigma)
    return logy, P
# <<< tauchen


# >>> rouwenhorst
def rouwenhorst(n_y, rho, sigma):
    """
    Rouwenhorst's method for the same AR(1). The grid logy is n_y equally
    spaced points between -+ sqrt(n_y - 1) sigma/sqrt(1-rho^2). P starts from the 2 x 2 matrix
    with p = (1+rho)/2 on the diagonal and is built up one state at a time: four
    copies of the previous matrix in the four corners, weighted p, 1-p, 1-p, p,
    added, and the interior rows halved. The chain matches the variance and the
    autocorrelation of the AR(1) exactly, for any n_y.
    """
    p = (1 + rho) / 2
    logy_max = np.sqrt(n_y - 1) * sigma / np.sqrt(1 - rho**2)
    P = np.array([[p, 1 - p], [1 - p, p]])
    for k in range(3, n_y + 1):
        Z = np.zeros((k, k))
        Z[:-1, :-1] += p * P
        Z[:-1, 1:] += (1 - p) * P
        Z[1:, :-1] += (1 - p) * P
        Z[1:, 1:] += p * P
        Z[1:-1, :] /= 2
        P = Z
    return np.linspace(-logy_max, logy_max, n_y), P
# <<< rouwenhorst


# >>> stationary
def stationary(P):
    """
    The stationary distribution pi of the chain: pi' P = pi' with the entries
    summing to one. Solved directly: the system (I - P') pi = 0 with its last
    equation replaced by sum(pi) = 1.
    """
    n_y = P.shape[0]
    A = np.eye(n_y) - P.T
    A[-1, :] = 1
    b = np.zeros(n_y)
    b[-1] = 1
    return np.linalg.solve(A, b)
# <<< stationary


# >>> chain_moments
ChainMoments = namedtuple("ChainMoments", "sd autocorr")


def chain_moments(logy, P):
    """
    Standard deviation and first-order autocorrelation of the chain on the grid
    `logy` with transition matrix P, both under its stationary distribution pi.
    With mean mu = Sum_j pi_j log y_j:

        var  = Sum_j pi_j (log y_j - mu)^2
        acov = Sum_j pi_j (log y_j - mu) Sum_k P_jk (log y_k - mu)

    Compare with sigma/sqrt(1-rho^2) and rho for the AR(1).
    """
    pi = stationary(P)
    mu = np.sum(pi * logy)
    dev = logy - mu
    var = np.sum(pi * dev**2)
    acov = np.sum(pi * dev * (P @ dev))
    return ChainMoments(sd=np.sqrt(var), autocorr=acov / var)
# <<< chain_moments


# >>> simulate_chain
def simulate_chain(grid, P, u, j0=None):
    """
    A path of the chain from state j0 (by default the middle one), driven by given
    uniform draws u: at date t the next state is the first k with
    P[j, 0] + ... + P[j, k] >= u[t]. Feeding the same u = Phi(eps) to two chains, and
    eps to the AR(1), puts all three on common shocks. u[0] is not used: the path
    starts at j0. Returns the values and the state indices, counted from 0.
    """
    T, n_y = len(u), P.shape[0]
    C = np.cumsum(P, axis=1)
    idx = np.full(T, (n_y - 1) // 2 if j0 is None else j0)
    for t in range(1, T):
        idx[t] = min(np.searchsorted(C[idx[t - 1]], u[t]), n_y - 1)
    return grid[idx], idx
# <<< simulate_chain
