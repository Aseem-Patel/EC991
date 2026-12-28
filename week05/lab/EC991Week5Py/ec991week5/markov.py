import numpy as np
from numba import njit, vectorize


# >>> normal_cdf
@vectorize(["float64(float64)"], cache=True)
def normal_cdf(x):
    """
    Standard normal CDF Phi(x), by Abramowitz and Stegun 7.1.26 (absolute error
    below 1.5e-7). The same formula as in the Julia package, so that both give the
    same numbers; `scipy.stats.norm.cdf` is the library version. From week 3.
    Written for one number; `@vectorize` makes it work on arrays too.
    """
    z = abs(x) / np.sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    erfz = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * np.exp(-z**2)
    return (1 + erfz) / 2 if x >= 0 else (1 - erfz) / 2
# <<< normal_cdf


# >>> tauchen
@njit(cache=True)
def tauchen(n_z, rho, sigma, mean=0.0, m=3.0):
    """
    Tauchen's method (week 3) for an AR(1) around a mean:

        log z' - mean = rho (log z - mean) + sigma eps,   eps ~ N(0, 1).

    Returns the grid logz, n_z equally spaced points at distance d within
    mean +- m sigma/sqrt(1-rho^2), and the transition matrix F, with F[i, j] the probability
    that log z' falls in the bin around log z_j given log z_i; the two outer bins
    run to +-inf. Week 3's version is the case mean = 0.
    """
    width = m * sigma / np.sqrt(1 - rho**2)
    logz = np.linspace(mean - width, mean + width, n_z)
    d = logz[1] - logz[0]
    F = np.zeros((n_z, n_z))
    for i in range(n_z):
        mu = mean + rho * (logz[i] - mean)       # mean of log z' given log z_i
        F[i, 0] = normal_cdf((logz[0] - mu + d / 2) / sigma)
        F[i, -1] = 1 - normal_cdf((logz[-1] - mu - d / 2) / sigma)
        for j in range(1, n_z - 1):
            F[i, j] = normal_cdf((logz[j] - mu + d / 2) / sigma) - normal_cdf((logz[j] - mu - d / 2) / sigma)
    return logz, F
# <<< tauchen


# >>> stationary
def stationary(F):
    """
    The stationary distribution of the chain: f' F = f' with the entries summing to
    one. Solved directly: the system (I - F') f = 0 with its last equation replaced
    by sum(f) = 1. From week 3.
    """
    n = F.shape[0]
    A = np.eye(n) - F.T
    A[-1, :] = 1
    b = np.zeros(n)
    b[-1] = 1
    return np.linalg.solve(A, b)
# <<< stationary


# >>> discretise_normal
def discretise_normal(logz, mu, sigma):
    """
    The probabilities that a N(mu, sigma^2) draw of log z falls in the bin around each
    grid point: bins end halfway between neighbouring points, and the two outer
    bins run to +-inf. Used for an entrant distribution G that differs from the
    incumbents' invariant distribution.
    """
    edges = (logz[:-1] + logz[1:]) / 2
    cdf = np.concatenate(([0.0], normal_cdf((edges - mu) / sigma), [1.0]))
    return np.diff(cdf)
# <<< discretise_normal
