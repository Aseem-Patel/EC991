from typing import Callable, NamedTuple

import numpy as np
from numba import njit


# >>> Diffusion
class Diffusion(NamedTuple):
    """
    A diffusion dx = mu(x) dt + sigma(x) dW (lecture, Part 1): mu is the drift, the
    expected change per unit of time at level x, and sigma the diffusion, so sigma(x)^2 is
    the variance of the change per unit of time. Both are functions of the level x,
    compiled with @njit. Parameters go in `args`: the drift at x is mu(x, *args).
    """
    mu: Callable
    sigma: Callable
    args: tuple = ()
# <<< Diffusion


# >>> examples
@njit
def constant_drift(x, mu, sigma):
    return mu


@njit
def constant_diffusion(x, mu, sigma):
    return sigma


@njit
def ou_drift(x, theta, x_bar, sigma):
    return theta * (x_bar - x)


@njit
def ou_diffusion(x, theta, x_bar, sigma):
    return sigma


@njit
def proportional_drift(x, mu, sigma):
    return mu * x


@njit
def proportional_diffusion(x, mu, sigma):
    return sigma * x


def brownian_motion(mu=0.0, sigma=1.0):
    """Brownian motion with drift: mu(x) = mu, sigma(x) = sigma."""
    return Diffusion(constant_drift, constant_diffusion, (float(mu), float(sigma)))


def ornstein_uhlenbeck(theta=1.0, x_bar=0.0, sigma=1.0):
    """Ornstein-Uhlenbeck: mu(x) = theta (x_bar - x), sigma(x) = sigma."""
    return Diffusion(ou_drift, ou_diffusion, (float(theta), float(x_bar), float(sigma)))


def geometric_brownian_motion(mu=0.05, sigma=0.2):
    """Geometric Brownian motion: mu(x) = mu x, sigma(x) = sigma x."""
    return Diffusion(proportional_drift, proportional_diffusion, (float(mu), float(sigma)))
# <<< examples


# >>> simulate
@njit
def simulate_loop(X, mu, sigma, args, dt, rng):
    n, paths = X.shape[0] - 1, X.shape[1]
    for p in range(paths):
        for k in range(n):
            x = X[k, p]
            X[k + 1, p] = x + mu(x, *args) * dt + sigma(x, *args) * np.sqrt(dt) * rng.standard_normal()


def simulate(d, x0, T=10.0, dt=0.01, paths=1, seed=1):
    """
    Simulate `paths` independent draws of the diffusion d from x(0) = x0 up to
    date T by the Euler-Maruyama scheme, the construction of the lecture applied
    period by period:

        x(t + dt) = x(t) + mu(x(t)) dt + sigma(x(t)) eps_t sqrt(dt),    eps_t ~ N(0, 1).

    Returns the dates t (length n + 1, with n = T/dt) and a matrix X whose column
    p is path p, X[k, p] = x(t_k). Python counts from 0, so t_0 = 0 and X[0, p] = x0.
    The compiled loop is `simulate_loop`.
    """
    n = round(T / dt)
    t = np.linspace(0, n * dt, n + 1)
    X = np.zeros((n + 1, paths), order="F")                   # order F: each path is contiguous
    X[0, :] = x0
    simulate_loop(X, d.mu, d.sigma, d.args, dt, np.random.default_rng(seed))
    return t, X
# <<< simulate


# >>> ou_moments
def ou_mean(x0, t, theta=1.0, x_bar=0.0):
    """
    The exact mean of an Ornstein-Uhlenbeck process at date t, given x(0) = x0:

        E[x(t)] = x_bar + (x0 - x_bar) e^(-theta t).
    """
    return x_bar + (x0 - x_bar) * np.exp(-theta * t)


def ou_variance(t, theta=1.0, sigma=1.0):
    """
    The exact variance of an Ornstein-Uhlenbeck process at date t, given x(0):

        Var[x(t)] = sigma^2 (1 - e^(-2 theta t)) / (2 theta)  ->  sigma^2 / (2 theta) as t -> infinity,

    the variance of the stationary distribution N(x_bar, sigma^2/(2 theta)).
    """
    return sigma**2 * (1 - np.exp(-2 * theta * t)) / (2 * theta)
# <<< ou_moments


# >>> simulate_ou_exact
@njit(cache=True)
def ou_exact_loop(X, x_bar, kappa, s, rng):
    n, paths = X.shape[0] - 1, X.shape[1]
    for p in range(paths):
        for k in range(n):
            X[k + 1, p] = x_bar + kappa * (X[k, p] - x_bar) + s * rng.standard_normal()


def simulate_ou_exact(x0, theta=1.0, x_bar=0.0, sigma=1.0, T=10.0, dt=0.01, paths=1, seed=1):
    """
    The Ornstein-Uhlenbeck process simulated without Euler-Maruyama's error: over
    a period of length dt, x(t + dt) given x(t) is normal with the mean and the
    variance above, with t replaced by dt and x0 by x(t),

        x(t + dt) = x_bar + (x(t) - x_bar) e^(-theta dt) + sigma sqrt((1 - e^(-2 theta dt))/(2 theta)) eps_t.

    With the same seed it uses the same shocks eps_t as `simulate`, so the two can be
    compared path by path. It is an AR(1) with autocorrelation e^(-theta dt); the
    lecture's AR(1), which is Euler-Maruyama with dt = 1, uses 1 - theta dt instead.
    """
    n = round(T / dt)
    t = np.linspace(0, n * dt, n + 1)
    kappa, s = np.exp(-theta * dt), np.sqrt(ou_variance(dt, theta=theta, sigma=sigma))   # autocorrelation, shock size
    X = np.zeros((n + 1, paths), order="F")
    X[0, :] = x0
    ou_exact_loop(X, float(x_bar), kappa, s, np.random.default_rng(seed))
    return t, X
# <<< simulate_ou_exact


# >>> poisson_count
@njit(cache=True)
def poisson_loop(N, probability, rng):
    n, paths = N.shape[0] - 1, N.shape[1]
    for p in range(paths):
        for k in range(n):
            N[k + 1, p] = N[k, p] + (rng.random() < probability)


def poisson_count(lam, T=10.0, dt=0.01, paths=1, seed=1):
    """
    The Poisson count N(t) built as in the lecture: in each period of length dt an
    event arrives with probability lam dt, independently across periods. Returns the
    dates t and a matrix N with N[k, p] the number of events up to t_k on path p.
    As dt -> 0, N(t) ~ Poisson(lam t), with mean and variance lam t.
    """
    n = round(T / dt)
    t = np.linspace(0, n * dt, n + 1)
    N = np.zeros((n + 1, paths), dtype=np.int64, order="F")
    poisson_loop(N, lam * dt, np.random.default_rng(seed))
    return t, N
# <<< poisson_count


# >>> two_state_path
@njit(cache=True)
def two_state_loop(j, lam1, lam2, dt, rng):
    for k in range(len(j) - 1):
        leave = rng.random() < (lam1 if j[k] == 0 else lam2) * dt
        j[k + 1] = 1 - j[k] if leave else j[k]


def two_state_path(lam1, lam2, T=100.0, dt=0.01, start=0, seed=1):
    """
    A state that switches at Poisson rates: in state 1 the switch to state 2
    arrives at rate lam1, in state 2 the switch back at rate lam2. Over a period of
    length dt the state is left with probability lam_j dt. Returns the dates t and
    the state j(t) at each date. Python counts from 0, so j = 0 is state 1 and j = 1 is state 2.
    """
    n = round(T / dt)
    t = np.linspace(0, n * dt, n + 1)
    j = np.zeros(n + 1, dtype=np.int64)
    j[0] = start
    two_state_loop(j, float(lam1), float(lam2), dt, np.random.default_rng(seed))
    return t, j
# <<< two_state_path


# >>> time_shares
def time_shares(j):
    """
    The share of dates spent in state 1 (j = 0) and in state 2 (j = 1). In the long run
    these are lam2/(lam1 + lam2) and lam1/(lam1 + lam2): the mass leaving state 1, lam1 g1,
    equals the mass arriving from state 2, lam2 g2.
    """
    return float(np.mean(j == 0)), float(np.mean(j == 1))
# <<< time_shares
