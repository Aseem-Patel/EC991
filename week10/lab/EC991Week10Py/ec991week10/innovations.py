import numpy as np
from numba import njit


# >>> waiting_time
@njit(cache=True, error_model="numpy")        # rate = 0 gives T = inf: nothing ever arrives
def waiting_time(rate, rng):
    """
    One draw of the waiting time T until the next arrival of a Poisson process
    with arrival rate `rate`. The lecture's survival probability is

        Pr(T > s) = e^(-rate * s).

    Evaluated at the random date T itself, e^(-rate * T) is uniform on (0, 1). So
    draw a uniform number U and solve U = e^(-rate * T):

        T = -log(U) / rate.

    The mean of T is 1/rate. `rng` is NumPy's random number generator.
    """
    return -np.log(rng.random()) / rate


@njit(cache=True)
def waiting_times(rate, draws, rng):
    """`draws` independent waiting times, in an array."""
    T = np.empty(draws)
    for i in range(draws):
        T[i] = waiting_time(rate, rng)
    return T
# <<< waiting_time


# >>> innovation_dates
def innovation_dates(rate, T, seed=1):
    """
    The dates of all innovations in (0, T] on one history: add up independent
    waiting times until the sum passes T. No period dt is needed, and the dates
    are exact. `seed` is a number, or a generator to go on drawing from.
    """
    return draw_dates(rate, T, np.random.default_rng(seed))


@njit(cache=True)
def draw_dates(rate, T, rng):
    dates = []
    t = waiting_time(rate, rng)
    while t <= T:
        dates.append(t)
        t += waiting_time(rate, rng)
    return np.array(dates)
# <<< innovation_dates


# >>> innovation_counts
def innovation_counts(rate, T, paths=10_000, seed=1):
    """
    N_T, the number of innovations by date T, on each of `paths` independent
    histories. N_T is Poisson with mean rate * T.
    """
    return draw_counts(rate, T, paths, np.random.default_rng(seed))


@njit(cache=True)
def draw_counts(rate, T, paths, rng):
    N = np.zeros(paths, dtype=np.int64)
    for p in range(paths):
        N[p] = len(draw_dates(rate, T, rng))
    return N
# <<< innovation_counts


# >>> count_by
def count_by(dates, t):
    """
    N_t on one history: the number of innovation dates at or before t. The dates
    are in order, so this is the place of t among them. t can be an array.
    """
    return np.searchsorted(dates, t, side="right")
# <<< count_by


# >>> discounted_profits
def discounted_profits(pi, rho, hazard, draws=100_000, seed=1):
    """
    The lecture's value of an innovation, one history at a time. Draw the date T
    at which the incumbent is displaced, and discount the profits earned up to T:

        integral from 0 to T of e^(-rho s) pi ds = pi (1 - e^(-rho T)) / rho.

    Returns one number per draw. Their average estimates V = pi / (rho + hazard).
    """
    T = waiting_times(hazard, draws, np.random.default_rng(seed))
    return pi * (1 - np.exp(-rho * T)) / rho
# <<< discounted_profits


# >>> discounted_consumption
def discounted_consumption(m, z, A0=1.0, T=2_000.0, paths=20_000, seed=1):
    """
    Lifetime utility, the integral of e^(-rho t) C_t, on each of `paths` histories,
    with z researchers at every date. Consumption is A (L - z)^alpha and is constant
    between innovations, so the integral is a sum over the spells between them:

        Sum_k A0 gamma^k (L - z)^alpha (e^(-rho t_k) - e^(-rho t_{k+1})) / rho,

    with t_0 = 0 and the horizon cut at T. The average across histories estimates
    the planner's U(z).
    """
    return draw_consumption(m, z, A0, T, paths, np.random.default_rng(seed))


@njit(cache=True)
def draw_consumption(m, z, A0, T, paths, rng):
    c0 = A0 * (m.L - z) ** m.alpha
    U = np.zeros(paths)
    for p in range(paths):
        start, level = 0.0, c0
        for t in draw_dates(m.lam * z, T, rng):
            U[p] += level * (np.exp(-m.rho * start) - np.exp(-m.rho * t)) / m.rho
            start, level = t, level * m.gamma
        U[p] += level * (np.exp(-m.rho * start) - np.exp(-m.rho * T)) / m.rho
    return U
# <<< discounted_consumption
