from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .innovations import waiting_time
from .klette_kortum import incumbent_intensity, profit_share


# >>> size_generator
def size_generator(z, x):
    """
    The N x N matrix A of a firm's moves between sizes n = 1, ..., N, where z is
    the vector of its innovation rates per line at each size and x the rate at
    which each of its lines is lost. The row of size n holds the rates of leaving it:

        to n + 1        n z_n    it innovates and gains a line
        to n - 1        n x      a rival innovates on one of its lines
        the diagonal    -n (z_n + x).

    Two rows are special. A firm with one line that loses it exits, so the first row
    sums to -x instead of zero. The grid ends at N, where the firm cannot gain a line.
    Python counts from 0: size n is row n - 1. The matrix is sparse.
    """
    N = len(z)
    A = sparse.lil_array((N, N))
    for n in range(1, N + 1):
        i = n - 1                              # the row of size n
        gain = n * z[i] if n < N else 0.0
        if n < N:
            A[i, i + 1] = gain
        if n > 1:
            A[i, i - 1] = n * x
        A[i, i] = -(gain + n * x)
    return A.tocsc()
# <<< size_generator


# >>> solve_firm_value
@dataclass
class FirmValue:
    """
    The values V, the policy z, the matrix A, the number of iterations and the
    largest residual of the Bellman equation. V[0] and z[0] are size n = 1.
    """
    V: np.ndarray
    z: np.ndarray
    A: sparse.csc_array
    iterations: int
    residual: float


def solve_firm_value(m, omega, x, N=200, h=1000.0, tol=1e-10, maxiter=100):
    """
    The firm's Bellman equation on the grid of sizes n = 1, ..., N, without
    assuming that the value is linear in n. With V_n the value of a firm with n
    lines relative to output, and V_0 = 0,

        rho V_n = max_z { n pi - zeta omega n z^eta + n z (V_{n+1} - V_n) } + n x (V_{n-1} - V_n).

    The first-order condition gives the policy z_n from V_{n+1} - V_n. Given the
    policy this is the linear system rho V = u + A V of week 9, with u_n the profit
    less the research cost and A the matrix of `size_generator`. The implicit
    method iterates on

        ((rho + 1/h) I - A) V_new = u + V / h.

    Returns a `FirmValue`.
    """
    pi = profit_share(m)
    n = np.arange(1, N + 1)
    V = n * pi / (m.rho + x)                         # start: lines that are never added to
    I = sparse.eye_array(N, format="csc")
    for it in range(1, maxiter + 1):
        z = np.array([incumbent_intensity(m, V[i + 1] - V[i], omega) if i < N - 1 else 0.0 for i in range(N)])
        A = size_generator(z, x)
        u = n * (pi - m.zeta * omega * z**m.eta)
        residual = np.max(np.abs(u + A @ V - m.rho * V))
        if residual < tol:
            break
        V = spsolve((m.rho + 1 / h) * I - A, u + V / h)
    return FirmValue(V, z, A, it, residual)
# <<< solve_firm_value


# >>> stationary_sizes
def stationary_sizes(z, z_e, x, N=200):
    """
    The stationary masses mu_1, ..., mu_N from the flows between sizes. Firms leave
    and arrive at each size at the rates in A, and entrants arrive at size 1 at
    rate z_e, so the masses stop moving when

        0 = A' mu + z_e e_1,

    with e_1 = (1, 0, ..., 0). This is week 9's A' g = 0 with an entry term, and
    one linear solve.
    """
    A = size_generator(np.full(N, z), x)
    e1 = np.zeros(N)
    e1[0] = 1
    return -np.linalg.solve(A.T.toarray(), z_e * e1)
# <<< stationary_sizes


# >>> simulate_firms
def simulate_firms(z, x, n0=1, T=50, firms=10_000, seed=1):
    """
    Follow `firms` independent firms that each start with n0 lines, for T years.
    A firm with n lines gains one at rate n z and loses one at rate n x, so its
    next event arrives at rate n (z + x) and is a gain with probability
    z / (z + x). A firm that loses its last line has exited and stays at 0.

    Returns a (T + 1) x firms matrix: row t holds the sizes at year t.
    """
    return draw_firms(z, x, n0, T, firms, np.random.default_rng(seed))


@njit(cache=True)
def draw_firms(z, x, n0, T, firms, rng):
    sizes = np.zeros((T + 1, firms), dtype=np.int64)
    for f in range(firms):
        n, year = n0, 0
        t = waiting_time(n * (z + x), rng)
        while year <= T:
            if t > year or n == 0:             # year passes before the next event: record
                sizes[year, f] = n
                year += 1
                continue
            n += 1 if rng.random() < z / (z + x) else -1
            if n > 0:
                t += waiting_time(n * (z + x), rng)
    return sizes
# <<< simulate_firms


# >>> size_moments
def expected_size(n0, t, *, z, x):
    """
    A firm that starts with n0 lines, t years later. Each line is replaced by one
    more at rate z and lost at rate x, independently of the others, so the n0
    lines are n0 independent copies of a one-line firm:

        E[n_t] = n0 e^((z-x) t).

    For a short horizon, to first order, growth n_t/n0 - 1 has mean (z - x) t.
    """
    return n0 * np.exp((z - x) * t)


def size_variance(n0, t, *, z, x):
    """
    The variance of the size of the same firm,

        Var[n_t] = n0 (z+x)/(x-z) e^(-(x-z) t) (1 - e^(-(x-z) t)).

    To first order growth has variance (z + x) t / n0. Needs x > z, which holds
    whenever there is entry.
    """
    return n0 * (z + x) / (x - z) * np.exp(-(x - z) * t) * (1 - np.exp(-(x - z) * t))


def exit_probability(n0, t, *, z, x):
    """
    The probability that the same firm has exited by year t,

        Pr(n_t = 0) = ( x (1 - e^(-(x-z) t)) / (x - z e^(-(x-z) t)) )^n0.

    To first order a one-line firm exits with probability x t. Needs x > z.
    """
    return (x * (1 - np.exp(-(x - z) * t)) / (x - z * np.exp(-(x - z) * t))) ** n0
# <<< size_moments
