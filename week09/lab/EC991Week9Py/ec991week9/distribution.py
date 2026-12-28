import numpy as np
from numba import njit
from scipy.sparse import eye_array, vstack
from scipy.sparse.linalg import spsolve


# >>> stationary_density
def stationary_density(sol):
    """
    The stationary distribution from the Kolmogorov forward equation on the grid,
    A' g = 0 (lecture, Part 5). A' g = 0 has a one-dimensional set of solutions,
    since every row of A sums to zero; one equation is replaced by the condition
    that the density integrates to one, da Sum_i Sum_j g_j(a_i) = 1. Returns g, I x 2
    (I x J with J income points), column j the density of wealth among households
    with income y_j.
    """
    n = sol.A.shape[0]
    # A' with the normalisation in place of its first row
    M = vstack([np.full((1, n), sol.da), sol.A.T.tocsr()[1:]], format="csc")
    b = np.zeros(n)
    b[0] = 1.0
    # the full first row would fill in during elimination; this ordering of the unknowns puts it off
    g = spsolve(M, b, permc_spec="MMD_AT_PLUS_A")
    return g.reshape((len(sol.a), -1), order="F")
# <<< stationary_density


# >>> kf_step
def kf_step(g, A, dt):
    """
    One step of the time-dependent forward equation, dg/dt = A' g, by the implicit
    method: (I - dt A') g^{n+1} = g^n. Mass is kept, since A' sums to zero down
    each column, and the density stays non-negative for any dt.
    """
    M = eye_array(g.size, format="csc") - dt * A.T.tocsc()
    return spsolve(M, g.ravel(order="F")).reshape(g.shape, order="F")
# <<< kf_step


# >>> kf_path
def kf_path(sol, g0, dt=1.0, steps=100):
    """
    The density moved forward from g0 for `steps` steps of length dt with the
    saving policy and the income switches of sol held fixed. Returns the list of
    densities, g0 first.
    """
    path = [g0.copy()]
    for _ in range(steps):
        path.append(kf_step(path[-1], sol.A, dt))
    return path
# <<< kf_path


# >>> simulate_households
@njit(cache=True)
def upwind_saving(x, j, a_grid, da, s):
    """Saving at wealth x in income state j, read off the grid the upwind way."""
    k = min(max(int(np.floor((x - a_grid[0]) / da)), 0), len(a_grid) - 2)
    down, up = s[k + 1, j], s[k, j]
    return down if down < 0 else (up if up > 0 else 0.0)


@njit(cache=True)
def households_loop(a, j, steps, dt, a_grid, da, s, lam, rng):
    for _ in range(steps):
        for n in range(len(a)):
            a[n] = min(max(a[n] + upwind_saving(a[n], j[n], a_grid, da, s) * dt, a_grid[0]), a_grid[-1])
            if rng.random() < lam[j[n]] * dt:
                j[n] = 1 - j[n]


def simulate_households(sol, m, N=10_000, T=200.0, dt=0.05, seed=1):
    """
    The same economy by simulation: N households, each starting at a = 0 in a random
    income state, follow the saving policy and switch income at Poisson rates,

        a(t + dt) = a(t) + s_j(a(t)) dt,   income leaves y_j with probability lam_j dt,

    with a kept in [-phi, amax]. Between grid points a_k and a_{k+1}, saving is read
    the upwind way, as in the matrix A: a household moving down uses s_j(a_{k+1}),
    one moving up uses s_j(a_k). So a household near the borrowing limit reaches it,
    and stays there while its income is low, since s_1(-phi) = 0.
    Returns wealth and income state at date T, one entry per household; the state is
    0 for y_1 and 1 for y_2.
    """
    rng = np.random.default_rng(seed)
    a = np.zeros(N)
    j = rng.integers(0, 2, N)
    households_loop(a, j, round(T / dt), dt, sol.a, sol.da, sol.s, m.lam, rng)
    return a, j
# <<< simulate_households
