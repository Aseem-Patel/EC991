import numpy as np
from numba import njit


# >>> law_of_motion
def law_of_motion(mu1, mu0, sol, s, M, tmp):
    """
    One period of the law of motion for the measure of firms over (z, m) (tutorial
    slides 11 to 13, 21 and 22), with m the employment a firm inherits:

        mu_{t+1}(z_j, m) = Sum_i Sum_k mu_t(z_i, n_k) (1 - chi(z_i, n_k)) F_ij 1[m = n^d(z_i, n_k)]  +  M g_j 1[m = 0].

    Two moves. First, every surviving firm carries its mass to the column of the n
    it chose. Employment choices lie on the grid, so firm mass is assigned directly
    to the chosen employment point. Then productivity moves with the transpose of F,
    as in week 5. Entrants arrive at m = 0. mu1 and tmp are filled in place.
    """
    # 1. survivors keep their z_i for now and move to the column of the n they chose
    move_survivors(tmp, mu0, sol.pol, sol.chi)
    # 2. productivity moves: mass at z_i spreads over z_j with F_ij
    np.matmul(s.F.T, tmp, out=mu1)
    # 3. entrants draw z from g and start with no workers
    mu1[:, 0] += M * s.g


@njit(cache=True)
def move_survivors(tmp, mu0, pol, chi):
    """The first move: the mass at (z_i, n_k) goes to column pol[i, k], unless the firm exits."""
    tmp[:] = 0.0
    n_z, n_n = mu0.shape
    for i in range(n_z):
        for k in range(n_n):
            if not chi[i, k]:
                tmp[i, pol[i, k]] += mu0[i, k]
# <<< law_of_motion


# >>> stationary_distribution
def stationary_distribution(sol, s, M=1.0, tol=1e-12, maxiter=100_000):
    """
    The stationary measure mu(z, m) for a mass M of entrants, by iterating the law of
    motion from mu = 0 until it stops changing (non-stochastic simulation,
    tutorial slides 21 and 22). With inherited employment a state, the matrix of the law of motion has
    (n_z n_n)^2 entries, so we do not invert it as in week 5. mu is proportional to M.
    """
    # start from no firms at all
    mu0 = np.zeros((len(s.z), len(s.n)))
    mu1, tmp = np.empty_like(mu0), np.empty_like(mu0)
    for _ in range(maxiter):
        # one period: survivors move, productivity moves, entrants arrive
        law_of_motion(mu1, mu0, sol, s, M, tmp)
        # stop when no state's mass changes, relative to the largest
        if np.max(np.abs(mu1 - mu0)) < tol * np.max(mu1):
            return mu1
        mu0, mu1 = mu1, mu0                           # the update becomes the guess
    raise RuntimeError(f"the distribution did not converge in {maxiter} iterations")
# <<< stationary_distribution
