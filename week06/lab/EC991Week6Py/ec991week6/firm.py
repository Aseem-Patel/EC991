from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from numba import njit

InactionRegion = namedtuple("InactionRegion", "z nL nH")


# >>> choice_value
@njit(cache=True)
def choice_value(h, i, EV, p, s, eco):
    """
    The value of choosing employment n, for a firm with productivity z_i, before any
    firing tax (tutorial slides 19 and 20):

        h(z_i, n) = p z_i n^eta - n - p c_f + beta max{ -tau n,  Sum_j F_ij V(z_j, n) }.

    The max is the exit decision, taken after producing: exit fires all n workers
    and costs tau n next period; staying is worth the continuation value. h does not
    depend on inherited employment m, so it is computed once for each (z_i, n).
    h is filled in place, over the employment grid.
    """
    eta, beta, c_f, tau = eco.eta, eco.beta, eco.c_f, eco.tau
    # this firm's productivity, and the employment grid
    z, n = s.z[i], s.n
    for ell in range(len(n)):
        # profit with n = n[ell] workers, plus the better of exit (fire them all) and stay
        h[ell] = p * z * n[ell] ** eta - n[ell] - p * c_f + beta * max(-tau * n[ell], EV[i, ell])
# <<< choice_value


# >>> best_employment
@njit(cache=True)
def best_employment(Vrow, polrow, h, n, tau):
    """
    The best employment n for every inherited employment m on the grid, at one z
    (tutorial slides 19 and 20):

        V(z, m) = max_n { h(z, n) - tau max{0, m - n} }.

    Exhaustive search: for each inherited m = n[k], try every candidate n = n[ell] on
    the same grid and keep the best. That is n_n^2 evaluations at one z, so n_z n_n^2
    for one Bellman update. Choices stay on the grid: nothing is interpolated.
    Writes the value into Vrow and the index of the chosen n into polrow.
    """
    # every inherited employment m = n[k] on the grid
    for k in range(len(n)):
        best_value = -np.inf
        best_index = -1

        # try every candidate n = n[ell]: its value, net of the tax on the workers let go
        for ell in range(len(n)):
            value = h[ell] - tau * max(0.0, n[k] - n[ell])

            # on an exact tie, prefer the choice that fires nobody
            prefer_no_firing = value == best_value and ell >= k and best_index < k

            if value > best_value or prefer_no_firing:
                best_value = value
                best_index = ell

        # the value at (z, n[k]) and the index of the chosen n
        Vrow[k] = best_value
        polrow[k] = best_index
# <<< best_employment


# >>> best_employment_fast
@njit(cache=True)
def best_employment_fast(Vrow, polrow, h, n, tau):
    """
    The same answer as `best_employment`, in one pass over the grid instead of
    n_n passes. It is here for comparison only: the solver uses `best_employment`.

    The firing tax depends on inherited employment m = n_k only through whether the
    chosen n is below it. So split the candidates in two:

        fire nobody, n_ell >= n_k:  max_{ell >= k} h[ell]
        fire some, n_ell < n_k:     max_{ell < k} (h[ell] + tau n_ell) - tau n_k

    Neither inner max needs a fresh search at each k. The first is a running maximum
    from the top of the grid: the best over ell >= k is the better of h[k] and the
    best over ell >= k + 1. The second is a running maximum from the bottom. All n_n
    states at one z then cost about 2 n_n comparisons, not n_n^2. The split is exact
    and uses no property of h, such as concavity.
    """
    N = len(n)
    up, arg_up = np.empty_like(h), np.zeros(N, dtype=np.int64)
    # from the top: the best candidate at or above each k, and where it is
    up[-1], arg_up[-1] = h[-1], N - 1
    for k in range(N - 2, -1, -1):
        if h[k] >= up[k + 1]:
            up[k], arg_up[k] = h[k], k
        else:
            up[k], arg_up[k] = up[k + 1], arg_up[k + 1]
    # from the bottom: the best h[ell] + tau n[ell] strictly below each k, and where it is
    down, arg_down = -np.inf, -1
    for k in range(N):
        fire_some = down - tau * n[k]
        # on a tie, prefer the choice that fires nobody
        if up[k] >= fire_some:
            Vrow[k], polrow[k] = up[k], arg_up[k]
        else:
            Vrow[k], polrow[k] = fire_some, arg_down
        # now let n[k] join the candidates for every state above k
        if h[k] + tau * n[k] > down:
            down, arg_down = h[k] + tau * n[k], k
# <<< best_employment_fast


# >>> bellman_step
@njit(cache=True)
def bellman_step(V1, pol, EV, V0, p, s, eco, h):
    """
    One application of the incumbent's Bellman operator (tutorial slides 8 to 10, 19 and 20) at
    every (z_i, m = n_k) on the grid: the continuation values EV = F V0 (one matrix
    product), then, at each z_i, the value h of every candidate n and the best n for
    every inherited m. V1, pol, EV and h are filled in place.
    """
    # the continuation value of every (z_i, n), before next period's z is known
    np.dot(s.F, V0, EV)
    for i in range(len(s.z)):
        # h at every candidate n, then the best n for every inherited m, at z_i
        choice_value(h, i, EV, p, s, eco)
        best_employment(V1[i], pol[i], h, s.n, eco.tau)
# <<< bellman_step


# >>> FirmSolution
@dataclass
class FirmSolution:
    """
    The incumbent's solution at one price: the value `V[i, k]` = V(z_i, m = n_k), the
    continuation value `EV` = F V, the employment policy `pol[i, k]` (the index of the
    chosen n on the grid), the exit rule `chi[i, k]` (True: produce with n, then exit),
    the number of iterations and the distance at each.
    """
    V: np.ndarray
    EV: np.ndarray
    pol: np.ndarray
    chi: np.ndarray
    iterations: int
    distances: np.ndarray
# <<< FirmSolution


# >>> solve_firm
def solve_firm(p, eco, s, V_start=None, tol=1e-9, maxiter=5000):
    """
    The incumbent's value function, employment policy and exit rule at price p, by
    value function iteration until max |V^(r+1) - V^(r)| < tol max |V^(r+1)|, with r
    the iteration number. `V_start` warm-starts the iteration (the bisection on p
    passes the last V).
    """
    n_z, n_n = len(s.z), len(s.n)
    # initial guess: zero, or the value function passed in
    V0 = np.zeros((n_z, n_n)) if V_start is None else V_start.copy()
    V1, EV = np.empty_like(V0), np.empty_like(V0)
    pol = np.zeros((n_z, n_n), dtype=np.int64)
    h = np.zeros(n_n)                                 # h over the n grid, reused at every z_i
    distances = []
    for it in range(1, maxiter + 1):
        # one Bellman step: V1 = T V0, and the chosen n at every state
        bellman_step(V1, pol, EV, V0, p, s, eco, h)
        # how far the value moved, at the state where it moved most
        d = np.max(np.abs(V1 - V0))
        distances.append(d)
        if d < tol * np.max(np.abs(V1)):
            # converged: the continuation values at V, and the exit rule at the chosen n
            EV = s.F @ V1
            chi = np.take_along_axis(EV, pol, axis=1) < -eco.tau * s.n[pol]
            return FirmSolution(V1, EV, pol, chi, it, np.array(distances))
        V0, V1 = V1, V0                               # the update becomes the guess
    raise RuntimeError(f"value function iteration did not converge in {maxiter} iterations")
# <<< solve_firm


# >>> inaction_region
def inaction_region(sol, s):
    """
    The bounds of the inaction region at every z_i (tutorial slides 24 to 26 and 31 to 33),
    read off the employment policy n^d(z, m):

        n_L(z) = n^d(z, 0)       the hiring target: a firm that inherits fewer workers hires up to it
        n_H(z) = n^d(z, n_max)   the firing target: a firm that inherits more workers fires down to it

    A firm that inherits n_L(z) <= m <= n_H(z) keeps its m workers. With tau = 0 the two
    bounds coincide: chosen employment no longer depends on inherited employment.
    """
    nL = s.n[sol.pol[:, 0]]          # n^d(z, 0): a firm that inherits no workers hires up to n_L(z)
    nH = s.n[sol.pol[:, -1]]         # n^d(z, n_max): a firm that inherits n_max fires down to n_H(z)
    return InactionRegion(s.z, nL, nH)
# <<< inaction_region
