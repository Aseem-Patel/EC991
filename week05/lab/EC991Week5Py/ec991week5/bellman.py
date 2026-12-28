from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from numba import njit

ExitThreshold = namedtuple("ExitThreshold", "z_tilde k")


# >>> bellman_step
@njit(cache=True)
def bellman_step(V1, V0, pi, F, beta):
    """
    One application of the incumbent's Bellman operator (lecture slides 58 and 59), at
    every grid point at once:

        V1(z_i) = pi(z_i) + beta max{ Sum_j F_ij V0(z_j), 0 }.

    The sum is the continuation value: what staying is worth, before z' is known.
    Exit is worth zero. V1 is filled in place.
    """
    # the continuation value at every z_i: one matrix product, written into V1
    np.dot(F, V0, V1)
    # stay if the continuation value is positive, exit (value 0) if not
    V1[:] = pi + beta * np.maximum(V1, 0.0)
# <<< bellman_step


# >>> FirmSolution
@dataclass
class FirmSolution:
    """
    The incumbent's solution at one price: the value function `V`, the continuation
    value `EV` (EV_i = Sum_j F_ij V_j), the exit rule `chi` (True means exit, chi_i = EV_i < 0),
    the number of iterations and the distance at every iteration.
    """
    V: np.ndarray
    EV: np.ndarray
    chi: np.ndarray
    iterations: int
    distances: np.ndarray
# <<< FirmSolution


# >>> evaluate_policy
def evaluate_policy(chi, pi, F, beta):
    """
    The value of following a fixed exit rule chi forever: V = pi + beta (1 - chi) * (F V),
    a linear system, solved exactly:

        V = (I - beta diag(1 - chi) F)^(-1) pi.

    This is Howard's evaluation step (week 4) carried to the limit n_H -> inf. It is
    cheap here because there is no continuous choice to hold fixed: the only
    decision is a 0 or 1 at each z.
    """
    # I - beta diag(1 - chi) F: row i of F is scaled by 1 - chi_i, so exiters lose their future
    A = np.eye(len(pi)) - beta * (1 - chi)[:, None] * F
    # solve the linear system A V = pi in one step
    return np.linalg.solve(A, pi)
# <<< evaluate_policy


# >>> solve_firm
def solve_firm(pi, F, beta, method="vfi", n_H=20, V_start=None, tol=1e-9, maxiter=5000):
    """
    The incumbent's value function and exit rule at one price (lecture slides 57 to 59;
    Howard and policy iteration, tutorial slides 12 to 14).

      "vfi"               iterate the Bellman operator until max |V^{n+1} - V^n| < tol max |V^{n+1}|
      "howard"            the same, with n_H evaluations of the current exit rule between steps
      "policy_iteration"  improve the exit rule, evaluate it exactly, repeat until it stops changing

    The tolerance is relative, because V is in units of
    output and its size moves with the price. `V_start` warm-starts VFI and Howard.
    """
    if method == "policy_iteration":
        return solve_policy_iteration(pi, F, beta, maxiter)
    if method not in ("vfi", "howard"):
        raise ValueError(f"unknown method {method}")
    V0 = pi.copy() if V_start is None else V_start.copy()  # initial guess: today's profit
    V, distances = iterate_value(V0, pi, F, beta, n_H if method == "howard" else 0, tol, maxiter)
    # record the continuation values and the exit rule
    EV = F @ V
    return FirmSolution(V, EV, EV < 0, len(distances), distances)


@njit(cache=True)
def iterate_value(V0, pi, F, beta, n_H, tol, maxiter):
    """The loop of `solve_firm`, compiled: VFI if n_H = 0, Howard if n_H > 0. Overwrites V0."""
    V1 = np.empty_like(V0)
    EV = np.empty_like(V0)
    distances = np.zeros(maxiter)
    for n in range(maxiter):
        # one Bellman step: V1 = T V0
        bellman_step(V1, V0, pi, F, beta)
        # how far the value moved, at the grid point where it moved most
        distances[n] = np.max(np.abs(V1 - V0))
        # converged: stop
        if distances[n] < tol * np.max(np.abs(V1)):
            return V1, distances[:n + 1]
        if n_H > 0:
            # read the exit rule off the current value: stay where EV >= 0
            np.dot(F, V1, EV)
            stay = EV >= 0
            # hold that rule fixed and update the value n_H times, with no max
            for _ in range(n_H):
                np.dot(F, V1, EV)
                # stayers: profit + discounted continuation value; exiters: profit only
                V1[:] = pi + beta * stay * EV
        V0, V1 = V1, V0                                    # the update becomes the guess
    raise RuntimeError("value function iteration did not converge")
# <<< solve_firm


# >>> solve_policy_iteration
def solve_policy_iteration(pi, F, beta, maxiter=100):
    """
    Policy iteration on the exit rule. Start from "never exit", evaluate it exactly
    with `evaluate_policy`, then improve it: exit wherever the continuation value is
    negative. Stop when the rule no longer changes; the value is then the fixed point
    of the Bellman operator, to machine precision. `distances` records how many grid
    points changed their decision at each round.
    """
    chi = np.zeros(len(pi), dtype=bool)                    # start: no one exits
    distances = []
    for n in range(1, maxiter + 1):
        # evaluate: the exact value of following chi forever
        V = evaluate_policy(chi, pi, F, beta)
        # the continuation value at every grid point under that value
        EV = F @ V
        # improve: exit wherever the continuation value is negative
        chi_new = EV < 0
        distances.append(np.sum(chi_new != chi))
        # stop when the improved rule is the rule just evaluated
        if np.array_equal(chi_new, chi):
            return FirmSolution(V, EV, chi, n, np.array(distances))
        chi = chi_new
    raise RuntimeError(f"policy iteration did not converge in {maxiter} rounds")
# <<< solve_policy_iteration


# >>> exit_threshold
def exit_threshold(sol, z):
    """
    The productivity z_tilde at which the continuation value is zero (slide 48). On the
    grid the exit rule switches between two neighbouring points; between them we
    interpolate EV linearly in log z, the same idea as reading a policy between grid
    points in week 4. Returns z_tilde, and the index k (counted from 0) of the first grid
    point where firms stay. z_tilde is NaN if nobody exits.
    """
    # the first grid point that stays; the one before it is the last that exits
    k = int(np.argmax(~sol.chi)) if not np.all(sol.chi) else None
    if k is None or k == 0:
        return ExitThreshold(z_tilde=np.nan, k=k)
    # log z and the continuation value at those two neighbours
    lo, hi = np.log(z[k - 1]), np.log(z[k])
    EVlo, EVhi = sol.EV[k - 1], sol.EV[k]
    # the straight line between them crosses zero at log z_tilde
    return ExitThreshold(z_tilde=np.exp(lo + (hi - lo) * (0 - EVlo) / (EVhi - EVlo)), k=k)
# <<< exit_threshold


# >>> exit_lottery
def exit_lottery(sol, z):
    """
    The exit rule as a share of each grid cell that exits, rather than a 0 or 1.
    Grid point i stands for the cell of log z within half a step of log z_i (the
    Tauchen bins). Every cell wholly below the threshold exits, every cell wholly
    above stays, and the one cell that straddles log z_tilde exits in proportion to the
    part of it below log z_tilde. This is week 4's lottery between grid points, applied
    to a discrete choice: statistics now move smoothly when z_tilde moves inside a cell,
    instead of jumping when z_tilde crosses a grid point (tutorial slides 23 to 28).
    """
    # start from the grid rule: 1 = exit, 0 = stay
    chi = sol.chi.astype(float)
    # the interpolated threshold z_tilde, and k, the first grid point that stays
    z_tilde, k = exit_threshold(sol, z)
    if np.isnan(z_tilde):
        return chi
    # the grid step d in log z, and the threshold t in log z
    logz = np.log(z)
    d = logz[1] - logz[0]
    t = np.log(z_tilde)
    # the cell that contains t: point k-1's cell if t is below their midpoint, else point k's
    i = k - 1 if t < logz[k - 1] + d / 2 else k
    # that cell exits in proportion to the part of it below t
    chi[i] = np.clip((t - (logz[i] - d / 2)) / d, 0.0, 1.0)
    return chi
# <<< exit_lottery
