import numpy as np
from numba import njit

from .household import utility


# >>> bellman_step
@njit(cache=True)
def bellman_step(V1, pol, V0, hh, a, y):
    """
    One application of the Bellman operator T on the grid `a`:

        V1[i] = max_k  u(y + R a[i] - a[k]) + beta V0[k]        (slide 14)

    For every state a[i], try every candidate a[k], skip the ones that leave
    no consumption, and keep the best. `pol[i]` records the index k of the
    chosen a', so the policy function is `a[pol]`. V1 and pol are filled in place.

    Income `y` is an argument so the same function serves the finite-horizon
    problem, where income varies with the date. Nothing else changes.

    A state with no feasible choice at all (zero income and zero assets in the
    cake-eating problem) gets value -inf, so no earlier state ever chooses it.
    """
    beta, R, gamma = hh.beta, hh.R, hh.gamma
    na = len(a)
    for i in range(na):                      # state a_i
        best, kbest = -np.inf, -1
        for k in range(na):                  # candidate a'_k
            c = R * a[i] + y - a[k]
            if c <= 0:
                continue                     # infeasible: value -inf, never chosen
            v = utility(c, gamma) + beta * V0[k]   # the Bellman right-hand side
            if v > best:
                best, kbest = v, k
        if kbest == -1:                      # nothing feasible (e.g. a = 0 with no income)
            best, kbest = -np.inf, 0         # value -inf; the index is a placeholder
        V1[i], pol[i] = best, kbest
# <<< bellman_step
