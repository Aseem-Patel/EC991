import numpy as np
from numba import njit

from .household import utility


# >>> bellman_step
@njit(cache=True)
def bellman_step(V1, pol, V0, hh, a, y, P):
    """
    One application of the Bellman operator by brute-force grid search, on the
    asset grid `a` (n_a points) and the income grid `y` (n_y levels, not logs)
    with transition matrix P:

        V1[i, j] = max_k  u(R a_i + w y_j - a_k) + beta E[V0(a_k, y') | y_j]

    The continuation values for every choice k and every income today j come
    from one matrix product (week 3 slides 38 and 39): EV = V0 P', so EV[k, j] = Sum_m V0[k, m] P[j, m].
    Then for every state (a_i, y_j) try every a_k, skip the ones that leave no
    consumption (value -inf), and keep the best. `pol[i, j]` records the index k,
    so the policy function is `a[pol]`. Same loop as week 2, one more state.
    V1 and pol are filled in place.
    """
    beta, gamma, R, w = hh.beta, hh.gamma, hh.R, hh.w
    EV = V0 @ P.T                            # EV[k, j] = E[V0(a_k, y') | y_j]
    n_a, n_y = len(a), len(y)
    for j in range(n_y):
        for i in range(n_a):                 # state (a_i, y_j)
            best, kbest = -np.inf, 0
            for k in range(n_a):             # candidate a'_k
                c = R * a[i] + w * y[j] - a[k]
                if c <= 0:
                    continue                 # infeasible: value -inf, never chosen
                v = utility(c, gamma) + beta * EV[k, j]
                if v > best:
                    best, kbest = v, k
            V1[i, j], pol[i, j] = best, kbest
# <<< bellman_step
