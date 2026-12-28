from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import lu_factor, lu_solve

from .aiyagari import egm_backward, income
from .tools import move_assets, young_weights
from .transition import Transition, household_backward, household_block, market_clearing


# >>> jacobian_direct
def jacobian_direct(ss, T, input="r", h=1e-4):
    """
    The household Jacobian J^{A,r} (or J^{A,w} with `input = "w"`) the slow way:
    raise the input at one date s by h, run the household block (households
    backwards, the distribution forwards), and read off column s,
    J[t, s] = (A_t(shocked) - A_t) / h. That is T runs of the household block.
    """
    R_bar, w_bar = np.full(T, 1 + ss.r), np.full(T, ss.w)
    A0 = household_block(R_bar, w_bar, ss)
    J = np.zeros((T, T), order="F")
    for s in range(T):
        R, w = R_bar.copy(), w_bar.copy()
        if input == "r":
            R[s] += h
        else:
            w[s] += h
        J[:, s] = (household_block(R, w, ss) - A0) / h
    return J
# <<< jacobian_direct


# >>> expectation_step
@njit(cache=True)
def expectation_step(E, apol, a, P):
    """
    One step of the expectation vectors: if E[i, j] is what a household at (a_i, y_j)
    will hold k periods from now, the result is what it will hold k + 1 periods from
    now. It chooses apol[i, j], moves by Young's lottery to a_k or a_{k+1}, and draws
    y' from P[j, :]:

        E_next[i, j] = Sum_m P[j, m] (p E[k, m] + (1 - p) E[k+1, m]).
    """
    PE = E @ P.T                             # PE[i', j] = Sum_m P[j, m] E[i', m]
    out = np.empty_like(E)
    n_a, n_y = E.shape
    for j in range(n_y):
        for i in range(n_a):
            k, p = young_weights(apol[i, j], a)
            out[i, j] = p * PE[k, j] + (1 - p) * PE[k + 1, j]
    return out
# <<< expectation_step


# >>> jacobian_fake_news
def jacobian_fake_news(ss, T, input="r", h=1e-4):
    """
    The same Jacobian with the fake news algorithm, in four steps:

      1. one backward pass with the input raised by h at the last date T: the policy
         at date T - u is the response to news u periods ahead. From it, the effect
         of that news on today's assets, y_u, and on tomorrow's distribution, D_u
      2. expectation vectors from the steady state alone: E_k, what a household
         will hold k periods from now
      3. the fake news matrix: F[1, s] = y_{s-1}, F[t, s] = E_{t-2} . D_{s-1}
      4. J[t, s] = F[t, s] + J[t-1, s-1]

    Steps 1 to 4 give the response of end-of-period assets; the capital households
    bring into t + 1 is end-of-period assets at t, so the result is shifted down one
    row, with A_1 fixed. One backward pass instead of T. The dates t and s above count
    from 1, as on the slides; the arrays in the code count from 0.
    """
    beta, gamma, tau = ss.eco.beta, ss.eco.gamma, ss.eco.tau
    y, P, N, a = ss.s.y, ss.s.P, ss.s.N, ss.s.a
    R_bar, w_bar = 1 + ss.r, ss.w
    n = ss.lam.size
    # the steady-state policy, from the EGM step the shocked pass uses
    c0, apol0 = np.empty_like(ss.c), np.empty_like(ss.c)
    egm_backward(c0, apol0, ss.c, R_bar, R_bar, income(w_bar, tau, y, N), a, P, beta, gamma)
    mu0 = np.empty_like(ss.lam)
    move_assets(mu0, ss.lam, apol0, a)

    # step 1: one backward pass, news at the last date
    R, w = np.full(T, R_bar), np.full(T, w_bar)
    if input == "r":
        R[-1] += h
    else:
        w[-1] += h
    apol = household_backward(R, w, ss).apol
    yu = np.zeros(T)
    D = np.zeros((n, T), order="F")
    mu = np.empty_like(ss.lam)
    for u in range(T):
        g = apol[:, :, T - 1 - u]
        yu[u] = np.sum((g - apol0) * ss.lam) / h
        move_assets(mu, ss.lam, g, a)
        D[:, u] = (((mu - mu0) @ P) / h).ravel(order="F")

    # step 2: expectation vectors
    E = np.zeros((n, T - 1), order="F")
    Ek = apol0.copy(order="F")
    E[:, 0] = Ek.ravel(order="F")
    for k in range(1, T - 1):
        Ek = expectation_step(Ek, apol0, a, P)
        E[:, k] = Ek.ravel(order="F")

    # step 3: the fake news matrix
    F = np.zeros((T, T))
    F[0, :] = yu
    F[1:, :] = E.T @ D

    # step 4: add up along the diagonals
    JY = F.copy()
    for t in range(1, T):
        JY[t, 1:] += JY[t - 1, :-1]

    # assets brought into t + 1 are end-of-period assets at t
    J = np.zeros((T, T), order="F")
    J[1:, :] = JY[:-1, :]
    return J
# <<< jacobian_fake_news


# >>> SSJ
@dataclass
class SSJ:
    """
    The sequence-space Jacobians of the economy around its steady state: the two
    household Jacobians J^{A,r} and J^{A,w}, and the two Jacobians of H(Z, K) = A - K,
    H_K and H_Z (all T x T).
    """
    JAr: np.ndarray
    JAw: np.ndarray
    HK: np.ndarray
    HZ: np.ndarray
# <<< SSJ


# >>> ssj_jacobians
def ssj_jacobians(ss, T, method="fake_news"):
    """
    The chain rule through the directed acyclic graph. The firm block is static, so
    its Jacobians are diagonal: with k = K/N,

        dr_t/dK_t = alpha (alpha-1) Z k^(alpha-2) / N,    dw_t/dK_t = (1-alpha) alpha Z k^(alpha-1) / N,
        dr_t/dZ_t = alpha k^(alpha-1),                    dw_t/dZ_t = (1-alpha) k^alpha.

    Then H_K = J^{A,r} J^{r,K} + J^{A,w} J^{w,K} - I and
    H_Z = J^{A,r} J^{r,Z} + J^{A,w} J^{w,Z}. `method = "direct"` builds the
    household Jacobians the slow way.
    """
    alpha, N = ss.eco.alpha, ss.s.N
    k = ss.K / N
    jac = jacobian_direct if method == "direct" else jacobian_fake_news
    JAr = jac(ss, T, input="r")
    JAw = jac(ss, T, input="w")
    drdK, dwdK = alpha * (alpha - 1) * k ** (alpha - 2) / N, (1 - alpha) * alpha * k ** (alpha - 1) / N
    drdZ, dwdZ = alpha * k ** (alpha - 1), (1 - alpha) * k**alpha
    HK = drdK * JAr + dwdK * JAw - np.eye(T)
    HZ = drdZ * JAr + dwdZ * JAw
    return SSJ(JAr, JAw, HK, HZ)
# <<< ssj_jacobians


# >>> linear_irf
def linear_irf(J, dZ):
    """
    The first-order response of capital to a path of productivity dZ, from the
    implicit function theorem: H_Z dZ + H_K dK = 0, so dK = -H_K^{-1} H_Z dZ.
    """
    return -np.linalg.solve(J.HK, J.HZ @ dZ)
# <<< linear_irf


# >>> solve_newton
def solve_newton(ss, Z, J, tol=1e-8, maxiter=50):
    """
    The non-linear transition by a quasi-Newton method: the Jacobian is the
    steady state's, computed once, and every iteration uses it,
    K^{j+1} = K^j - H_K(ss)^{-1} H(Z, K^j), until max_t |H_t| < tol. Each iteration
    is one run of the household block, as in shooting; there are far fewer of them.
    """
    K = np.full(len(Z), ss.Ea)
    HKf = lu_factor(J.HK)
    history = []
    for n in range(1, maxiter + 1):
        H = market_clearing(K, Z, ss)
        history.append(np.max(np.abs(H)))
        if history[-1] < tol:
            return Transition(K, n, np.array(history))
        K -= lu_solve(HKf, H)
    raise RuntimeError(f"the quasi-Newton method did not converge in {maxiter} iterations")
# <<< solve_newton
