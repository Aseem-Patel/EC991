from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from .aiyagari import SteadyState, egm_backward, income, prices
from .tools import gini, move_assets

# >>> backward_pass
Backward = namedtuple("Backward", "c apol R w")


def backward_pass(K, Z, tau, ss1):
    """
    Steps (ii) and (iii) of the algorithm (slides 56 and 57). Prices at every date
    from the guessed capital path, r_t + delta = alpha Z_t (K_t/N)^(alpha-1) and
    w_t = (1-alpha) Z_t (K_t/N)^alpha. Then the households, backwards: at T they follow the
    final steady state's policy, and for t = T-1, ..., 1 one EGM step gives the
    policy at t from the policy at t + 1, with today's prices and tomorrow's return.
    Returns the policies apol[:, :, t] and c[:, :, t], and the prices. Python counts
    from 0, so date t of the slides is index t - 1.
    """
    beta, gamma, alpha, delta = ss1.eco.beta, ss1.eco.gamma, ss1.eco.alpha, ss1.eco.delta
    y, P, N, a = ss1.s.y, ss1.s.P, ss1.s.N, ss1.s.a
    T = len(K)
    R, w = prices(Z, K, N, alpha, delta)
    c = np.zeros((len(a), len(y), T), order="F")
    apol = np.zeros_like(c)
    # date T: the final steady state
    c[:, :, -1] = ss1.c
    apol[:, :, -1] = ss1.apol
    # dates T-1, ..., 1: V_T -> V_{T-1} -> ... -> V_1, one EGM step at a time
    for t in reversed(range(T - 1)):
        egm_backward(c[:, :, t], apol[:, :, t], c[:, :, t + 1], R[t + 1], R[t], income(w[t], tau[t], y, N), a, P, beta, gamma)
    return Backward(c, apol, R, w)
# <<< backward_pass


# >>> forward_pass
def forward_pass(apol, ss0):
    """
    Steps (iv) and (v) (slides 58 and 59). Start from the initial steady state's
    distribution, lambda_1 = lambda^{initial ss}, and move it forward with each date's policy,
    lambda_{t+1} = Q_t' lambda_t. The capital households supply at each date is the mean of the
    distribution, K^s_t = Sum_j a_j lambda_{t,j}. Returns K^s and the distributions.
    """
    P, a = ss0.s.P, ss0.s.a
    T = apol.shape[2]
    lam = np.zeros_like(apol)
    lam[:, :, 0] = ss0.lam
    mu = np.empty_like(ss0.lam)
    for t in range(T - 1):
        # assets move by the lottery, then income by P
        move_assets(mu, lam[:, :, t], apol[:, :, t], a)
        lam[:, :, t + 1] = mu @ P
    Ks = np.array([np.sum(a[:, None] * lam[:, :, t]) for t in range(T)])
    return Ks, lam
# <<< forward_pass


# >>> Transition
@dataclass
class Transition:
    """
    A perfect-foresight transition from `ss0` to `ss1`: the paths of productivity Z,
    the tax tau, capital K (the guess that clears the market), the capital households
    supply Ks, the interest rate r, the wage w, output Y, consumption C, the Gini of
    wealth for everyone and within the lowest and highest endowments, the share of
    households at the borrowing constraint, the number of iterations and the
    distance at each one. `end_gap` = K^s_T - K_T is slide 60's check on the last
    transition: if T is long enough, the capital households supply at T is the
    final steady state's.
    """
    ss0: SteadyState
    ss1: SteadyState
    Z: np.ndarray
    tau: np.ndarray
    K: np.ndarray
    Ks: np.ndarray
    r: np.ndarray
    w: np.ndarray
    Y: np.ndarray
    C: np.ndarray
    gini: np.ndarray
    gini_low: np.ndarray
    gini_high: np.ndarray
    constrained: np.ndarray
    iterations: int
    history: np.ndarray
    end_gap: float
# <<< Transition


# >>> solve_transition
def solve_transition(ss0, ss1, Z, tau, omega=0.2, tol=1e-8, maxiter=2_000, K_start=None, callback=None):
    """
    The shooting algorithm of slides 56 to 59, for given paths of productivity Z_t
    and the tax tau_t, t = 1, ..., T. Households learn the paths at t = 1 (an MIT shock
    or an unexpected reform) and expect them for sure.

      (i)   the steady states ss0 and ss1 are given; T = len(Z)
      (ii)  guess {K_t}: K_1 is fixed by the initial distribution and K_T at the
            final steady state; the first guess is K_t = K_ss1 at every other date
      (iii) households backwards (`backward_pass`)
      (iv)  the distribution forwards, and (v) the capital it implies (`forward_pass`)
      (vi)  stop if max_{2 <= t <= T-1} |K^s_t - K^g_t| < tol; otherwise update with
            dampening, K^g <- omega K^s + (1 - omega) K^g, and go back to (ii)

    `callback(n, d)` is called after every iteration with the distance d.
    """
    T = len(Z)
    # (ii) the first guess; the two ends never change
    K = np.full(T, ss1.K) if K_start is None else K_start.copy()
    K[0], K[-1] = ss0.Ea, ss1.K
    history = []
    for n in range(1, maxiter + 1):
        # (iii) households backwards, (iv) and (v) the distribution forwards
        bw = backward_pass(K, Z, tau, ss1)
        Ks, lam = forward_pass(bw.apol, ss0)
        # (vi) compare implied with guessed capital
        d = np.max(np.abs(Ks[1:-1] - K[1:-1]))
        history.append(d)
        if callback is not None:
            callback(n, d)
        if d < tol:
            return transition_paths(ss0, ss1, Z, tau, K, Ks, bw, lam, n, np.array(history))
        K[1:-1] = omega * Ks[1:-1] + (1 - omega) * K[1:-1]
    raise RuntimeError(f"the transition did not converge in {maxiter} iterations")
# <<< solve_transition


# >>> transition_paths
def transition_paths(ss0, ss1, Z, tau, K, Ks, bw, lam, n, history):
    """
    Everything that is reported along a converged transition: output
    Y_t = Z_t K_t^alpha N^(1-alpha), consumption C_t = Sum c_t lambda_t, the Gini of wealth for
    everyone, for the lowest and for the highest endowment (lecture slide 53), and
    the share of households who choose a' = a_1, the borrowing limit.
    """
    alpha = ss1.eco.alpha
    N, a = ss1.s.N, ss1.s.a
    T = len(Z)
    Y = Z * K**alpha * N ** (1 - alpha)
    C = np.sum(bw.c * lam, axis=(0, 1))
    g_all = np.array([gini(a, np.sum(lam[:, :, t], axis=1)) for t in range(T)])
    g_low = np.array([gini(a, lam[:, 0, t]) for t in range(T)])
    g_high = np.array([gini(a, lam[:, -1, t]) for t in range(T)])
    constrained = np.sum(lam * (bw.apol <= a[0]), axis=(0, 1))
    return Transition(ss0, ss1, Z, tau, K, Ks, bw.R - 1, bw.w, Y, C,
                      g_all, g_low, g_high, constrained, n, history, Ks[-1] - K[-1])
# <<< transition_paths


# >>> mit_shock
def mit_shock(ss, eps=0.01, rho_Z=0.9, T=300, **kwargs):
    """
    The MIT shock of slide 49. The economy is in its steady state at t = 0; at
    t = 1 productivity jumps unexpectedly, log Z_1 = eps, and then returns,
    log Z_t = rho_Z log Z_{t-1}. Nobody expected the shock, and nobody expects
    another. The transition starts and ends in the same steady state. Any keywords
    are passed on to `solve_transition`.
    """
    Z = ss.eco.Z * np.exp(eps * rho_Z ** np.arange(T))
    tau = np.full(T, ss.eco.tau)
    return solve_transition(ss, ss, Z, tau, **kwargs)
# <<< mit_shock


# >>> tax_reform
def tax_reform(ss0, ss1, T=300, **kwargs):
    """
    The reform of slides 54 and 55: the economy is in the steady state ss0 (tau = 0)
    and at t = 1 the tax rises, unexpectedly and for ever, to ss1's (tau = 0.2). Any
    keywords are passed on to `solve_transition`.
    """
    Z = np.full(T, ss1.eco.Z)
    tau = np.full(T, ss1.eco.tau)
    return solve_transition(ss0, ss1, Z, tau, **kwargs)
# <<< tax_reform
