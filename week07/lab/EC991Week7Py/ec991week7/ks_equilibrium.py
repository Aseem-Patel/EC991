from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from numba import njit

from .ks_economy import KSEconomy, KSSetup, ks_setup
from .ks_household import KSSolution, forecast_K, solve_ks_household
from .ks_simulate import initial_distribution, simulate_capital, simulate_Z


# >>> regress_law_of_motion
def regress_law_of_motion(K, zpath, T_burn):
    """
    The regression of slides 23 to 25, run separately for each aggregate state:

        log K_{t+1} = theta_{0Z} + theta_{1Z} log K_t + eps_{t+1},   over the dates t with Z_t = Z,

    on the simulated path after the first T_burn quarters. Ordinary least squares
    with one regressor: the slope is cov(x, y) / var(x). Returns the coefficients theta
    (2 x 2, column z is (theta_{0Z}, theta_{1Z})), the R^2 and the standard deviation of the
    residuals for each Z.
    """
    theta, R2, sigma = np.zeros((2, 2)), np.zeros(2), np.zeros(2)
    dates = np.arange(T_burn, len(K) - 1)
    for z in range(2):
        # the dates in state z, and the pairs (log K_t, log K_{t+1})
        ts = dates[zpath[dates] == z]
        x, yv = np.log(K[ts]), np.log(K[ts + 1])
        x_bar, y_bar = np.mean(x), np.mean(yv)
        slope = np.sum((x - x_bar) * (yv - y_bar)) / np.sum((x - x_bar) ** 2)
        theta[:, z] = y_bar - slope * x_bar, slope
        resid = yv - theta[0, z] - slope * x
        R2[z] = 1 - np.sum(resid**2) / np.sum((yv - y_bar) ** 2)
        sigma[z] = np.sqrt(np.sum(resid**2) / (len(resid) - 2))
    return theta, R2, sigma
# <<< regress_law_of_motion


# >>> KSEquilibrium
@dataclass
class KSEquilibrium:
    """
    The approximate equilibrium found by `solve_krusell_smith`: the economy and the
    objects from `ks_setup`, the forecasting rule theta with its R^2 and residual standard
    deviations sigma, the household's solution, the simulated shocks `zpath` and capital
    `K`, the last distribution `lam`, and `history`, the distance at each iteration.
    """
    eco: KSEconomy
    s: KSSetup
    theta: np.ndarray
    R2: np.ndarray
    sigma: np.ndarray
    sol: KSSolution
    zpath: np.ndarray
    K: np.ndarray
    lam: np.ndarray
    history: np.ndarray
# <<< KSEquilibrium


# >>> solve_krusell_smith
def solve_krusell_smith(eco=KSEconomy(), theta_start=None, omega=0.3, tol=1e-6, maxiter=200, callback=None):
    """
    The Krusell-Smith algorithm of slides 23 to 25:

    1. Guess theta. The default is slide 26's: theta_{0Z} = log K_ss, theta_{1Z} = 0, with
       K_ss the representative agent's steady state.
    2. Solve the household problem given the rule (`solve_ks_household`).
    3. Simulate the economy (`simulate_capital`), with the same shocks every time.
    4. Regress log K_{t+1} on log K_t for each Z (`regress_law_of_motion`).
    5. Stop if the new coefficients are within `tol` of the guess. Otherwise update
       with dampening, theta <- omega theta_new + (1 - omega) theta, and go back to step 2.

    Each household solve starts from the last one's policy. `callback(n, theta, d)` is called
    after every iteration, so a script can print as it goes.
    """
    s = ks_setup(eco)
    zpath = simulate_Z(eco, s)
    # 1. the first guess: K stays at the representative agent's steady state
    theta = np.array([[np.log(s.K_ra), np.log(s.K_ra)], [0.0, 0.0]]) if theta_start is None else theta_start.copy()
    # every simulation starts with all households at that steady state
    lam_start = initial_distribution(s.K_ra, zpath[0], eco, s)
    sol, history = None, []
    for n in range(1, maxiter + 1):
        # 2. the household problem, given the rule
        sol = solve_ks_household(theta, eco, s, c_start=None if sol is None else sol.c)
        # 3. simulate, 4. regress
        sim = simulate_capital(sol, zpath, eco, s, lam_start)
        theta_new, R2, sigma = regress_law_of_motion(sim.K, zpath, eco.T_burn)
        # 5. compare, then update
        d = np.max(np.abs(theta_new - theta))
        history.append(d)
        if callback is not None:
            callback(n, theta_new, d)
        if d < tol:
            return KSEquilibrium(eco, s, theta_new, R2, sigma, sol, zpath, sim.K, sim.lam, np.array(history))
        theta = omega * theta_new + (1 - omega) * theta
    raise RuntimeError(f"the forecasting rule did not converge in {maxiter} iterations")
# <<< solve_krusell_smith


# >>> forecast_errors
ForecastErrors = namedtuple("ForecastErrors", "dynamic_mean dynamic_max horizon horizon_mean horizon_max K_hat")


@njit(cache=True)
def iterate_rule(K0, zpath, theta):
    """The path of capital from K0 when the rule is used at every date of `zpath`."""
    K_hat = np.zeros(len(zpath) + 1)
    K_hat[0] = K0
    for t in range(len(zpath)):
        K_hat[t + 1] = forecast_K(K_hat[t], zpath[t], theta)
    return K_hat


def forecast_errors(eq, horizon=100):
    """
    How good is the rule? Two checks after the burn-in (slides 35 and 36, and Den Haan 2010):

      dynamic      start from the actual K once and iterate the rule forward for the
                   whole sample, never looking at the actual K again. The rule only
                   sees the shocks. Reports the mean and the maximum gap, in %.
      at horizon   start from the actual K at every date and iterate `horizon`
                   quarters (100 quarters = 25 years); the gap at the end, in %.

    The one-step-ahead errors are the regression residuals, sigma. `K_hat` is the path of the
    first check; it is zero before the burn-in ends.
    """
    K, zpath, theta = eq.K, eq.zpath, eq.theta
    T0, T = eq.eco.T_burn, len(K)
    # dynamic: the rule iterated from one starting point
    K_hat = np.zeros(T)
    K_hat[T0:] = iterate_rule(K[T0], zpath[T0:-1], theta)
    dyn = 100 * np.abs(np.log(K_hat[T0:]) - np.log(K[T0:]))
    # at a fixed horizon, from every starting date
    hor = np.zeros(T - horizon - T0)
    for t0 in range(T0, T - horizon):
        k_hat = iterate_rule(K[t0], zpath[t0:t0 + horizon], theta)[-1]
        hor[t0 - T0] = 100 * abs(np.log(k_hat) - np.log(K[t0 + horizon]))
    return ForecastErrors(np.mean(dyn), np.max(dyn), horizon, np.mean(hor), np.max(hor), K_hat)
# <<< forecast_errors
