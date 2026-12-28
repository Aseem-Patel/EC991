import numpy as np


# >>> exit_transition
def exit_transition(F, chi):
    """
    F_hat (lecture slides 62 to 64): the transition matrix with the rows of exiting firms set
    to zero, F_hat_ij = (1 - chi_i) F_ij. Rows of firms that stay still sum to one; rows of
    firms that exit sum to zero, because they leave the industry.
    """
    return (1 - chi)[:, None] * F
# <<< exit_transition


# >>> stationary_measure
def stationary_measure(F_hat, g, M=1.0, method="linear", tol=1e-12, maxiter=100_000):
    """
    The stationary measure of firms over the grid (slides 62 to 64), from the law of motion

        mu' = F_hat' mu + M g.

    "linear" solves mu = (I - F_hat')^(-1) M g directly. "iterate" applies the law of
    motion from mu = 0 until it stops changing, as for the household distribution in
    week 4. Unlike week 4, mu is a measure, not a probability: it does not sum to one,
    and it is proportional to M.
    """
    # "linear": mu = F_hat' mu + M g rearranges to (I - F_hat') mu = M g, solved in one step
    if method == "linear":
        return np.linalg.solve(np.eye(len(g)) - F_hat.T, M * g)
    if method != "iterate":
        raise ValueError('method must be "linear" or "iterate"')
    mu0 = np.zeros(len(g))
    for _ in range(maxiter):
        # survivors move with F_hat, entrants arrive with g
        mu1 = F_hat.T @ mu0 + M * g
        # stop when the measure no longer changes
        if np.max(np.abs(mu1 - mu0)) < tol * np.max(mu1):
            return mu1
        mu0 = mu1
    raise RuntimeError(f"the measure did not converge in {maxiter} iterations")
# <<< stationary_measure


# >>> cohorts
def cohorts(F_hat, g, A):
    """
    Firms by age, per unit mass of entrants: column a is the measure of firms of
    age a, (F_hat')^a g, for a = 0, ..., A. Age 0 is the entrants' first period of
    production. Summing the columns over all ages gives (I - F_hat')^(-1) g, the stationary
    measure, because each cohort is the previous one moved on by a year.
    """
    C = np.zeros((len(g), A + 1))
    # age 0: the entrants, spread over the grid by g
    C[:, 0] = g
    for a in range(A):
        # each year the survivors move on with F_hat'; exiters drop out
        C[:, a + 1] = F_hat.T @ C[:, a]
    return C
# <<< cohorts
