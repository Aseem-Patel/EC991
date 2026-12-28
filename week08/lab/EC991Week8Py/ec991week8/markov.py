import numpy as np


# >>> rouwenhorst
def rouwenhorst(n_y, rho, sigma):
    """
    Rouwenhorst's method for log y' = rho log y + sigma eps, as in week 4. The grid logy is
    n_y equally spaced points between -+ sqrt(n_y - 1) sigma/sqrt(1-rho^2). P starts from the
    2 x 2 matrix with p = (1+rho)/2 on the diagonal and is built up one state at a time.
    """
    p = (1 + rho) / 2
    logy_max = np.sqrt(n_y - 1) * sigma / np.sqrt(1 - rho**2)
    P = np.array([[p, 1 - p], [1 - p, p]])
    for k in range(3, n_y + 1):
        # four copies of the previous matrix in the four corners, weighted p, 1-p, 1-p, p
        Z = np.zeros((k, k))
        Z[:-1, :-1] += p * P
        Z[:-1, 1:] += (1 - p) * P
        Z[1:, :-1] += (1 - p) * P
        Z[1:, 1:] += p * P
        # the interior rows were counted twice
        Z[1:-1, :] /= 2
        P = Z
    return np.linspace(-logy_max, logy_max, n_y), P
# <<< rouwenhorst


# >>> stationary
def stationary(P):
    """
    The stationary distribution pi of the chain: pi' P = pi' with the entries
    summing to one. Solved directly: the system (I - P') pi = 0 with its last
    equation replaced by sum(pi) = 1.
    """
    n_y = P.shape[0]
    A = np.eye(n_y) - P.T
    A[-1, :] = 1
    b = np.zeros(n_y)
    b[-1] = 1
    return np.linalg.solve(A, b)
# <<< stationary
