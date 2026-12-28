from collections import namedtuple

import numpy as np

from .bellman import solve_firm
from .industry import static_decisions

EntryValue = namedtuple("EntryValue", "Ve sol dec p")


# >>> entry_value
def entry_value(p, ind, s, method="vfi", V_start=None):
    """
    Steps 1 to 3 at one price (lecture slides 57 to 61): the static decisions at p,
    the incumbent's value function, then the value of entering,

        V^e(p) = -c_e + beta Sum_i g_i V(z_i; p).

    Free entry with a positive mass of entrants needs V^e(p) = 0. Returns V^e, the
    firm's solution and the static decisions.
    """
    # Step 1: labour, output and profit at every grid point, at this price
    dec = static_decisions(p, s.z, ind.eta, ind.c_f)
    # Step 2: the incumbent's value function and exit rule, given those profits
    sol = solve_firm(dec.pi, s.F, ind.beta, method=method, V_start=V_start)
    # Step 3: pay c_e, draw z from g, and receive the discounted value of that z
    Ve = -ind.c_e + ind.beta * np.sum(s.g * sol.V)
    return EntryValue(Ve, sol, dec, p)
# <<< entry_value


# >>> solve_price
def solve_price(ind, s, method="vfi", bracket=(0.1, 10.0), tol_p=1e-8, warm_start=True,
                callback=lambda p, Ve: None):
    """
    Step 4 (slides 60 and 61): the price at which free entry holds, V^e(p) = 0, by bisection.
    V is increasing in p, so V^e is too: if V^e(p) > 0 entry is too attractive and p
    falls; if V^e(p) < 0 it rises. The bracket is widened until V^e changes sign
    across it. Stops when the bracket is narrower than `tol_p` times p. `warm_start`
    starts each value function from the previous price's. Returns the result of
    `entry_value` at the price found, and the (p, V^e) tried, in order.
    """
    history = []
    last = None

    # one evaluation of V^e(p), warm-started from the last value function, and logged
    def evaluate(p):
        nonlocal last
        V_start = last.sol.V if warm_start and last is not None else None
        last = entry_value(p, ind, s, method=method, V_start=V_start)
        history.append((p, last.Ve))
        callback(p, last.Ve)
        return last

    lo, hi = bracket
    # widen the bracket until entry is unprofitable at lo and profitable at hi
    while evaluate(lo).Ve > 0:
        lo /= 2
    while evaluate(hi).Ve < 0:
        hi *= 2
    # halve the bracket until it is narrow enough
    e = last
    while hi - lo > tol_p * hi:
        e = evaluate((lo + hi) / 2)
        # V^e > 0: entering pays, so the price must fall. Otherwise it must rise
        if e.Ve > 0:
            hi = e.p
        else:
            lo = e.p
    return e, history
# <<< solve_price
