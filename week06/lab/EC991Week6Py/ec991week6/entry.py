from collections import namedtuple

import numpy as np

from .firm import solve_firm

EntryValue = namedtuple("EntryValue", "Ve sol p")


# >>> entry_value
def entry_value(p, eco, s, V_start=None):
    """
    The first two steps of the algorithm at one price (tutorial slides 8 to 10 and 15 to 18): solve
    the incumbent's problem at p, then the value of entering. An entrant pays c_e,
    draws z with probabilities g_i = G(z_i) and starts next period with no inherited
    workers, m = 0:

        V^e(p) = -c_e + beta Sum_i g_i V(z_i, 0; p).

    Free entry with a positive mass of entrants needs V^e(p) = 0.
    """
    # Step 1: the incumbent's problem at p
    sol = solve_firm(p, eco, s, V_start=V_start)
    # the value of entry: entrants start with no workers, the first column of V
    Ve = -eco.c_e + eco.beta * np.sum(s.g * sol.V[:, 0])
    return EntryValue(Ve, sol, p)
# <<< entry_value


# >>> solve_price
def solve_price(eco, s, bracket=(0.5, 4.0), tol_p=1e-8, callback=lambda p, Ve: None):
    """
    The price at which free entry holds, V^e(p) = 0, by bisection, as in week 5: a
    higher p raises profit at every state, so V^e rises with p. If V^e(p) > 0 entry
    pays and p must fall; if V^e(p) < 0 it must rise. Each value function starts from
    the previous price's. Returns the result of `entry_value` at the price found and
    the (p, V^e) tried, in order.
    """
    history = []
    last = None                                   # the most recent result of entry_value

    def evaluate(p):
        nonlocal last
        # start the value function from the last price's V
        V_start = None if last is None else last.sol.V
        last = entry_value(p, eco, s, V_start=V_start)
        # record the price tried and V^e there
        history.append((p, last.Ve))
        callback(p, last.Ve)
        return last

    lo, hi = bracket
    # widen the bracket until entry is unprofitable at lo and profitable at hi
    while evaluate(lo).Ve > 0:
        lo /= 2
    while evaluate(hi).Ve < 0:
        hi *= 2
    e = last
    # bisect until the bracket is narrower than tol_p, relative to the price
    while hi - lo > tol_p * hi:
        e = evaluate((lo + hi) / 2)
        # entry pays: the price is too high; entry loses: it is too low
        if e.Ve > 0:
            hi = e.p
        else:
            lo = e.p
    return e, history
# <<< solve_price
