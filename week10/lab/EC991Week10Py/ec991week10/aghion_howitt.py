from collections import namedtuple
from math import log
from typing import NamedTuple

import numpy as np


# >>> AghionHowitt
class AghionHowitt(NamedTuple):
    """
    The economy of the lecture, with time in years. Individuals work in
    manufacturing (y) or in research (z), y + z = L. `lam` is the lecture's
    lambda, a word that Python keeps for itself.
    """
    L: float = 100.0      # individuals
    alpha: float = 0.6    # final output is Y = A y^alpha, with y the number of engines
    gamma: float = 1.5    # quality step: an innovation takes A to gamma A
    lam: float = 0.001    # arrival rate of new designs per researcher, so lam z in total
    rho: float = 0.06     # rate of time preference; with linear utility the interest rate is rho
# <<< AghionHowitt


# >>> pricing
def monopoly_price(m, w):
    """The price w/alpha that the incumbent would like to charge."""
    return w / m.alpha


def limit_price(m, w):
    """
    The highest price that keeps the previous supplier out. It can still make the
    old engine at cost w, and one new engine replaces gamma^(1/alpha) old ones, so
    the new price cannot exceed gamma^(1/alpha) w.
    """
    return m.gamma ** (1 / m.alpha) * w


def markup(m):
    """
    The price charged is the lower of the two, and the markup is the price over
    the wage:

        markup = min{1/alpha, gamma^(1/alpha)}.
    """
    return min(1 / m.alpha, m.gamma ** (1 / m.alpha))


def is_drastic(m):
    """The innovation is drastic when the limit price does not bind, gamma >= alpha^(-alpha)."""
    return m.gamma >= m.alpha ** (-m.alpha)
# <<< pricing


# >>> static_equilibrium
StaticEquilibrium = namedtuple("StaticEquilibrium", "p w pi Y")


def static_equilibrium(m, A, y):
    """
    Prices, the wage and profits when the best design has quality A and y
    individuals work in manufacturing. The buyer pays its marginal product for
    the y engines, and the incumbent's price is its markup over the wage:

        p = alpha A y^(alpha-1),    w = p / markup,    pi = (p - w) y,    Y = A y^alpha.

    With a drastic innovation the markup is 1/alpha, so w = alpha^2 A y^(alpha-1) and
    pi = (1-alpha)/alpha * w y.
    """
    p = m.alpha * A * y ** (m.alpha - 1)
    w = p / markup(m)
    return StaticEquilibrium(p=p, w=w, pi=(p - w) * y, Y=A * y**m.alpha)
# <<< static_equilibrium


# >>> innovation_value
def innovation_value(pi, rho, hazard):
    """
    The value of a blueprint that pays pi per year until the next innovation,
    which arrives at rate `hazard` (lambda z in the lecture):

        V = integral of e^(-rho s) e^(-hazard s) pi ds = pi / (rho + hazard).
    """
    return pi / (rho + hazard)
# <<< innovation_value


# >>> research_return
def profit_ratio(m):
    """
    phi, the next incumbent's profit relative to today's manufacturing wage bill,
    pi_{k+1} = phi w_k (L - z), with phi = (markup - 1) gamma; for a drastic innovation
    phi = (1-alpha) gamma / alpha.
    """
    return (markup(m) - 1) * m.gamma


def research_return(m, z):
    """
    The expected return to research relative to the wage,

        R(z) = lambda V_{k+1} / w_k = lambda phi (L - z) / (rho + lambda z).

    It falls with z: more researchers mean fewer engines sold (a smaller prize)
    and a higher displacement rate lambda z (a shorter monopoly). z can be an array.
    """
    return m.lam * profit_ratio(m) * (m.L - z) / (m.rho + m.lam * z)
# <<< research_return


# >>> research_employment
def research_employment(m):
    """
    Equilibrium research employment from R(z) = 1,

        z* = max{0, (phi L - rho/lambda) / (1 + phi)}.

    If R(0) <= 1 nobody does research.
    """
    return max(0.0, (profit_ratio(m) * m.L - m.rho / m.lam) / (1 + profit_ratio(m)))
# <<< research_employment


# >>> solve_research
def solve_research(m, tol=1e-10, maxiter=200):
    """
    The same z* by bisection on R(z) = 1 over [0, L], without the formula. R is
    strictly decreasing, so raise z when research pays more than the wage,
    R(z) > 1, and lower it otherwise. Returns z* and the history of (z, R(z)).
    """
    history = []
    if research_return(m, 0.0) <= 1:
        return 0.0, history
    lo, hi = 0.0, m.L
    z = (lo + hi) / 2
    for _ in range(maxiter):
        z = (lo + hi) / 2
        R = research_return(m, z)
        history.append((z, R))
        if abs(R - 1) < tol:
            break
        if R > 1:
            lo = z
        else:
            hi = z
    return z, history
# <<< solve_research


# >>> growth_rate
def growth_rate(m, z=None):
    """
    Expected log growth with z researchers. Each innovation adds log gamma to log
    output and arrives at rate lambda z, so

        g = lambda z log gamma.

    `growth_rate(m)` uses the equilibrium z*.
    """
    z = research_employment(m) if z is None else z
    return m.lam * z * log(m.gamma)


def expected_output_growth(m, z):
    """
    The growth rate of expected output with z researchers. Each innovation adds
    the fraction gamma - 1 of current output to its level, so expected output grows at

        lambda z (gamma - 1) > g.
    """
    return m.lam * z * (m.gamma - 1)
# <<< growth_rate


# >>> welfare
def welfare(m, z, A0=1.0):
    """
    Expected lifetime utility with a constant number z of researchers,

        U(z) = E integral of e^(-rho t) A_t (L - z)^alpha dt
             = A0 (L - z)^alpha / (rho - lambda z (gamma - 1)).

    The numerator is consumption today; the denominator discounts at rho less the
    growth rate of expected consumption. Needs rho > lambda z (gamma - 1). z can be
    an array.
    """
    discount = m.rho - expected_output_growth(m, z)
    if np.any(discount <= 0):
        raise ValueError("welfare is infinite: rho must exceed lambda z (gamma - 1)")
    return A0 * (m.L - z) ** m.alpha / discount
# <<< welfare


# >>> planner_research
def planner_research(m):
    """
    The planner's research employment, which maximises U(z) on [0, L]:

        z_SP = max{0, (L - alpha rho / b) / (1 - alpha)},    b = lambda (gamma - 1).

    Needs rho > b L, so that U(z) is finite for every z.
    """
    b = m.lam * (m.gamma - 1)
    if m.rho <= b * m.L:
        raise ValueError("the planner's problem needs rho > lambda L (gamma - 1)")
    return max(0.0, (m.L - m.alpha * m.rho / b) / (1 - m.alpha))
# <<< planner_research
