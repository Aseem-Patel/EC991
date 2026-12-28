from collections import namedtuple
from dataclasses import dataclass
from math import log
from typing import NamedTuple

import numpy as np


# >>> KletteKortum
class KletteKortum(NamedTuple):
    """
    Klette and Kortum (2004): a unit mass of product lines, and firms that own
    several of them. Time is in years.

    Every line has sales Y. Its producer charges the limit price gamma w / A, keeps
    the share pi = 1 - 1/gamma of sales as profit and employs 1/(gamma omega) workers,
    where omega = w / Y is the wage relative to output.
    """
    L: float = 1.0        # labour, used in production and in research
    gamma: float = 1.25   # quality step: an innovation on a line multiplies its productivity by gamma
    rho: float = 0.05     # rate of time preference; with log utility r - g = rho
    zeta: float = 20.0    # a firm with n lines needs zeta n z^eta researchers to innovate at rate n z
    eta: float = 2.0      # curvature of that research cost, eta > 1
    psi: float = 2.0      # researchers needed per entrant per year: an entry rate z_e needs psi z_e
# <<< KletteKortum


# >>> profit_share
def profit_share(m):
    """
    pi = 1 - 1/gamma: profit on one line as a share of its sales. The price is gamma
    times marginal cost, so cost is the share 1/gamma of sales.
    """
    return 1 - 1 / m.gamma
# <<< profit_share


# >>> incumbent_intensity
def incumbent_intensity(m, v, omega):
    """
    The innovation rate per line an incumbent chooses when one more line is worth
    v (relative to output) and the wage is omega (relative to output). It maximises
    z v - zeta omega z^eta, so

        v = zeta omega eta z^(eta-1)    =>    z = (v / (zeta omega eta))^(1/(eta-1)).

    The number of lines n does not enter.
    """
    return (max(v, 0.0) / (m.zeta * omega * m.eta)) ** (1 / (m.eta - 1))
# <<< incumbent_intensity


# >>> BGP
Labour = namedtuple("Labour", "production incumbents entrants")


@dataclass
class BGP:
    """
    The balanced growth path: the wage omega and the value of a line v, both relative
    to output; the innovation rate per line of incumbents z, the entry rate z_e,
    the rate x = z + z_e at which a line changes hands, and the growth rate
    g = x log gamma. `labour` is the split of L between production, incumbents'
    research and entrants' research.
    """
    omega: float
    v: float
    z: float
    z_e: float
    x: float
    g: float
    labour: Labour
# <<< BGP


# >>> solve_bgp
def solve_bgp(m):
    """
    The balanced growth path with positive entry, in four steps:

        labour market     omega = 1 / (L + rho psi)
        free entry        v = psi omega
        incumbents        z = (v / (zeta omega eta))^(1/(eta-1)) = (psi / (zeta eta))^(1/(eta-1))
        value of a line   v (rho + z_e) = pi - zeta omega z^eta
                          =>  z_e = pi/(psi omega) - z/eta - rho

    Then x = z + z_e and g = x log gamma. Raises an error when the formula gives
    z_e <= 0: at those parameters nobody enters, and this case is not covered here.
    """
    pi = profit_share(m)
    omega = 1 / (m.L + m.rho * m.psi)
    v = m.psi * omega
    z = incumbent_intensity(m, v, omega)
    z_e = (pi - m.zeta * omega * z**m.eta) / v - m.rho
    if z_e <= 0:
        raise ValueError(f"no entry at these parameters (z_e = {z_e:.4f} <= 0)")
    x = z + z_e
    labour = Labour(production=1 / (m.gamma * omega), incumbents=m.zeta * z**m.eta, entrants=m.psi * z_e)
    return BGP(omega, v, z, z_e, x, x * log(m.gamma), labour)
# <<< solve_bgp


# >>> bellman_residual
def bellman_residual(m, b):
    """
    The left side less the right side of the Bellman equation per line,

        rho v = pi - x v + z v - zeta omega z^eta,

    at the balanced growth path b. Zero when b is a solution.
    """
    return m.rho * b.v - (profit_share(m) - b.x * b.v + b.z * b.v - m.zeta * b.omega * b.z**m.eta)
# <<< bellman_residual


# >>> size_distribution
def size_distribution(z, z_e, N):
    """
    The stationary firm-size distribution. mu_n is the mass of firms with exactly
    n lines, for n = 1, ..., N:

        mu_n = (z_e / z) (1/n) (z / x)^n,    x = z + z_e.

    The first entry, `[0]`, is n = 1.
    """
    n = np.arange(1, N + 1)
    return (z_e / z) * (z / (z + z_e)) ** n / n


def firm_mass(z, z_e):
    """The total mass of firms, Sum_n mu_n = (z_e / z) log(x / z_e)."""
    return (z_e / z) * log((z + z_e) / z_e)


def firm_shares(z, z_e, N):
    """
    The share of firms with n lines: mu_n over the total mass. Only the ratio
    z_e / z matters for the shares.
    """
    return size_distribution(z, z_e, N) / firm_mass(z, z_e)
# <<< size_distribution
