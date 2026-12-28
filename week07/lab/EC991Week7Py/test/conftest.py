import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from ec991week7 import *
from ec991week7 import ks_equilibrium

# the numbers of the Julia package, written by make_reference.jl
REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().splitlines())}


def julia_Z(eco, s):
    """
    Julia's path of the aggregate state, in place of `simulate_Z`: NumPy and Julia draw
    different random numbers from the same seed. It starts in a boom and changes at the saved dates.
    """
    changes = np.zeros(KSEconomy().T_sim, dtype=np.int64)
    changes[REF["ks_switches"].astype(int)] = 1
    return ((1 + np.cumsum(changes)) % 2)[:eco.T_sim]


# The solutions that both test files use, solved once
@pytest.fixture(scope="session")
def eq():
    # a shorter simulation than the default, to keep the tests quick
    with pytest.MonkeyPatch.context() as m:
        m.setattr(ks_equilibrium, "simulate_Z", julia_Z)
        return solve_krusell_smith(KSEconomy(T_sim=4_000, T_burn=500))


@pytest.fixture(scope="session")
def ss():
    return solve_steady_state(Economy())


@pytest.fixture(scope="session")
def ss_tax():
    return solve_steady_state(Economy(tau=0.2))


@pytest.fixture(scope="session")
def tr(ss):
    return mit_shock(ss)


@pytest.fixture(scope="session")
def tr_tax(ss, ss_tax):
    return tax_reform(ss, ss_tax)
