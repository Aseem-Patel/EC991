import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ec991week6 import Economy, solve_equilibrium


@pytest.fixture(scope="session")
def equilibria():
    """The equilibria at tau = 0, 0.1 and 1, solved once for both test files, in parallel."""
    taus = (0.0, 0.1, 1.0)
    with ProcessPoolExecutor(len(taus)) as pool:
        return dict(zip(taus, pool.map(solve_equilibrium, [Economy(tau=tau) for tau in taus])))
