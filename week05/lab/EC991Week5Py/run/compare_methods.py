# EC991 Week 5: VFI, Howard and policy iteration on the incumbent's problem.
#   1. one solve at a fixed price, from the same cold start: iterations, time, distance to the exact V
#   2. the full equilibrium: time and the price, on the lab grid and a fine grid
# One thread for the matrix products, after a warm-up run, median of 5 runs.
# Run from the package folder:  python run/compare_methods.py
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for library in ("OPENBLAS", "MKL", "OMP"):           # before NumPy is imported
    os.environ[f"{library}_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"           # the same on a Mac

from time import perf_counter

import numpy as np
from ec991week5 import *

methods = {"vfi": "VFI", "howard": "VFI + Howard (n_H = 20)", "policy_iteration": "policy iteration"}


def median_time(f, n=5):
    f()                                              # warm up
    times = []
    for _ in range(n):
        start = perf_counter()
        f()
        times.append(perf_counter() - start)
    return np.median(times)


# ---------------------------------------------------------------- 1. one solve at p = 1.4862
print("One solve of the incumbent's problem at p = 1.4862, from V = pi")
print("  n_z   method                     iterations   time (ms)   max |V - V_exact| / max |V|")
for n_z in (101, 1001):
    ind = Industry(n_z=n_z)
    s = setup(ind)
    d = static_decisions(1.4862, s.z, ind.eta, ind.c_f)
    exact = solve_firm(d.pi, s.F, ind.beta, method="policy_iteration").V
    for m, name in methods.items():
        sol = solve_firm(d.pi, s.F, ind.beta, method=m)
        t = median_time(lambda: solve_firm(d.pi, s.F, ind.beta, method=m))
        gap = np.max(np.abs(sol.V - exact)) / np.max(np.abs(exact))
        print(f"  {n_z:4d}  {name:25}  {sol.iterations:10d}  {1000 * t:10.3f}   {gap:.1e}")

# ---------------------------------------------------------------- 2. the equilibrium
print("\nThe equilibrium, by bisection on p")
print("  n_z   method                     time (s)   price p")
for n_z in (101, 1001):
    ind = Industry(n_z=n_z)
    for m, name in methods.items():
        t = median_time(lambda: solve_equilibrium(ind, method=m), n=3)
        p = solve_equilibrium(ind, method=m).p
        print(f"  {n_z:4d}  {name:25}  {t:8.3f}   {p:.6f}")
