# EC991 Week 5: the stationary equilibrium of the Hopenhayn model, step by step.
# Prints V^e at every price the bisection tries, then the statistics.
# Run from the package folder:
#   python run/solve_equilibrium.py                    # VFI
#   python run/solve_equilibrium.py policy_iteration   # or howard
import sys
from itertools import count
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week5 import *

method = sys.argv[1] if len(sys.argv) > 1 else "vfi"
ind = Industry()
print(f"Hopenhayn, method = {method}: eta = {ind.eta:.3f}, beta = {ind.beta}, c_e = {ind.c_e}, "
      f"c_f = {ind.c_f}, D_bar = {ind.D_bar}, rho = {ind.rho}, sigma = {ind.sigma}, n_z = {ind.n_z}")
print("   step   price p     V^e(p)")
step = count(1)
eq = solve_equilibrium(ind, method=method, callback=lambda p, Ve: print(f"   {next(step):4d}   {p:.8f}  {Ve:+.3e}"))

st = industry_stats(eq)
print("\nEquilibrium")
print(f"  price p                     {st.p:.5f}")
print(f"  mass of entrants M          {st.M:.5f}")
print(f"  number of firms             {st.firms:.5f}")
print(f"  entry rate = exit rate      {st.entry_rate:.4f}")
print(f"  exit threshold z_tilde      {st.z_tilde:.4f}  (first grid point that stays: {eq.s.z[~eq.sol.chi][0]:.4f})")
print(f"  average size (workers)      {st.avg_size:.2f}")
print(f"  mean age (years)            {st.mean_age:.2f}")
print(f"  output Y = demand D_bar/p   {st.Y:.4f} = {st.demand:.4f}")
print(f"  aggregate profits           {st.profits:.4f}")
print(f"  labour: production {st.N_prod:.2f}, fixed costs {st.N_fixed:.2f}, entry {st.N_entry:.2f}, total {st.N:.2f}")

print("\nSize classes (production workers): share of firms and of employment")
edges = [0, 10, 20, 50, 100, 500, np.inf]
sd = size_distribution(eq, edges)
for k in range(len(edges) - 1):
    upper = "" if np.isinf(edges[k + 1]) else edges[k + 1]
    print(f"  {edges[k]:5d} to {upper:<5}  firms {100 * sd.firms[k]:5.1f}%   employment {100 * sd.employment[k]:5.1f}%")
