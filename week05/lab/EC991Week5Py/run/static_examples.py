# EC991 Week 5: the static economy (lecture slides 14 to 39) in numbers.
#   1. two firms, z = (1, 2), eta = 2/3, N = 9: the efficient split, Y = Z N^eta, and an equal split
#   2. misallocation: Omega when wedges are random, and when they tax productive firms
#   3. the planner's choice of the number of firms
# Run from the package folder:  python run/static_examples.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week5 import *

# ---------------------------------------------------------------- 1. two firms
z, eta, N = np.array([1.0, 2.0]), 2 / 3, 9.0
e = efficient_allocation(z, N, eta)
Z = aggregate_tfp(z, eta)
print(f"Two firms, z = {z}, eta = 2/3, N = 9")
print(f"  efficient: n = ({e.n[0]:.2f}, {e.n[1]:.2f}), y = ({e.y[0]:.2f}, {e.y[1]:.2f}), Y = {e.Y:.3f}")
print(f"  Z = (1^3 + 2^3)^(1/3) = {Z:.4f}, and Z N^eta = {Z * N**eta:.3f}")
tau = z[0] / z - 1                                   # (1 + tau) z equal across firms: equal split
w = allocation_with_wedges(z, tau, N, eta)
print(f"  equal split: n = ({w.n[0]:.2f}, {w.n[1]:.2f}), Y = {w.Y:.3f}, Omega = {misallocation(z, tau, eta):.4f}, "
      f"output lost {100 * (1 - w.Y / e.Y):.1f}%")

# ---------------------------------------------------------------- 2. misallocation
# The productivity distribution of the dynamic model: its grid and invariant weights.
s = setup(Industry())
f = s.g
dev = s.logz - np.sum(f * s.logz)
zeta = dev / np.sqrt(np.sum(f * dev**2))             # standardised log z
print("\nMisallocation, eta = 2/3, z from the model's invariant distribution")
print("  sd of log(1 + tau)   random +-sd   taxing productive firms")
for sd in (0.0, 0.1, 0.2, 0.3, 0.5):
    # random: half the firms at each z get +sd, half get -sd (in logs)
    zz, mm = np.append(s.z, s.z), np.append(f, f) / 2
    Omega_rand = misallocation(zz, np.exp(np.repeat([sd, -sd], len(f))) - 1, eta, mm)
    Omega_corr = misallocation(s.z, np.exp(-sd * zeta) - 1, eta, f)
    print(f"  {sd:18.1f}   {Omega_rand:11.4f}   {Omega_corr:23.4f}")

# ---------------------------------------------------------------- 3. entry
print("\nThe planner's choice of firms, eta = 2/3, N = 100")
for c_e in (0.5, 1.0, 2.0):
    pe = planner_entry(100.0, c_e, eta)
    print(f"  c_e = {c_e:.1f}: M = {pe.M:.2f} firms, {pe.N_p:.1f} production workers, Y/N = {pe.Y / 100:.3f}")
