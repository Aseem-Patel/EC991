# EC991 Week 6: the stationary equilibrium of Hopenhayn-Rogerson, step by step.
# Prints V^e at every price the bisection tries, then the model's statistics.
# Run from the package folder:
#   python run/solve_equilibrium.py          # tau = 0.1
#   python run/solve_equilibrium.py 0        # any other firing tax
import sys
from itertools import count
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ec991week6 import *

tau = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
eco = Economy(tau=tau)
print(f"Hopenhayn-Rogerson: tau = {eco.tau}, eta = {eco.eta:.3f}, beta = {eco.beta}, c_e = {eco.c_e}, "
      f"c_f = {eco.c_f}, D_bar = {eco.D_bar}, rho = {eco.rho}, sigma = {eco.sigma}, grid {eco.n_z} x {eco.n_n}")
print("   step   price p     V^e(p)")
# the bisection calls this at every price it tries: print the step, p and V^e(p)
step = count(1)
eq = solve_equilibrium(eco, callback=lambda p, Ve: print(f"   {next(step):4d}   {p:.8f}  {Ve:+.3e}"))

a = aggregates(eq)
m = misallocation(eq)
print("\nModel statistics")
print(f"  price p                     {a.p:.4f}")
print(f"  average firm size           {a.avg_size:.2f}")
print(f"  exit rate = entry rate      {a.exit_rate:.4f} = {a.entry_rate:.4f}")
print(f"  average productivity        {a.avg_z:.4f}")
print(f"  average misallocation (%)   {m.mpl_gap:.3f}   (employment-weighted {m.mpl_gap_emp:.3f})")
print(f"  output lost to it (%)       {m.output_lost:.3f}   (Omega = {m.Omega:.5f})")
print(f"  firms in the inaction region {m.share_inactive:.3f}")
print(f"  output Y = demand C         {a.Y:.4f} = {a.C:.4f}")
print(f"  labour supply = demand      {a.Ns:.4f} = {a.Nd:.4f}")
print(f"  firing tax revenue T        {a.T:.4f}")
print(f"  profits Pi                  {a.Pi:.4f}")
print(f"  mass of firms B             {a.B:.4f}")
print(f"  mass of entrants M          {a.M:.4f}")
print(f"  job creation = destruction  {a.job_creation:.4f} = {a.job_destruction:.4f}  (share of employment)")

print("\nCumulative shares by size (workers n)")
sd = size_distribution(eq, [10, 20, 50, 100, 1000])
print("  size          " + "".join(f"{c:6d}" for c in sd.cutoffs))
print("  firms         " + "".join(f"{x:6.3f}" for x in sd.firms))
print("  employment    " + "".join(f"{x:6.3f}" for x in sd.employment))
