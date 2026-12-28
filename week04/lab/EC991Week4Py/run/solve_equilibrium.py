# The equilibrium by one method, printing Φ(r) at every step of the bisection, then the model
# statistics of lecture slide 63.
# Run from the package folder:  python run/solve_equilibrium.py [method] [dense]
#   method: egm (default), vfi_grid, vfi_fast, vfi_interp, vfi_interp_howard
#   dense:  add the word to use the grid behind the lecture's figures
# In an interactive session, skip the script and call the function:
#   from ec991week4 import *;  eq = solve_equilibrium(Economy(), method="vfi_fast");  model_stats(eq)
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ec991week4 import *

method = sys.argv[1] if len(sys.argv) > 1 else "egm"
econ = dense_economy() if "dense" in sys.argv else Economy()


def show_step(r, Phi):
    print(f"  r = {r:9.6f}   Φ(r) = {Phi:12.5f}")


print(f"method = {method}, n_a = {econ.n_a}, n_dist = {econ.n_dist}, n_y = {econ.n_y}")
t0 = time.perf_counter()
eq = solve_equilibrium(econ, method=method, callback=show_step)
print(f"\n{len(eq.history)} steps in {time.perf_counter() - t0:.1f} s (includes compilation on the first run)\n")

m = model_stats(eq)
print(f"Equilibrium wage and interest rate  {m.w:8.4f} {m.r:8.4f}")
print(f"Capital demand and asset supply     {m.K:8.4f} {m.Ea:8.4f}")
print(f"Labour supply                       {m.N:8.3f}")
print(f"K/N                                 {m.K_N:8.3f}")
print(f"Output                              {m.Y:8.3f}")
print(f"Assets to output                    {m.A_Y:8.3f}")
print(f"Mass at the limit, constrained      {m.at_limit:8.3f} {m.constrained:8.3f}")
print(f"Mean and std of assets              {m.mean_a:8.3f} {m.std_a:8.3f}")
print(f"p25, p50, p95, p99 of assets        {m.p25:8.3f} {m.p50:8.3f} {m.p95:8.3f} {m.p99:8.3f}")
print(f"Gini, top 10% and top 1% shares     {m.gini:8.3f} {m.top10:8.3f} {m.top1:8.3f}")
