# EC991 Week 6: what firing taxes do, and how much misallocation they cause.
#   1. The equilibrium at tau = 0, 0.1 and 1.0, side by side.
#   2. tau from 0 to 1: misallocation, output, the price and job reallocation (tutorial
#      slides 38 and 39); the graph goes to output/firing_taxes.png.
# Run from the package folder (11 equilibria):
#   python run/firing_taxes.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from ec991week6 import *
from plotting import plot_taxes

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)

# the equilibrium at every tau from 0 to 1
taus = [k / 10 for k in range(11)]
sweep = []
for tau in taus:
    eq = solve_equilibrium(Economy(tau=tau))
    sweep.append((aggregates(eq), misallocation(eq)))

# ---------------------------------------------------------------- 1. three equilibria
rows = [sweep[taus.index(tau)] for tau in (0.0, 0.1, 1.0)]
print(f"{'':30}{'tau = 0':>10}{'tau = 0.1':>10}{'tau = 1':>10}")
# one row of the table: a label, then the statistic f at each tau with this many digits
for name, f, digits in [("price p", lambda a, m: a.p, 4), ("output Y", lambda a, m: a.Y, 3),
                        ("labour supply N", lambda a, m: a.Ns, 3),
                        ("labour productivity Y / N", lambda a, m: a.Y / a.Ns, 4),
                        ("profits Pi", lambda a, m: a.Pi, 3), ("firing tax revenue T", lambda a, m: a.T, 3),
                        ("mass of firms B", lambda a, m: a.B, 4), ("mass of entrants M", lambda a, m: a.M, 4),
                        ("exit rate", lambda a, m: a.exit_rate, 4), ("average size", lambda a, m: a.avg_size, 2),
                        ("job reallocation", lambda a, m: a.job_creation, 4),
                        ("misallocation, MPL gap (%)", lambda a, m: m.mpl_gap, 3),
                        ("output lost, 1 - Omega (%)", lambda a, m: m.output_lost, 3),
                        ("share of firms inactive", lambda a, m: m.share_inactive, 3)]:
    print(f"  {name:28}" + "".join(f"{f(a, m):10.{digits}f}" for a, m in rows))

# ---------------------------------------------------------------- 2. tau from 0 to 1
Y0 = sweep[0][0].Y                                     # output at tau = 0, the reference
print("\n   tau    MPL gap %   output lost %  Y / Y(tau=0)   job reallocation")
for tau, (a, m) in zip(taus, sweep):
    print(f"  {tau:4.1f}   {m.mpl_gap:9.3f}   {m.output_lost:13.3f}   {a.Y / Y0:11.4f}   {a.job_creation:16.4f}")

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))
plot_taxes(ax, taus, sweep)
fig.savefig(outdir / "firing_taxes.png")
print("\nwrote output/firing_taxes.png")
