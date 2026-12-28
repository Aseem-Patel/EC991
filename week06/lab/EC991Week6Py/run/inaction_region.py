# EC991 Week 6: the inaction region, at the baseline firing tax and at ten times it
# (tutorial slides 31 to 33). Solves both equilibria, prints the hiring and firing
# targets at a few productivities, and writes the two graphs to output/:
#   inaction_region.png            tau = 0.1
#   inaction_region_high_tax.png   tau = 1.0
# Run from the package folder:
#   python run/inaction_region.py
#   python run/inaction_region.py 0.5     # any other tax for the second graph
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from ec991week6 import *
from plotting import plot_inaction

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)

tau_high = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
for tau, file in ((0.1, "inaction_region.png"), (tau_high, "inaction_region_high_tax.png")):
    eq = solve_equilibrium(Economy(tau=tau))
    r = inaction_region(eq.sol, eq.s)
    print(f"tau = {tau}: equilibrium price p = {eq.p:.4f}")
    print("      z     n_L(z)    n_H(z)   n_H / n_L")
    for zz in (2.0, 4.0, 6.0, 8.0, 10.0):
        i = np.argmin(np.abs(r.z - zz))                  # the grid point nearest zz
        print(f"  {r.z[i]:5.2f}  {r.nL[i]:9.1f} {r.nH[i]:9.1f}   {r.nH[i] / max(r.nL[i], 1e-16):7.3f}")
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    plot_inaction(ax, eq, title=f"Inaction region, τ = {tau}")
    fig.savefig(outdir / file)
    print(f"  wrote output/{file}\n")
