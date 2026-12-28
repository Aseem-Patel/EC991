# EC991 Week 5: a 10-year panel of firms simulated from the equilibrium.
# Prints the panel's averages next to the model's, and writes the panel to
# output/panel.csv (one row per firm and year). Run from the package folder:
#   python run/simulate_panel.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week5 import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)

eq = solve_equilibrium(Industry())
st = industry_stats(eq)

# 10 years, about 1000 firms a year, a fixed seed so the numbers repeat
panel = simulate_panel(eq, T=10, N=1000, rng=np.random.default_rng(1234))

# averages over all firm-years, against the model's stationary values
print(f"Simulated panel: {len(np.unique(panel.firm))} firms, {len(panel.firm)} firm-years")
print("                      panel     model")
print(f"  exit rate          {np.mean(panel.exit):7.4f}   {st.exit_rate:7.4f}")
print(f"  entry rate         {np.mean(panel.age == 0):7.4f}   {st.entry_rate:7.4f}")
print(f"  average size       {np.mean(panel.n):7.2f}   {st.avg_size:7.2f}")
print(f"  mean age           {np.mean(panel.age):7.2f}   {st.mean_age:7.2f}")

# write the panel as a CSV file, one row per firm and year
columns = [getattr(panel, name) for name in ("firm", "year", "z", "n", "y", "age", "exit")]
np.savetxt(outdir / "panel.csv", np.column_stack(columns), fmt="%d,%d,%.6f,%.4f,%.4f,%d,%d",
           header="firm,year,z,n,y,age,exit", comments="")
print("Wrote output/panel.csv")
