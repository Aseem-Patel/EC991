# The joint distribution of wealth and income at a fixed interest rate, computed two ways (lecture
# slides 40 to 52): Young's histogram, and a Monte Carlo panel of households under the same policy.
# Prints the time each takes, the moments side by side, and the joint table.
# Run from the package folder:  python run/solve_distribution.py
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week4 import *

econ = Economy()
s = setup(econ)
hh = Household(r=0.0377)
sol = solve_household(hh, s, method="egm")
g = policy_on_grid(sol, s.a_dist)

stationary_distribution(g, s.a_dist, s.P)                      # run both once first, to compile them
simulate_panel(g, s.a_dist, s.y, s.P, n_households=10, T=10)
t0 = time.perf_counter()
dist = stationary_distribution(g, s.a_dist, s.P)
t1 = time.perf_counter()
panel = simulate_panel(g, s.a_dist, s.y, s.P)
t_hist, t_mc = t1 - t0, time.perf_counter() - t1
lam_a = dist.lam.sum(axis=1)
sorted_a = np.sort(panel.a)


def q(p):
    return sorted_a[int(np.ceil(p * len(sorted_a))) - 1]


mean_hist, mean_mc = np.sum(s.a_dist * lam_a), np.mean(panel.a)
print(f"r = {hh.r:.4f}, w = {hh.w:.4f}, policy by EGM on the lab grid\n")
print(f"{'':<12} {'histogram':>12} {'Monte Carlo':>12}")
print(f"{'time (s)':<12} {t_hist:12.3f} {t_mc:12.3f}")
print(f"{'mean a':<12} {mean_hist:12.3f} {mean_mc:12.3f}")
for p in (0.25, 0.50, 0.95, 0.99):
    print(f"p{100 * p:<11.0f} {percentile(s.a_dist, lam_a, p):12.3f} {q(p):12.3f}")
print(f"\nthe histogram took {dist.iterations} iterations; the panel has 50,000 households over 1000 periods")

edges = [0.0, 1.0, 5.0, 10.0, 20.0, 40.0, np.inf]
T = joint_table(dist.lam, s.a_dist, edges)
T_mc = panel_table(panel, edges, len(s.y))
print("\nthe joint distribution, percent of households; rows are wealth bins, columns are y_1 to y_7")
print(f"{'a':<10}" + "".join(f"{v:8.2f}" for v in s.y))
for b in range(len(T)):
    print(f"{f'{edges[b]}+':<10}" + "".join(f"{100 * v:8.2f}" for v in T[b]))
print(f"\nlargest gap between the histogram's table and Monte Carlo's: {100 * np.max(np.abs(T - T_mc)):.2f} percentage points")
means = [np.sum(s.a_dist * dist.lam[:, j]) / np.sum(dist.lam[:, j]) for j in range(len(s.y))]
print("mean assets by income:", ", ".join(f"{m:.2f}" for m in means))

# With EC991_FULL=1 the comparison is also written to output/.
if os.environ.get("EC991_FULL", "0") == "1":
    outdir = Path(__file__).resolve().parents[1] / "output"
    outdir.mkdir(exist_ok=True)
    rows = [rf"Time (s) & {t_hist:.2f} & {t_mc:.2f} \\", rf"Mean assets & {mean_hist:.3f} & {mean_mc:.3f} \\"]
    for name, p in (("Median", 0.50), ("95th percentile", 0.95), ("99th percentile", 0.99)):
        rows.append(rf"{name} & {percentile(s.a_dist, lam_a, p):.3f} & {q(p):.3f} \\")
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r" & Histogram & Monte Carlo \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    (outdir / "week04_hist_vs_mc.tex").write_text("\n".join(lines) + "\n")
