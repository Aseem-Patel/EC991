# One household solve at a fixed interest rate, by all five methods: the speed-accuracy table.
# Grid search, grid search with the speed-ups, interpolate-then-optimise, the same with Howard,
# and EGM (lecture slides 9 to 38). Accuracy is measured two ways: Euler errors between grid
# points, and the gap to a reference policy from EGM on a much finer grid, both for assets up to 50.
# Default: the lab grid, n_a = 300. With EC991_FULL=1 also the dense grid, n_a = 1000.
# Times are one thread, after a warm-up, the median of three runs; they depend on your machine.
# Run from the package folder:  python run/compare_household.py
import os
import sys
import time
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"                      # one thread; set before NumPy is imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week4 import *

hh = Household(r=0.0377)                        # close to the equilibrium rate
logy, P = rouwenhorst(7, 0.9, 0.1)
y = np.exp(logy)
n_H = 50

methods = [
    ("VFI, grid search",             lambda h, a: solve_vfi(h, a, y, P)),
    ("VFI, grid search + speed-ups", lambda h, a: solve_vfi(h, a, y, P, step=bellman_step_fast, n_H=n_H)),
    ("VFI, interpolation",           lambda h, a: solve_vfi(h, a, y, P, step=bellman_step_interp)),
    ("VFI, interpolation + Howard",  lambda h, a: solve_vfi(h, a, y, P, step=bellman_step_interp, n_H=n_H, howard_from=0.01)),
    ("EGM",                          lambda h, a: solve_egm(h, a, y, P)),
]

reference = solve_egm(hh, asset_grid(5000, 250.0, nu=0.002), y, P, tol=1e-10)
small = asset_grid(30, 250.0, nu=0.2)
for _, f in methods:                            # compile everything before the clock starts
    f(hh, small)


def timed(f, *args):
    t0 = time.perf_counter()
    f(*args)
    return time.perf_counter() - t0


grids = [("lab grid, n_a = 300, ν = 0.025", asset_grid(300, 250.0, nu=0.025))]
if os.environ.get("EC991_FULL", "0") == "1":
    grids.append(("dense grid, n_a = 1000, ν = 0.008", asset_grid(1000, 250.0, nu=0.008)))

print(f"r = {hh.r:.4f}, w = {hh.w:.4f}, n_y = {len(y)}, Howard n_H = {n_H}")
rows = []
for label, a in grids:
    print(f"\n{label}")
    print(f"{'method':<30} {'time (s)':>10} {'iters':>7} {'max log10|ε|':>12} {'mean log10|ε|':>12} {'policy gap':>12}")
    for name, f in methods:
        t = np.median([timed(f, hh, a) for _ in range(3)])
        sol = f(hh, a)
        e = euler_errors(sol, hh, P)
        gap = compare_policies(sol, reference, a_hi=50.0).gap
        print(f"{name:<30} {t:10.3f} {sol.iterations:7d} {e.max_log10:12.2f} {e.mean_log10:12.2f} {gap:12.5f}")
        rows.append(rf"{name} & {len(a)} & {t:.3f} & {sol.iterations} & {e.mean_log10:.2f} & {gap:.5f} \\")

# With EC991_FULL=1 the table is also written to output/.
if len(grids) == 2:
    outdir = Path(__file__).resolve().parents[1] / "output"
    outdir.mkdir(exist_ok=True)
    n = len(methods)
    head = r"Method & $n_a$ & Time (s) & Iterations & Mean $\log_{10}|\varepsilon|$ & Policy gap \\"
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule", head, r"\midrule", *rows[:n], r"\midrule", *rows[n:],
             r"\bottomrule", r"\end{tabular}"]
    (outdir / "week04_timing_household.tex").write_text("\n".join(lines) + "\n")
