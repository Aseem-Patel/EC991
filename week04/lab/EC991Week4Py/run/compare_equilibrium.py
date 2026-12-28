# The full equilibrium by every method, from the same bracket: the race (lecture slides 55 to 60).
# Only Step 3 of the loop differs. Default: the lab grid. With EC991_FULL=1 also the dense grid,
# which takes long for the two methods without speed-ups.
# Times are one thread, after a warm-up on a small grid, one run each; they depend on your machine.
# Run from the package folder:  python run/compare_equilibrium.py
import os
import sys
import time
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"                      # one thread; set before NumPy is imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ec991week4 import *

methods = [("vfi_grid", "VFI, grid search"), ("vfi_fast", "VFI, grid search + speed-ups"),
           ("vfi_interp", "VFI, interpolation"), ("vfi_interp_howard", "VFI, interpolation + Howard"), ("egm", "EGM")]

small = Economy(n_a=60, nu=0.1)
for method, _ in methods:                       # compile first
    solve_equilibrium(small, method=method, tol_r=1e-3)

full = os.environ.get("EC991_FULL", "0") == "1"
economies = [("lab grid: n_a = 300", Economy())]
if full:
    economies.append(("dense grid: n_a = 1000, distribution on 5000 points", dense_economy()))

rows = []
for label, econ in economies:
    print(f"\n{label}")
    print(f"{'method':<30} {'time (s)':>9} {'steps':>6} {'r*':>10} {'K':>9} {'Φ':>9} {'mean ε':>8} {'Gini':>8}")
    for method, name in methods:
        t0 = time.perf_counter()
        eq = solve_equilibrium(econ, method=method)
        t = time.perf_counter() - t0
        e = euler_errors(eq.sol, eq.hh, eq.s.P)
        m = model_stats(eq)
        print(f"{name:<30} {t:9.2f} {len(eq.history):6d} {eq.r:10.6f} {eq.K:9.4f} {eq.Phi:9.5f} {e.mean_log10:8.2f} {m.gini:8.3f}")
        rows.append(rf"{name} & {econ.n_a} & {t:.2f} & {len(eq.history)} & {eq.r:.4f} & {eq.K:.3f} & {e.mean_log10:.2f} \\")

# With EC991_FULL=1 the table is also written to output/.
if full:
    outdir = Path(__file__).resolve().parents[1] / "output"
    outdir.mkdir(exist_ok=True)
    n = len(methods)
    head = r"Method & $n_a$ & Time (s) & Steps & $r^*$ & $K$ & Mean $\log_{10}|\varepsilon|$ \\"
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule", head, r"\midrule", *rows[:n], r"\midrule", *rows[n:],
             r"\bottomrule", r"\end{tabular}"]
    (outdir / "week04_timing_equilibrium.tex").write_text("\n".join(lines) + "\n")
