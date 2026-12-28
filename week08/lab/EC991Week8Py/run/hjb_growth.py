# EC991 Week 8, Part B: the neoclassical growth model's HJB equation, solved by the
# explicit and the implicit finite difference methods. Times both on grids of
# different sizes, checks they reach the same solution, and shows the explicit
# method failing when its step is too large. Writes three graphs to output/:
#   hjb_solution.png       V, c and s, both methods
#   hjb_convergence.png    the HJB residual at each iteration
#   hjb_capital_path.png   capital over time, from below and above k*
# Run from the package folder:
#   python run/hjb_growth.py
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week8 import *
from plotting import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)


def timed(f, *args, **kwargs):
    """Run f and return its result and the seconds it took."""
    start = perf_counter()
    result = f(*args, **kwargs)
    return result, perf_counter() - start


# compile once on a small grid, so the timings are run time only
hjb_explicit(Growth(I=50)), hjb_implicit(Growth(I=50))

m = Growth()
print(f"Growth model: γ = {m.gamma:.0f}, α = {m.alpha:.1f}, δ = {m.delta:.2f}, ρ = {m.rho:.2f}; "
      f"k* = {steady_state_capital(m):.4f}")

print("\nExplicit against implicit (stop when the largest |HJB residual| < 1e-6)")
print("     I   explicit: h          iterations  seconds   implicit: h   iterations  seconds   max|V_ex - V_im|")
for I in (250, 500, 1000, 2000):
    ex, t_ex = timed(hjb_explicit, Growth(I=I))
    im, t_im = timed(hjb_implicit, Growth(I=I))
    print(f"  {I:4d}   {ex.h:10.2e}  {ex.iterations:10d}  {t_ex:8.3f}   {im.h:10.0f}  {im.iterations:10d}  {t_im:8.4f}"
          f"   {np.max(np.abs(ex.V - im.V)):.1e}")

print(f"\nThe explicit step must be small (I = {m.I})")
h0 = cfl_step(m)
for f in (1, 3, 5):
    sol = hjb_explicit(m, h=f * h0)
    print(f"  h = {f} × {h0:.2e}: {'converged' if sol.converged else 'blew up'} after {sol.iterations} iterations")

print("\nThe implicit step can be large")
for h in (1.0, 10.0, 100.0, 1000.0):
    print(f"  h = {h:6.0f}: {hjb_implicit(m, h=h).iterations:3d} iterations")

ex, im = hjb_explicit(m), hjb_implicit(m)
i = np.argmin(np.abs(im.k - steady_state_capital(m)))
print(f"\nAt the grid point nearest k*: s = {im.s[i]:.1e}, c = {im.c[i]:.5f} = F(k*) - δk* = "
      f"{m.A * im.k[i]**m.alpha - m.delta * im.k[i]:.5f}")

plot_hjb_solution(ex, im, m).savefig(outdir / "hjb_solution.png")
plot_convergence([("explicit", ex.history), ("implicit", im.history)], xscale="log").savefig(outdir / "hjb_convergence.png")
plot_capital_paths(im, m).savefig(outdir / "hjb_capital_path.png")
print("\nwrote hjb_solution.png, hjb_convergence.png, hjb_capital_path.png to output/")
