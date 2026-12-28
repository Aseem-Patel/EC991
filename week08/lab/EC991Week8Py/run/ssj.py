# EC991 Week 8, Part A: the sequence-space Jacobian on week 7's Aiyagari economy.
# Builds the household Jacobians directly and by the fake news algorithm and compares
# them; then solves week 7's MIT shock three ways (shooting, the linear response,
# quasi-Newton) and times each. Writes three graphs to output/:
#   ssj_jacobian.png      columns of J^{A,r}
#   ssj_transition.png    the MIT shock, three ways
#   ssj_nonlinear.png     linear against non-linear for larger shocks
# Run from the package folder:
#   python run/ssj.py          # T = 300; the direct Jacobian takes a while
#   python run/ssj.py 100      # any other horizon T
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


T = int(sys.argv[1]) if len(sys.argv) > 1 else 300

ss = solve_steady_state(Economy())
print(f"Steady state (week 7's economy): r = {ss.r:.6f}, w = {ss.w:.5f}, K = {ss.K:.5f}")

# compile everything once on a short horizon, so the timings below are run time only
Z = mit_shock_path(10)
J = ssj_jacobians(ss, 10, method="direct")
ssj_jacobians(ss, 10), linear_irf(J, np.log(Z)), solve_newton(ss, Z, J), solve_shooting(ss, Z)

print(f"\nThe household Jacobian J^{{A,r}}, T = {T}")
J_direct, t_direct = timed(jacobian_direct, ss, T, input="r")
J_fake, t_fake = timed(jacobian_fake_news, ss, T, input="r")
print(f"  direct (T runs of the household block): {t_direct:8.3f} s")
print(f"  fake news (one backward pass):          {t_fake:8.3f} s")
print(f"  largest difference {np.max(np.abs(J_direct - J_fake)):.1e}, largest entry {np.max(np.abs(J_fake)):.1f}")

print("\nThe MIT shock: ε = 0.01, ρ_Z = 0.9")
Z = mit_shock_path(T)
J, t_jac = timed(ssj_jacobians, ss, T)
dK, t_lin = timed(linear_irf, J, np.log(Z))       # first order: dZ_t = log Z_t
nw, t_newton = timed(solve_newton, ss, Z, J)
sh, t_shoot = timed(solve_shooting, ss, Z)
print("  method                       iterations    seconds")
print(f"  shooting (week 7, ω = 0.2)   {sh.iterations:10d}   {t_shoot:8.3f}")
print(f"  Jacobians H_K and H_Z                 -   {t_jac:8.3f}")
print(f"  linear response                       -   {t_lin:8.3f}")
print(f"  quasi-Newton                 {nw.iterations:10d}   {t_newton:8.3f}")
print(f"  quasi-Newton - shooting: {np.max(np.abs(nw.K - sh.K)):.1e};  "
      f"linear - quasi-Newton: {np.max(np.abs(ss.Ea + dK - nw.K)):.1e} (peak response {np.max(nw.K - ss.Ea):.1e})")

print("\nLarger shocks: the same Jacobian, no new computation")
shocks = []
for eps in (0.01, 0.05, 0.10):
    Z_eps = mit_shock_path(T, eps=eps)
    nw_eps = solve_newton(ss, Z_eps, J)
    dK_eps = linear_irf(J, np.log(Z_eps))
    error = 100 * np.max(np.abs(ss.Ea + dK_eps - nw_eps.K)) / np.max(nw_eps.K - ss.Ea)
    print(f"  ε = {eps:.2f}: quasi-Newton in {nw_eps.iterations} iterations; linear error {error:.1f}% of the peak")
    shocks.append((eps, nw_eps.K))

plot_jacobian_columns(J_fake).savefig(outdir / "ssj_jacobian.png")
plot_transitions(ss, Z, sh.K, nw.K, dK).savefig(outdir / "ssj_transition.png")
plot_linear_vs_nonlinear(ss, shocks, linear_irf(J, np.log(Z)) / 0.01).savefig(outdir / "ssj_nonlinear.png")
print("\nwrote ssj_jacobian.png, ssj_transition.png, ssj_nonlinear.png to output/")
