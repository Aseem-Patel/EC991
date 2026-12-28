# EC991 Week 7, Part B: an MIT shock to the week 4 Aiyagari economy (lecture slides 49
# to 53). Solves the steady state, then the transition after a 1% rise in productivity
# at t = 1 that dies out at rate ρ_Z = 0.9, printing the distance at each iteration of
# the shooting algorithm (slides 56 to 59). Writes two graphs to output/:
#   mit_shock_irf.png          Z, K, r, w, Y, C           (slide 52)
#   mit_shock_inequality.png   Gini of wealth, constrained (slide 53)
# Run from the package folder:
#   python run/mit_shock.py          # dampening ω = 0.2
#   python run/mit_shock.py 0.5      # any other ω: try it, and watch it fail
from plotting import *

omega = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2

ss = solve_steady_state(Economy())
print(f"Steady state (week 4's economy): r = {ss.r:.6f}, w = {ss.w:.5f}, K = {ss.K:.5f}")

print(f"\nMIT shock: ε = 0.01 at t = 1, ρ_Z = 0.9, T = 300, ω = {omega}")
print("  iter   max |K^s - K^g|")


def show_step(n, d):
    if n <= 5 or n % 10 == 0:
        print(f"  {n:4d}   {d:.3e}")


tr = mit_shock(ss, omega=omega, callback=show_step, maxiter=500)
print(f"converged in {tr.iterations} iterations; last transition, K^s_T - K_T = {tr.end_gap:.1e}")

C_bar = np.sum(ss.c * ss.lam)
Y_bar = ss.K**ss.eco.alpha * ss.s.N ** (1 - ss.eco.alpha)
print("\nResponses (% from steady state; r in percentage points)")
print("     t        Z        K        r        w        Y        C")
for t in (1, 2, 3, 5, 10, 15, 20, 30, 50, 100):
    i = t - 1                                       # date t is index t - 1
    x = (pct(tr.Z[i], 1), pct(tr.K[i], ss.K), 100 * (tr.r[i] - ss.r), pct(tr.w[i], ss.w), pct(tr.Y[i], Y_bar), pct(tr.C[i], C_bar))
    print(f"  {t:4d}  " + "  ".join(f"{v:7.3f}" for v in x))
i = np.argmax(tr.K)
print(f"capital peaks at t = {i + 1}, {pct(tr.K[i], ss.K):.3f}% above the steady state")

plot_irf(tr).savefig(outdir / "mit_shock_irf.png")
plot_inequality(tr).savefig(outdir / "mit_shock_inequality.png")
print("\nwrote mit_shock_irf.png, mit_shock_inequality.png to output/")
