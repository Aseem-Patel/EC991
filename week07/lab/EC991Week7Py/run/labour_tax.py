# EC991 Week 7, Part B: the transition after a labour tax reform (lecture slides 54 and
# 55). The economy is in its steady state with τ = 0; at t = 1 the tax rises to 0.2 for
# ever, and the revenue goes back to households as a lump sum. Solves both steady
# states and the transition between them, and writes labour_tax.png to output/.
# Run from the package folder:
#   python run/labour_tax.py          # τ = 0.2
#   python run/labour_tax.py 0.4      # any other new tax rate
from plotting import *

tau1 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
ss0 = solve_steady_state(Economy(tau=0.0))
ss1 = solve_steady_state(Economy(tau=tau1))
print(f"Steady states             τ = 0      τ = {tau1}")
print(f"  interest rate r       {ss0.r:8.5f}   {ss1.r:8.5f}")
print(f"  wage w                {ss0.w:8.5f}   {ss1.w:8.5f}")
print(f"  capital K             {ss0.K:8.5f}   {ss1.K:8.5f}   ({pct(ss1.K, ss0.K):+.2f}%)")

print("\nTransition, T = 300, ω = 0.2")
print("  iter   max |K^s - K^g|")


def show_step(n, d):
    if n <= 5 or n % 10 == 0:
        print(f"  {n:4d}   {d:.3e}")


tr = tax_reform(ss0, ss1, callback=show_step)
print(f"converged in {tr.iterations} iterations; last transition, K^s_T - K_T = {tr.end_gap:.1e}")

# how long does the economy take? the date by which K has covered half, and 90%, of the way
gap = (tr.K - ss0.K) / (ss1.K - ss0.K)
print(f"K covers half of the way by t = {np.argmax(gap >= 0.5) + 1} and 90% by t = {np.argmax(gap >= 0.9) + 1}")

plot_tax(tr).savefig(outdir / "labour_tax.png")
print("\nwrote labour_tax.png to output/")
