# EC991 Week 7, Part B: from one shock to many (lecture slides 63 to 69). Solves the
# MIT shock for three sizes of innovation and compares their impulse responses per
# unit of shock (are they linear?), then simulates 200 years of capital and output by
# adding up impulse responses (Boppart, Krusell and Mitman, 2018). Writes
# bkm_simulation.png to output/.
# Run from the package folder:
#   python run/bkm_simulation.py
from plotting import *

ss = solve_steady_state(Economy())
Y_bar = ss.K**ss.eco.alpha * ss.s.N ** (1 - ss.eco.alpha)

# 1 to 3: the impulse response per unit of innovation, for three innovations
sizes = (0.01, -0.01, 0.05)
h_K, h_Y = {}, {}
for eps in sizes:
    tr = mit_shock(ss, eps=eps)
    h_K[eps], h_Y[eps] = impulse_response(tr.K, ss.K, eps), impulse_response(tr.Y, Y_bar, eps)
    print(f"ε = {eps:+.2f}: solved in {tr.iterations} iterations")
print("\nIs the response linear? Capital's response per unit of shock, relative to the steady state:")
print("  horizon s   ε = +0.01   ε = -0.01   ε = +0.05")
for s in (1, 5, 10, 20, 50):
    print(f"  {s:6d}     " + "   ".join(f"{h_K[eps][s] / ss.K:9.4f}" for eps in sizes))


def gap(x, y):
    return np.max(np.abs(x - y)) / np.max(np.abs(x))


print(f"largest gap from ε = +0.01, as a share of the peak response: {100 * gap(h_K[0.01], h_K[-0.01]):.2f}% (ε = -0.01), "
      f"{100 * gap(h_K[0.01], h_K[0.05]):.2f}% (ε = +0.05)")

# 4: draw innovations and add up their effects
sigma_eps, years = 0.01, 200
eps = sigma_eps * np.random.default_rng(7).standard_normal(years)
K = 100 * bkm_simulate(h_K[0.01], eps) / ss.K
Y = 100 * bkm_simulate(h_Y[0.01], eps) / Y_bar
print(f"\n{years} years with σ_ε = {sigma_eps:.2f}: s.d. of K {np.std(K, ddof=1):.2f}%, of Y {np.std(Y, ddof=1):.2f}%")

plot_bkm(K, Y).savefig(outdir / "bkm_simulation.png")
print("wrote bkm_simulation.png to output/")
