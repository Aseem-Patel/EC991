# EC991 Week 10, Part B: many product lines owned by firms (Klette and Kortum 2004).
# Solves the balanced growth path, checks the linear value function on a grid of sizes,
# follows firms one by one, and simulates a whole economy of product lines. Writes six
# graphs to output/:
#   kk_lines.png      from one product line to many
#   kk_firms.png      the number of lines of a few entrants
#   kk_gibrat.png     mean and standard deviation of growth by size
#   kk_sizes.png      the firm-size distribution, three ways
#   kk_survival.png   survival and size of a cohort of entrants
#   kk_entry.png      innovation rates against the entry cost
# Run from the package folder:  python run/klette_kortum.py
from time import perf_counter

import matplotlib

matplotlib.use("Agg")             # draw without opening a window
from plotting import *

simulate_economy(0.05, 0.035, 1.25, J=100, T=10)         # compile once, so the timing is run time only

m = KletteKortum()
b = solve_bgp(m)
print(f"Klette-Kortum: L = {m.L:.0f}, γ = {m.gamma:.2f}, ρ = {m.rho:.2f}, ζ = {m.zeta:.0f}, η = {m.eta:.0f}, ψ = {m.psi:.0f}")
print(f"\nBalanced growth path\n  wage ω = {b.omega:.4f}, value of a line v = {b.v:.4f} (both relative to output)")
print(f"  incumbents z = {b.z:.4f}, entrants z_e = {b.z_e:.4f}, creative destruction x = {b.x:.4f}")
print(f"  growth g = x log γ = {100 * b.g:.2f}% per year; a line changes hands every {1 / b.x:.1f} years on average")
print(f"  labour: production {b.labour.production:.2f}, incumbents' research {b.labour.incumbents:.2f}, "
      f"entrants' research {b.labour.entrants:.2f} (sum {sum(b.labour):.2f})")
print(f"  Bellman residual {bellman_residual(m, b):.1e}; "
      f"research over sales ζ ω z^η = {m.zeta * b.omega * b.z**m.eta:.4f} at every size")

print("\nThe firm's Bellman equation on a grid of sizes n = 1, ..., 200")
fv = solve_firm_value(m, b.omega, b.x)
print(f"  {fv.iterations} iterations, largest residual {fv.residual:.1e}")
for n in (1, 2, 10, 100, 190, 200):
    print(f"  n = {n:3d}: V_n / n = {fv.V[n - 1] / n:.5f}, z_n = {fv.z[n - 1]:.5f}")
print(f"  v = ψ ω = {b.v:.5f}, z = {b.z:.5f}")

print("\nFirms one by one: growth over one year by size (100,000 firms each)")
print("    n   mean growth   formula   st. dev.   formula   exit rate   formula")
for n0 in (1, 2, 5, 10, 20):
    S = simulate_firms(b.z, b.x, n0=n0, T=1, firms=100_000)[1]
    g = S / n0 - 1
    print(f"  {n0:3d}     {g.mean():7.4f}   {expected_size(1, 1, z=b.z, x=b.x) - 1:7.4f}    {g.std(ddof=1):6.4f}    "
          f"{np.sqrt(size_variance(n0, 1, z=b.z, x=b.x)) / n0:6.4f}     {np.mean(S == 0):6.4f}    "
          f"{exit_probability(n0, 1, z=b.z, x=b.x):6.4f}")

print("\nA cohort of 100,000 entrants")
S = simulate_firms(b.z, b.x, n0=1, T=50, firms=100_000)
for a in (1, 5, 10, 20, 50):
    alive = S[a] > 0
    surv = 1 - exit_probability(1, a, z=b.z, x=b.x)
    print(f"  age {a:2d}: alive {alive.mean():.3f} (formula {surv:.3f}), lines per survivor {S[a, alive].mean():.2f} "
          f"(formula {expected_size(1, a, z=b.z, x=b.x) / surv:.2f})")

J, T = 50_000, 300
start = perf_counter()
e = simulate_economy(m, b, J=J, T=T)
print(f"\nAn economy of {J} product lines for {T} years ({perf_counter() - start:.2f} seconds)")
print(f"  growth of log Q: {e.logQ[-1] / T:.4f} per year; formula g = {b.g:.4f}")
print(f"  firms per line: {e.firms[-1] / J:.4f}; formula (z_e/z) log(x/z_e) = {firm_mass(b.z, b.z_e):.4f}")
print(f"  entry and exit per line and year, last 100 years: {e.entry[200:].mean() / J:.4f}, {e.exit[200:].mean() / J:.4f}; "
      f"z_e = {b.z_e:.4f}")
print(f"  share of innovations by incumbents: {e.incumbent_share:.3f}; z/x = {b.z / b.x:.3f}")
mu = stationary_sizes(b.z, b.z_e, b.x)
print("  share of firms with n lines:   n   simulated   closed form   linear system")
for n, s, f in zip(range(1, 9), size_shares(e.lines, 8), firm_shares(b.z, b.z_e, 8)):
    print(f"                                {n:2d}      {s:.4f}        {f:.4f}          {mu[n - 1] / mu.sum():.4f}")
print(f"  the largest firm has {e.lines.max()} lines")

print("\nThe entry cost ψ")
print("     ψ        z      z_e        x    growth   firms per line")
for psi in (1.0, 1.5, 2.0, 2.5):
    k = solve_bgp(KletteKortum(psi=psi))
    print(f"  {psi:4.1f}   {k.z:.4f}   {k.z_e:.4f}   {k.x:.4f}    {100 * k.g:.2f}%      {firm_mass(k.z, k.z_e):.3f}")

save_figure(plot_lines_to_growth(b.z, b.z_e, m.gamma), "kk_lines.png")
save_figure(plot_firm_paths(b.z, b.x), "kk_firms.png")
save_figure(plot_gibrat(b.z, b.x), "kk_gibrat.png")
save_figure(plot_size_distribution(b.z, b.z_e, e.lines), "kk_sizes.png")
save_figure(plot_survival(b.z, b.x), "kk_survival.png")
save_figure(plot_entry_cost(m), "kk_entry.png")
print("\nwrote kk_lines.png, kk_firms.png, kk_gibrat.png, kk_sizes.png, kk_survival.png, kk_entry.png to output/")
