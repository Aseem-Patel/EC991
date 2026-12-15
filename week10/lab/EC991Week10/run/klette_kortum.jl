# EC991 Week 10, Part B: many product lines owned by firms (Klette and Kortum 2004).
# Solves the balanced growth path, checks the linear value function on a grid of sizes,
# follows firms one by one, and simulates a whole economy of product lines. Writes six
# graphs to this folder:
#   kk_lines.png      from one product line to many
#   kk_firms.png      the number of lines of a few entrants
#   kk_gibrat.png     mean and standard deviation of growth by size
#   kk_sizes.png      the firm-size distribution, three ways
#   kk_survival.png   survival and size of a cohort of entrants
#   kk_entry.png      innovation rates against the entry cost
# Run from the package folder:
#   julia --project=. run/klette_kortum.jl
using EC991Week10, Printf, Statistics
include("plotting.jl")

simulate_economy(0.05, 0.035, 1.25; J = 100, T = 10)     # compile once, so the timing is run time only

m = KletteKortum()
b = solve_bgp(m)
@printf("Klette-Kortum: L = %.0f, γ = %.2f, ρ = %.2f, ζ = %.0f, η = %.0f, ψ = %.0f\n", m.L, m.γ, m.ρ, m.ζ, m.η, m.ψ)
@printf("\nBalanced growth path\n  wage ω = %.4f, value of a line v = %.4f (both relative to output)\n", b.ω, b.v)
@printf("  incumbents z = %.4f, entrants z_e = %.4f, creative destruction x = %.4f\n", b.z, b.z_e, b.x)
@printf("  growth g = x log γ = %.2f%% per year; a line changes hands every %.1f years on average\n", 100 * b.g, 1 / b.x)
@printf("  labour: production %.2f, incumbents' research %.2f, entrants' research %.2f (sum %.2f)\n",
        b.labour.production, b.labour.incumbents, b.labour.entrants, sum(b.labour))
@printf("  Bellman residual %.1e; research over sales ζ ω z^η = %.4f at every size\n", bellman_residual(m, b),
        m.ζ * b.ω * b.z^m.η)

println("\nThe firm's Bellman equation on a grid of sizes n = 1, ..., 200")
fv = solve_firm_value(m, b.ω, b.x)
@printf("  %d iterations, largest residual %.1e\n", fv.iterations, fv.residual)
for n in (1, 2, 10, 100, 190, 200)
    @printf("  n = %3d: V_n / n = %.5f, z_n = %.5f\n", n, fv.V[n] / n, fv.z[n])
end
@printf("  v = ψ ω = %.5f, z = %.5f\n", b.v, b.z)

println("\nFirms one by one: growth over one year by size (100,000 firms each)")
println("    n   mean growth   formula   st. dev.   formula   exit rate   formula")
for n0 in (1, 2, 5, 10, 20)
    S = simulate_firms(b.z, b.x; n0, T = 1, firms = 100_000)[2, :]
    g = S ./ n0 .- 1
    @printf("  %3d     %7.4f   %7.4f    %6.4f    %6.4f     %6.4f    %6.4f\n", n0, mean(g),
            expected_size(1, 1; z = b.z, x = b.x) - 1, std(g), sqrt(size_variance(n0, 1; z = b.z, x = b.x)) / n0,
            mean(S .== 0), exit_probability(n0, 1; z = b.z, x = b.x))
end

println("\nA cohort of 100,000 entrants")
S = simulate_firms(b.z, b.x; n0 = 1, T = 50, firms = 100_000)
for a in (1, 5, 10, 20, 50)
    alive = S[a+1, :] .> 0
    @printf("  age %2d: alive %.3f (formula %.3f), lines per survivor %.2f (formula %.2f)\n", a, mean(alive),
            1 - exit_probability(1, a; z = b.z, x = b.x), mean(S[a+1, alive]),
            expected_size(1, a; z = b.z, x = b.x) / (1 - exit_probability(1, a; z = b.z, x = b.x)))
end

J, T = 50_000, 300
secs = @elapsed e = simulate_economy(m, b; J, T)
@printf("\nAn economy of %d product lines for %d years (%.2f seconds)\n", J, T, secs)
@printf("  growth of log Q: %.4f per year; formula g = %.4f\n", e.logQ[end] / T, b.g)
@printf("  firms per line: %.4f; formula (z_e/z) log(x/z_e) = %.4f\n", e.firms[end] / J, firm_mass(b.z, b.z_e))
@printf("  entry and exit per line and year, last 100 years: %.4f, %.4f; z_e = %.4f\n", mean(e.entry[201:end]) / J,
        mean(e.exit[201:end]) / J, b.z_e)
@printf("  share of innovations by incumbents: %.3f; z/x = %.3f\n", e.incumbent_share, b.z / b.x)
μ = stationary_sizes(b.z, b.z_e, b.x)
println("  share of firms with n lines:   n   simulated   closed form   linear system")
for (n, s, f) in zip(1:8, size_shares(e.lines, 8), firm_shares(b.z, b.z_e, 8))
    @printf("                                %2d      %.4f        %.4f          %.4f\n", n, s, f, μ[n] / sum(μ))
end
@printf("  the largest firm has %d lines\n", maximum(e.lines))

println("\nThe entry cost ψ")
println("     ψ        z      z_e        x    growth   firms per line")
for ψ in (1.0, 1.5, 2.0, 2.5)
    k = solve_bgp(KletteKortum(; ψ))
    @printf("  %4.1f   %.4f   %.4f   %.4f    %.2f%%      %.3f\n", ψ, k.z, k.z_e, k.x, 100 * k.g, firm_mass(k.z, k.z_e))
end

save_figure(plot_lines_to_growth(b.z, b.z_e, m.γ), "kk_lines.png")
save_figure(plot_firm_paths(b.z, b.x), "kk_firms.png")
save_figure(plot_gibrat(b.z, b.x), "kk_gibrat.png")
save_figure(plot_size_distribution(b.z, b.z_e, e.lines), "kk_sizes.png")
save_figure(plot_survival(b.z, b.x), "kk_survival.png")
save_figure(plot_entry_cost(m), "kk_entry.png")
println("\nwrote kk_lines.png, kk_firms.png, kk_gibrat.png, kk_sizes.png, kk_survival.png, kk_entry.png")
