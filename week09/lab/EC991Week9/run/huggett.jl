# EC991 Week 9, Part B: the Huggett model in continuous time. Solves the household's HJB
# equation, the stationary distribution from A'g = 0 and the equilibrium interest rate,
# checks the distribution against simulated households, and shows how the answer moves
# with the grid. Writes five graphs to this folder:
#   huggett_policies.png      consumption and saving in both income states
#   huggett_density.png       the stationary density against simulated households
#   huggett_supply.png        asset supply S(r) and the equilibrium r*
#   huggett_kf_path.png       the density moved forward in time to the stationary one
#   huggett_convergence.png   the HJB residual at each iteration
# Run from the package folder:
#   julia --project=. run/huggett.jl
using EC991Week9, Printf, LinearAlgebra, Statistics
include("plotting.jl")

solve_equilibrium(Huggett(I = 100))     # compile once, so the timings are run time only

m = Huggett()
@printf("Huggett: γ = %.0f, ρ = %.2f, y = %s, λ = %s, ϕ = %.2f; %d wealth points on [-ϕ, %.1f]\n",
        m.γ, m.ρ, m.y, m.λ, m.ϕ, m.I, m.amax)

println("\nOne household problem at r = 0.03, implicit method, h = 1000")
sol = solve_hjb(m, 0.03)
@printf("  %d iterations, largest |residual| %.1e; saving at -ϕ: %.1e (low), %.3f (high)\n", sol.iterations,
        sol.history[end], sol.s[1, 1], sol.s[1, 2])
@printf("  rows of A sum to %.1e at most\n", maximum(abs, sum(sol.A; dims = 2)))

println("\nAsset supply S(r): bonds households want to hold")
rs = [0.0, 0.01, 0.02, 0.025, 0.03, 0.035, 0.0375, 0.04, 0.0425, 0.045, 0.0465, 0.048]
Ss = Float64[]
for r in rs
    s = solve_hjb(m, r)
    push!(Ss, asset_supply(s, stationary_density(s)))
    @printf("  r = %.3f: S = %8.4f\n", r, Ss[end])
end

t = @elapsed eq = solve_equilibrium(m)
@printf("\nEquilibrium by bisection: r* = %.5f, S(r*) = %.1e, %d steps, %.2f seconds\n", eq.r, eq.S,
        length(eq.history), t)
g = eq.g
@printf("  share with low income %.3f (λ2/(λ1+λ2) = %.3f); share at the borrowing limit %.4f\n",
        eq.sol.Δa * sum(g[:, 1]), m.λ[2] / sum(m.λ), eq.sol.Δa * sum(g[1, :]))

println("\nThe density from A'g = 0 against 20,000 simulated households (T = 200, Δt = 0.01)")
a_sim, j_sim = simulate_households(eq.sol, m; N = 20_000, T = 200.0, Δt = 0.01)
cdf = cumsum(eq.sol.Δa .* (g[:, 1] .+ g[:, 2]))
@printf("  mean wealth: simulated %.4f, A'g = 0 %.4f\n", mean(a_sim), eq.S)
for q in (0.1, 0.25, 0.5, 0.75, 0.9)
    @printf("  %2.0f%% quantile: simulated %7.4f, A'g = 0 %7.4f\n", 100q, quantile(a_sim, q),
            eq.sol.a[findfirst(>=(q), cdf)])
end

println("\nThe answer moves with the grid (first-order upwind scheme)")
for I in (250, 500, 1000, 2000, 4000)
    mI = Huggett(; I)
    secs = @elapsed e = solve_equilibrium(mI)
    @printf("  I = %4d, Δa = %.5f: r* = %.5f, mass at -ϕ %.4f, %.2f seconds\n", I, e.sol.Δa, e.r,
            e.sol.Δa * sum(e.g[1, :]), secs)
end

# the distribution moved forward in time from wealth spread evenly on [0.2, 0.3]
Δt = 0.5
g0 = zeros(size(g))
g0[0.2 .<= eq.sol.a .<= 0.3, :] .= 1.0
g0 ./= eq.sol.Δa * sum(g0)
path = kf_path(eq.sol, g0; Δt, steps = 400)
@printf("\nForward equation from wealth in [0.2, 0.3]: after t = 200, max |g - stationary| = %.1e, mass %.6f\n",
        maximum(abs, path[end] - g), eq.sol.Δa * sum(path[end]))

save_figure(plot_policies(eq.sol), "huggett_policies.png")
save_figure(plot_density(eq.sol, g, a_sim, j_sim), "huggett_density.png")
save_figure(plot_asset_supply(rs, Ss, eq, m.ρ), "huggett_supply.png")
save_figure(plot_kf_path(eq.sol, path, Δt, g), "huggett_kf_path.png")
save_figure(plot_convergence([("h = 1000", solve_hjb(m, eq.r).history), ("h = 10", solve_hjb(m, eq.r; h = 10.0).history)]),
        "huggett_convergence.png")
println("\nwrote huggett_policies.png, huggett_density.png, huggett_supply.png, huggett_kf_path.png, huggett_convergence.png")
