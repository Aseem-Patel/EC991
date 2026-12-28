# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week9 make_reference.jl
# Each line of reference.txt is a name and its numbers, matrices column by column.
# Large matrices are saved at every 10th wealth point.
using EC991Week9, LinearAlgebra, Statistics

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))

    # Part A without shocks (σ = 0): the drift alone, the same in both languages
    save("dates", simulate(brownian_motion(), 0.0; T = 4.0, Δt = 0.05)[1])
    save("bm_drift", simulate(brownian_motion(μ = 0.3, σ = 0.0), 1.0; T = 4.0, Δt = 0.05)[2])
    save("ou_drift", simulate(ornstein_uhlenbeck(θ = 0.5, x̄ = 1.0, σ = 0.0), 3.0; T = 4.0, Δt = 0.05)[2])
    save("gbm_drift", simulate(geometric_brownian_motion(μ = 0.05, σ = 0.0), 1.0; T = 4.0, Δt = 0.05)[2])
    save("ou_exact_drift", simulate_ou_exact(3.0; θ = 0.5, x̄ = 1.0, σ = 0.0, T = 4.0, Δt = 0.05)[2])
    ts = 0:0.5:10
    save("ou_mean", ou_mean.(3.0, ts; θ = 0.5, x̄ = 1.0))
    save("ou_variance", ou_variance.(ts; θ = 0.5, σ = 2.0))

    # Part A with shocks: the mean and the variance across 20,000 paths at the last date
    paths = 20_000
    moments(X) = [mean(X[end, :]), var(X[end, :])]
    save("bm_moments", moments(simulate(brownian_motion(μ = 0.1, σ = 2.0), 0.0; T = 4.0, paths)[2]))
    save("ou_moments", moments(simulate(ornstein_uhlenbeck(θ = 0.5), 3.0; T = 4.0, Δt = 0.5, paths)[2]))
    save("gbm_moments", moments(log.(simulate(geometric_brownian_motion(), 1.0; T = 4.0, paths)[2])))
    save("ou_exact_moments", moments(simulate_ou_exact(3.0; θ = 0.5, T = 4.0, Δt = 0.5, paths)[2]))
    save("poisson_moments", moments(poisson_count(0.5; T = 10.0, paths)[2]))

    # Part B: one household problem
    m = Huggett()
    a, Δa = asset_grid(m)
    save("grid", [Δa; a[1:10:end]])
    V = initial_guess(a, 0.03, m)
    p = upwind(V, a, Δa, 0.03, m)
    save("guess", V[1:10:end, :])
    save("upwind", [p.c p.s p.dV p.iF p.iB][1:10:end, :])
    sol = solve_hjb(m, 0.03)
    save("hjb_V", sol.V[1:10:end, :])
    save("hjb_c", sol.c[1:10:end, :])
    save("hjb_s", sol.s[1:10:end, :])
    save("hjb_history", sol.history)
    for k in (-m.I, -1, 0, 1, m.I)
        save("hjb_A$k", diag(sol.A, k)[1:10:end])
    end
    save("hjb_steps", [solve_hjb(m, 0.03; h).iterations for h in (10.0, 100.0, 1e5)])
    g = stationary_density(sol)
    save("density", g[1:10:end, :])
    save("supply", asset_supply(sol, g))

    # the equilibrium, and the density moved forward in time
    eq = solve_equilibrium(m)
    save("equilibrium", [eq.r, eq.S, length(eq.history)])
    save("bisection_r", first.(eq.history))
    save("bisection_S", last.(eq.history))
    save("equilibrium_V", eq.sol.V[1:10:end, :])
    save("equilibrium_g", eq.g[1:10:end, :])
    save("equilibrium_grids", [solve_equilibrium(Huggett(; I)).r for I in (250, 500, 2000)])
    save("equilibrium_other", solve_equilibrium(Huggett(γ = 3.0, λ = (0.8, 1.6), ϕ = 0.3, I = 500)).r)
    g0 = zeros(size(eq.g))
    g0[0.2 .<= a .<= 0.3, :] .= 1.0
    g0 ./= Δa * sum(g0)
    path = kf_path(eq.sol, g0; Δt = 0.5, steps = 100)
    save("kf_path_5", path[6][1:10:end, :])
    save("kf_path_100", path[101][1:10:end, :])
    a_sim, j_sim = simulate_households(eq.sol, m; N = 20_000, T = 200.0, Δt = 0.05)
    save("households", [mean(a_sim), mean(j_sim .== 1), mean(a_sim .== -m.ϕ)])
    save("households_quantiles", quantile(a_sim, [0.1, 0.25, 0.5, 0.75, 0.9]))

    # income that follows a diffusion
    md = IncomeDiffusion()
    Λ = income_generator(md)
    save("income_generator", [diag(Λ, -1); diag(Λ); diag(Λ, 1)])
    save("income_density", income_density(md))
    sol = solve_hjb(md, 0.04)
    g = stationary_density(sol)
    save("diffusion_V", sol.V[1:10:end, :])
    save("diffusion_s", sol.s[1:10:end, :])
    save("diffusion_history", sol.history)
    save("diffusion_g", g[1:10:end, :])
end
