# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week5 make_reference.jl
# Each line of reference.txt is a name and its numbers, matrices column by column.
using EC991Week5, Random

# "Random" numbers that are the same in both languages: the k-th draw is the fractional
# part of 0.6180339887498949 k. They let the test compare the simulated panel firm by firm.
mutable struct GivenDraws <: AbstractRNG
    k::Int
end
function Random.rand(rng::GivenDraws, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}})
    rng.k += 1
    return mod(rng.k * 0.6180339887498949, 1.0)
end

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))

    # ---------------------------------------------------------------- the static economy
    z, τ, m = exp.(range(-1, 1; length = 9)), 0.4 .* sin.(1:9), collect(range(1.0, 2.0; length = 9))
    e, w = efficient_allocation(z, 5.0; η = 0.6, m), allocation_with_wedges(z, τ, 5.0; η = 0.6, m)
    save("efficient_allocation", [e.n; e.y; e.Y])
    save("allocation_with_wedges", [w.n; w.y; w.Y])
    save("tfp_misallocation", [aggregate_tfp(z; η = 0.6, m), misallocation(z, τ; η = 0.6, m)])
    save("planner_entry", values(planner_entry(10.0, 0.5; η = 0.6)))

    # ---------------------------------------------------------------- the grid and the chain
    ind = Industry()
    save("industry", [ind.η, ind.β, ind.c_e, ind.c_f, ind.D̄, ind.ρ, ind.σ, ind.logz_mean, ind.n_z, ind.m])
    s = setup(ind)
    save("z", s.z)
    save("F_rows", s.F[1:20:end, :])                           # every 20th row
    save("g", s.g)
    save("g_lognormal", setup(Industry(entrants = :lognormal, μ_g = 0.8)).g)

    # ---------------------------------------------------------------- the incumbent at p = 1.5
    dec = static_decisions(1.5, s.z; ind.η, ind.c_f)
    save("dec_n", dec.n); save("dec_y", dec.y); save("dec_pi", dec.π)
    for method in (:vfi, :howard, :policy_iteration)
        sol = solve_firm(dec.π, s.F, ind.β; method)
        save("$(method)_V", sol.V); save("$(method)_EV", sol.EV); save("$(method)_chi", sol.χ)
        save("$(method)_distances", sol.distances)
        (; z̃, k) = exit_threshold(sol, s.z)
        save("$(method)_threshold", [z̃, k - 1])               # Python counts from 0
        save("$(method)_lottery", exit_lottery(sol, s.z))
    end

    # ---------------------------------------------------------------- equilibria
    cases = [("baseline", Industry(), :vfi, :grid), ("howard", Industry(), :howard, :grid),
             ("policy_iteration", Industry(), :policy_iteration, :grid), ("lottery", Industry(), :vfi, :lottery),
             ("c_e60", Industry(c_e = 60.0), :vfi, :grid), ("c_f30", Industry(c_f = 30.0), :vfi, :grid),
             ("lognormal", Industry(entrants = :lognormal, μ_g = 0.8), :vfi, :grid),
             ("rho95", Industry(ρ = 0.95), :vfi, :lottery), ("n_z501", Industry(n_z = 501), :vfi, :lottery)]
    for (name, ind, method, exit) in cases
        eq = solve_equilibrium(ind; method, exit)
        save("eq_$(name)_stats", values(industry_stats(eq)))
        name == "baseline" || continue
        save("eq_history_p", first.(eq.history)); save("eq_history_Ve", last.(eq.history))
        save("eq_mu", eq.μ)
        F̂ = exit_transition(s.F, eq.χ)
        save("measure_iterate", stationary_measure(F̂, s.g; M = eq.M, method = :iterate))
        save("cohorts", cohorts(F̂, s.g, 40)[:, 1:10:end])
        sd = size_distribution(eq, [0, 10, 20, 50, 100, 500, Inf])
        save("size_firms", sd.firms); save("size_employment", sd.employment)
        ap = age_profile(eq, 20)
        save("age_survival", ap.survival); save("age_avg_size", ap.avg_size); save("age_exit_rate", ap.exit_rate)
    end

    # ---------------------------------------------------------------- the simulated panel
    # 200 firms for 3 years after 30 years of burn-in, in the lottery equilibrium, so that a
    # draw also decides the exits in the fractional cell
    panel = simulate_panel(solve_equilibrium(ind; exit = :lottery); T = 3, N = 200, burn_in = 30, rng = GivenDraws(0))
    save("panel_iz", panel.iz .- 1)
    for column in (:firm, :year, :z, :n, :y, :age, :exit)
        save("panel_$column", getfield(panel, column))
    end
end
