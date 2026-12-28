# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week7 make_reference.jl
# Each line of reference.txt is a name and its numbers, arrays column by column.
# Long paths, policies and distributions are thinned out.
using EC991Week7, LinearAlgebra, Random
BLAS.set_num_threads(1)

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))

    # Part A: Krusell and Smith
    eco = KSEconomy()
    s = ks_setup(eco)
    save("ks_PZ", s.PZ)
    save("ks_Py", s.Py)
    save("ks_joint", joint_transition(eco))
    save("ks_N", s.N)
    save("ks_K_ra", [s.K_ra])
    save("ks_Kgrid", s.Kgrid)
    save("ks_a", s.a)
    save("ks_a_dist", s.a_dist[1:10:end])
    # the aggregate shocks: the dates at which the state changes (Python counts from 0)
    zpath = simulate_Z(eco, s)
    save("ks_switches", [t - 1 for t in 2:length(zpath) if zpath[t] != zpath[t-1]])

    # the whole algorithm, with a shorter simulation than the default, to keep the tests quick
    short = solve_krusell_smith(KSEconomy(T_sim = 4_000, T_burn = 500))
    save("ks_short_theta", short.θ)
    save("ks_short_R2", short.R2)
    save("ks_short_sigma", short.σ)
    save("ks_short_history", short.history)
    save("ks_short_K", short.K[1:20:end])

    # the default economy, then one more pass of the algorithm from its converged rule
    θ_start = solve_krusell_smith(eco).θ
    save("ks_theta_start", θ_start)
    eq = solve_krusell_smith(eco; θ_start)
    save("ks_theta", eq.θ)
    save("ks_R2", eq.R2)
    save("ks_sigma", eq.σ)
    save("ks_history", eq.history)
    save("ks_K", eq.K[1:20:end])
    save("ks_c", eq.sol.c[1:7:end, :, :, :])
    save("ks_apol", eq.sol.apol[1:7:end, :, :, :])
    save("ks_lambda", eq.λ[1:10:end, :])
    save("ks_individual_rule", individual_rule(eq.sol, s, 1, 2, 38.0))
    fe = forecast_errors(eq)
    save("ks_forecast_errors", [fe.dynamic_mean, fe.dynamic_max, fe.horizon, fe.horizon_mean, fe.horizon_max])
    save("ks_business_cycle", values(business_cycle_stats(eq)))
    save("ks_wealth", values(wealth_stats(eq)))

    # Part B: the steady states and the transitions
    paths = (:Z, :K, :Ks, :r, :w, :Y, :C, :gini, :gini_low, :gini_high, :constrained)
    function save_transition(name, tr)
        foreach(f -> save("$(name)_$f", getfield(tr, f)[1:4:end]), paths)
        save("$(name)_history", tr.history)
        save("$(name)_end_gap", [tr.end_gap])
    end
    ss = solve_steady_state(Economy())
    ss_tax = solve_steady_state(Economy(τ = 0.2))
    for (name, x) in (("ss", ss), ("ss_tax", ss_tax))
        save(name, [x.r, x.w, x.K, x.Ea])
        save("$(name)_c", x.c[1:7:end, :])
        save("$(name)_apol", x.apol[1:7:end, :])
        save("$(name)_lambda", x.λ[1:7:end, :])
    end
    tr = mit_shock(ss)
    save_transition("mit", tr)
    save_transition("mit_large", mit_shock(ss; ε = 0.05, ρ_Z = 0.8))
    save_transition("tax", tax_reform(ss, ss_tax))

    # adding up impulse responses, with the innovations of the lab
    ε = 0.01 .* randn(Random.Xoshiro(7), 200)
    save("bkm_eps", ε)
    save("bkm_K", bkm_simulate(impulse_response(tr.K, ss.K, 0.01), ε))
end
