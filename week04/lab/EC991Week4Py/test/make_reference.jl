# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week4 make_reference.jl
# Each line of reference.txt is a name and its numbers, matrices column by column.
# Policies and distributions are stored at every 7th asset point.
using EC991Week4

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))
    thin(X) = X[1:7:end, :]

    econ = Economy()
    s = setup(econ)
    save("economy", [getfield(econ, f) for f in fieldnames(Economy)])
    save("setup_y", s.y)
    save("setup_P", s.P)
    save("setup_pi", s.π)
    save("setup_N", [s.N])
    save("setup_a", s.a)
    save("dense_a_dist", setup(dense_economy()).a_dist[1:50:end])
    save("negative_r_guess", thin(initial_guess(Household(r = -0.04), s.a, s.y)))

    # one household solve by every method, and what follows from it
    hh = Household(r = 0.0377)
    for method in (:vfi_grid, :vfi_fast, :vfi_interp, :vfi_interp_howard, :egm)
        sol = solve_household(hh, s; method)
        save("$(method)_apol", thin(sol.apol))
        save("$(method)_distances", sol.distances)
        sol.V === nothing || save("$(method)_V", thin(sol.V))
        sol.pol === nothing || save("$(method)_pol", thin(sol.pol) .- 1)       # Python counts from 0
        save("$(method)_absorbing", absorbing_states(sol) .- 1)
        e = euler_errors(sol, hh, s.P)
        save("$(method)_euler", [e.max_log10, e.mean_log10, length(e.errors)])
        dist = stationary_distribution(policy_on_grid(sol, s.a_dist), s.a_dist, s.P)
        save("$(method)_lambda", thin(dist.λ))
        save("$(method)_lambda_iterations", [dist.iterations, dist.converged])
    end
    cubic = solve_vfi(hh, s.a, s.y, s.P; step = bellman_step_interp!, interp = :cubic, n_H = 50, howard_from = 0.01)
    save("cubic_howard_V", thin(cubic.V))
    save("cubic_howard_apol", thin(cubic.apol))
    save("cubic_howard_distances", cubic.distances)

    sol = solve_household(hh, s; method = :egm)
    g = compare_policies(sol, solve_household(hh, s; method = :vfi_grid); a_hi = 50.0)
    save("policy_gap", [g.gap, g.a, g.j - 1])
    save("mpc", thin(mpc(sol, hh)))
    λ = stationary_distribution(policy_on_grid(sol, s.a_dist), s.a_dist, s.P).λ
    save("joint_table", joint_table(λ, s.a_dist, [0.0, 1.0, 5.0, 10.0, 20.0, 40.0, Inf]))
    d = conditional_density(λ, s.a_dist, 1)
    save("density", d.density[1:7:end])
    save("density_at_limit", [d.at_limit])

    # a small Q, written out
    a5 = [0.0, 1.0, 2.0, 3.0, 4.0]
    save("Q", build_Q([0.8 * x + 0.1 * j for x in a5, j in 1:3], a5, rouwenhorst(3, 0.9, 0.1)[2]))

    # the equilibrium, by the three methods that are quick
    for method in (:egm, :vfi_fast, :vfi_interp_howard)
        eq = solve_equilibrium(econ; method)
        save("eq_$(method)_history_r", first.(eq.history))
        save("eq_$(method)_history_Phi", last.(eq.history))
        save("eq_$(method)_stats", values(model_stats(eq)))
    end
    # the grid behind the lecture's figures: the distribution lives on its own, finer grid
    save("eq_dense_stats", values(model_stats(solve_equilibrium(dense_economy()))))
end
