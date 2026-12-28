# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week3 make_reference.jl
# Each line of reference.txt is a name and its numbers, matrices column by column.
using EC991Week3

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))

    hh = Household()
    save("household", [hh.β, hh.γ, hh.ϕ, hh.r, hh.w, hh.R])
    a = asset_grid(300, 50.0)
    save("grid_growth", a)
    save("grid_equal", asset_grid(300, 50.0; spacing = :equal))

    for (name, ρ) in (("50", 0.5), ("90", 0.9), ("99", 0.99)), (method, f) in (("tauchen", tauchen), ("rouwenhorst", rouwenhorst))
        logy, P = f(5, ρ, 0.1)
        save("$(method)$(name)_logy", logy)
        save("$(method)$(name)_P", P)
        save("$(method)$(name)_moments", values(chain_moments(logy, P)))
    end
    u = normal_cdf.([sin(7.0t) * 2 for t in 1:200])           # given "shocks", the same in both languages
    save("chain_path", simulate_chain(tauchen(5, 0.9, 0.1)..., u)[2] .- 1)   # Python counts from 0

    logy, P = rouwenhorst(3, 0.9, 0.1)
    y = exp.(logy)
    sols = (grid = solve_vfi(hh, a, y, P),
            linear = solve_vfi(hh, a, y, P; step = bellman_step_interp!, interp = :linear),
            cubic = solve_vfi(hh, a, y, P; step = bellman_step_interp!, interp = :cubic),
            golden = solve_vfi(hh, a, y, P; step = bellman_step_interp!, routine = :golden))
    for (name, sol) in pairs(sols)
        save("$(name)_V", sol.V)
        save("$(name)_apol", sol.apol)
        save("$(name)_distances", sol.distances)
    end
    save("grid_pol", sols.grid.pol .- 1)
    g = compare_policies(sols.linear, sols.grid)
    save("policy_gap", [g.gap, g.a, g.j - 1])

    f(x) = log(x) - x
    save("golden_section", golden_section(f, 0.1, 5.0))
    save("brent", brent(f, 0.1, 5.0))
    spl = CubicSpline(a, sols.grid.V[:, 1])
    save("spline", spl.(range(0, 6; length = 100)))
end
