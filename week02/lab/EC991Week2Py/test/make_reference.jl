# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week2 make_reference.jl
# Each line of reference.txt is a name and its numbers, matrices column by column.
using EC991Week2

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))

    hh = Household()
    a = asset_grid(hh; amax = 3.0, na = 300)
    sol = solve_vfi(hh, a)
    apath, cpath = simulate(sol, 2.5, 120)
    save("vfi_V", sol.V)
    save("vfi_pol", sol.pol .- 1)            # Python counts from 0
    save("vfi_cpol", sol.cpol)
    save("vfi_distances", sol.distances)
    save("vfi_apath", apath)
    save("vfi_euler", euler_residuals(cpath, hh))

    cake = Household(β = 0.95, R = 1.0, y = 0.0, ϕ = 0.0, γ = 1.0)
    fsol = solve_backward(cake, collect(range(0.0, 1.0; length = 100)), zeros(20))
    apath, cpath = simulate_finite(fsol, 1.0)
    save("cake_V", fsol.V)
    save("cake_cpath", cpath)
    save("cake_exact", cake_eating_path(1.0, 20, cake.β)[2])

    y = life_cycle_income(60)
    fsol = solve_backward(hh, asset_grid(hh; amax = 15.0, na = 600), y)
    apath, cpath = simulate_finite(fsol, 0.0)
    save("life_y", y)
    save("life_V1", fsol.V[:, 1])
    save("life_apath", apath)
    save("life_cpath", cpath)
end
