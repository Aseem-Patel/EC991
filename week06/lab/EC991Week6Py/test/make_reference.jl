# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week6 make_reference.jl
# Each line of reference.txt is a name and its numbers, matrices column by column.
# Python counts from 0, so 1 is subtracted from every index.
using EC991Week6, LinearAlgebra
BLAS.set_num_threads(1)     # small matrices: threads only add overhead

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))

    # ---------------------------------------------------------------- the grids and the chain
    eco = Economy()
    save("economy", [getfield(eco, f) for f in fieldnames(Economy)])
    s = setup(eco)
    save("z", s.z); save("g", s.g); save("n", s.n)
    save("F_rows", s.F[1:20:end, :])                           # every 20th row

    # ---------------------------------------------------------------- the search over n, on a given h
    n = [0.0; exp.(range(0, 5; length = 60))]
    h = sin.(n ./ 7) .* 50 .- 0.01 .* (n .- 40) .^ 2
    for τ in (0.0, 0.3, 2.0), (name, search!) in (("exhaustive", best_employment!), ("fast", best_employment_fast!))
        V, pol = zeros(length(n)), zeros(Int, length(n))
        search!(V, pol, h, n, τ)
        save("$(name)$(τ)_V", V); save("$(name)$(τ)_pol", pol .- 1)
    end

    # ---------------------------------------------------------------- equilibria
    # the lab grid at three taxes, then other parameters on a coarser employment grid
    cases = [("tau0.0", Economy(τ = 0.0)), ("tau0.1", Economy()), ("tau1.0", Economy(τ = 1.0)),
             ("rho0.6", Economy(ρ = 0.6, n_n = 100)), ("c_e40", Economy(c_e = 40.0, n_n = 100)),
             ("n_z51", Economy(n_z = 51, τ = 0.5, n_n = 100))]
    for (name, eco) in cases
        eq = solve_equilibrium(eco)
        (; sol, s) = eq
        save("$(name)_history_p", first.(eq.history)); save("$(name)_history_Ve", last.(eq.history))
        save("$(name)_aggregates", values(aggregates(eq)))
        save("$(name)_misallocation", values(misallocation(eq)))
        sd = size_distribution(eq, [10, 20, 50, 100, 1000])
        save("$(name)_size", [sd.firms; sd.employment])
        r = inaction_region(sol, s)
        save("$(name)_nL", r.nL); save("$(name)_nH", r.nH)
        # every 10th productivity and every 10th employment
        some(x) = x[1:10:end, 1:10:end]
        save("$(name)_V", some(sol.V)); save("$(name)_EV", some(sol.EV))
        save("$(name)_pol", some(sol.pol) .- 1); save("$(name)_chi", some(sol.χ))
        save("$(name)_mu_z", sum(eq.μ; dims = 2)); save("$(name)_mu_n", sum(eq.μ; dims = 1)[1:5:end])
        save("$(name)_output", some(output_per_firm(sol, s, eco)))
    end
end
