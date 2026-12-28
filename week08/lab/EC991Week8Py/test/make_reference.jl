# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week8 make_reference.jl
# Each line of reference.txt is a name and its numbers, matrices column by column.
# Large matrices are saved at every 10th asset point, or at every 10th date.
using EC991Week8, LinearAlgebra
BLAS.set_num_threads(1)

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))

    # Part A
    ss = solve_steady_state(Economy())
    save("ss_prices", [ss.r, ss.w, ss.K, ss.Ea])
    save("ss_setup", [ss.s.y; ss.s.π; ss.s.N; ss.s.a])
    save("ss_c", ss.c[1:10:end, :])
    save("ss_apol", ss.apol[1:10:end, :])
    save("ss_distribution", ss.λ[1:10:end, :])

    T = 300
    Z = mit_shock_path(T)
    R, w = price_paths(fill(ss.K, T), Z, ss)
    save("price_paths", [R[1:10:end]; w[1:10:end]])
    pol = household_backward(R, w, ss)
    A, λ = household_forward(pol.apol, ss)
    save("block_apol", pol.apol[1:10:end, :, 1])
    save("block_A", A)
    save("block_distribution", λ[1:10:end, :, end])

    save("direct_r", jacobian_direct(ss, 30; input = :r)[:, 1:5:end])
    save("direct_w", jacobian_direct(ss, 30; input = :w)[:, 1:5:end])
    J = ssj_jacobians(ss, T)
    for name in (:JAr, :JAw, :HK, :HZ)
        save("ssj_$name", getfield(J, name)[1:10:end, 1:20:end])
    end
    save("irf", linear_irf(J, log.(Z)))
    sh, nw = solve_shooting(ss, Z), solve_newton(ss, Z, J)
    save("shooting_K", sh.K)
    save("shooting_history", sh.history)
    save("newton_K", nw.K)
    save("newton_history", nw.history)
    big = solve_newton(ss, mit_shock_path(T; ε = 0.1, ρ_Z = 0.95), J)
    save("newton_big_K", big.K)
    save("newton_big_iterations", big.iterations)

    # Part B
    m = Growth(I = 500)
    k, Δk = capital_grid(m)
    V = initial_guess(k, m)
    p = upwind(V, k, Δk, m)
    save("growth_k", [steady_state_capital(m); Δk; k[1:10:end]])
    save("growth_guess", V[1:10:end])
    save("upwind", [p.c p.s p.dV p.iF p.iB][1:10:end, :])
    A = drift_matrix(p, Δk)
    save("drift_matrix", [diag(A, -1)[1:10:end]; diag(A)[1:10:end]; diag(A, 1)[1:10:end]])
    save("cfl_step", cfl_step(m))
    ex, im = hjb_explicit(m), hjb_implicit(m)
    for (name, sol) in (("explicit", ex), ("implicit", im))
        save("$(name)_V", sol.V[1:10:end])
        save("$(name)_c", sol.c[1:10:end])
        save("$(name)_s", sol.s[1:10:end])
        save("$(name)_history", sol.history[1:max(1, length(sol.history) ÷ 100):end])
        save("$(name)_iterations", sol.iterations)
    end
    save("implicit_steps", [hjb_implicit(m; h).iterations for h in (1.0, 10.0, 100.0)])
    save("explicit_steps", hjb_explicit(m; h = 3 * cfl_step(m)).iterations)
    save("capital_path", [capital_path(im, 0.25 * k[end] / 2)[2][1:20:end]; capital_path(im, 0.875 * k[end])[2][1:20:end]])
end
