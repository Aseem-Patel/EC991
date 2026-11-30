using EC991Week8, Test, LinearAlgebra, SparseArrays
BLAS.set_num_threads(1)     # small matrices: threads only add overhead

# ---------------------------------------------------------------- Part A: sequence space
ss = solve_steady_state(Economy())

@testset "the household block reproduces the steady state" begin
    T = 50
    A = household_block(fill(1 + ss.r, T), fill(ss.w, T), ss)
    @test maximum(abs, A .- ss.Ea) < 1e-8
    @test maximum(abs, market_clearing(fill(ss.Ea, T), ones(T), ss)) < 1e-8
end

@testset "fake news = direct Jacobian" begin
    T = 40
    for input in (:r, :w)
        Jd = jacobian_direct(ss, T; input)
        Jf = jacobian_fake_news(ss, T; input)
        @test maximum(abs, Jd - Jf) < 1e-3 * maximum(abs, Jd)
        # A_1 is fixed by the initial distribution: no input moves it
        @test all(iszero, Jf[1, :])
    end
end

@testset "shooting, quasi-Newton and the linear response agree" begin
    T = 150
    Z = mit_shock_path(T)
    J = ssj_jacobians(ss, T)
    sh = solve_shooting(ss, Z)
    nw = solve_newton(ss, Z, J)
    dK = linear_irf(J, log.(Z))
    @test maximum(abs, sh.K - nw.K) < 1e-6
    @test nw.iterations < sh.iterations / 5
    # a 1% shock: the linear response is within 1% of the peak of the non-linear one
    @test maximum(abs, ss.Ea .+ dK - nw.K) < 0.01 * maximum(nw.K .- ss.Ea)
end

# ---------------------------------------------------------------- Part B: continuous time
m = Growth(I = 200)
k, Δk = capital_grid(m)

@testset "the upwind drift matrix" begin
    p = upwind(initial_guess(k, m), k, Δk, m)
    A = drift_matrix(p, Δk)
    # every row sums to zero, and A V is V' s under the upwind scheme
    @test maximum(abs, sum(A; dims = 2)) < 1e-12
    V = initial_guess(k, m)
    @test A * V ≈ p.dV .* p.s
end

@testset "explicit and implicit reach the same solution" begin
    ex = hjb_explicit(m)
    im = hjb_implicit(m)
    @test ex.converged && im.converged
    @test im.iterations < 20 < ex.iterations
    @test maximum(abs, ex.V - im.V) < 1e-4
    @test maximum(abs, ex.c - im.c) < 1e-4
    # saving changes sign once, at the steady state F'(k*) = ρ + δ
    k̄ = steady_state_capital(m)
    @test all(im.s[k .< 0.98k̄] .> 0) && all(im.s[k .> 1.02k̄] .< 0)
    # consumption rises with capital
    @test all(diff(im.c) .> 0)
end

@testset "the explicit step must be small" begin
    @test !hjb_explicit(m; h = 5 * cfl_step(m)).converged
end
