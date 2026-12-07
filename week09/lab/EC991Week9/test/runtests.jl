using EC991Week9, Test, LinearAlgebra, SparseArrays, Statistics

# ---------------------------------------------------------------- Part A: diffusions
@testset "simulated moments match the formulas" begin
    paths = 20_000
    _, W = simulate(brownian_motion(), 0.0; T = 2.0, Δt = 0.01, paths)
    @test abs(mean(W[end, :])) < 0.05
    @test abs(var(W[end, :]) - 2.0) < 0.1                              # Var W(t) = t

    θ, σ, x0 = 0.5, 1.0, 3.0
    _, X = simulate(ornstein_uhlenbeck(; θ, σ), x0; T = 5.0, Δt = 0.01, paths)
    @test abs(mean(X[end, :]) - ou_mean(x0, 5.0; θ)) < 0.05
    @test abs(var(X[end, :]) - ou_variance(5.0; θ, σ)) < 0.05
    @test ou_variance(1e6; θ, σ) ≈ σ^2 / (2θ)                          # the stationary variance

    # the exact step has no error from a coarse period; Euler-Maruyama does
    _, Xx = simulate_ou_exact(x0; θ, σ, T = 10.0, Δt = 1.0, paths)
    _, Xe = simulate(ornstein_uhlenbeck(; θ, σ), x0; T = 10.0, Δt = 1.0, paths)
    @test abs(var(Xx[end, :]) - ou_variance(10.0; θ, σ)) < 0.05
    @test var(Xe[end, :]) > 1.2 * ou_variance(10.0; θ, σ)

    _, N = poisson_count(0.5; T = 10.0, paths)
    @test abs(mean(N[end, :]) - 5.0) < 0.1                             # E N(t) = λt
    _, j = two_state_path(0.5, 1.5; T = 20_000.0)
    @test abs(time_shares(j)[1] - 0.75) < 0.02                         # λ2 / (λ1 + λ2)
end

# ---------------------------------------------------------------- Part B: Huggett
m = Huggett(I = 400)
a, Δa = asset_grid(m)

@testset "the matrix A" begin
    p = upwind(initial_guess(a, 0.03, m), a, Δa, 0.03, m)
    A = transition_matrix(p, Δa, m)
    @test size(A) == (2m.I, 2m.I)
    @test maximum(abs, sum(A; dims = 2)) < 1e-12                       # every row sums to zero
    @test all(A[i, k] >= 0 for (i, k, v) in zip(findnz(A)...) if i != k)   # rates are non-negative
    # A V is V' s plus the income switches
    V = initial_guess(a, 0.03, m)
    AV = reshape(A * vec(V), :, 2)
    @test AV[:, 1] ≈ p.dV[:, 1] .* p.s[:, 1] .+ m.λ[1] .* (V[:, 2] .- V[:, 1])
end

@testset "the household problem" begin
    sol = solve_hjb(m, 0.03)
    @test sol.converged
    @test sol.iterations < 30
    @test sol.s[1, 1] == 0                      # the borrowing limit binds with low income
    @test sol.s[1, 2] > 0                       # but not with high income
    @test all(diff(sol.c; dims = 1) .> 0)       # consumption rises with wealth
    @test all(sol.c[:, 2] .> sol.c[:, 1])       # and with income
end

@testset "the stationary distribution" begin
    sol = solve_hjb(m, 0.03)
    g = stationary_density(sol)
    @test maximum(abs, transpose(sol.A) * vec(g)) < 1e-8               # A' g = 0
    @test all(g .>= -1e-12)
    @test Δa * sum(g) ≈ 1
    @test Δa * sum(g[:, 1]) ≈ m.λ[2] / sum(m.λ) atol = 1e-8           # the share with low income
    # the forward equation in time ends at the same density
    g0 = fill(1 / (Δa * 2m.I), m.I, 2)
    path = kf_path(sol, g0; Δt = 1.0, steps = 500)
    @test Δa * sum(path[end]) ≈ 1
    @test maximum(abs, path[end] - g) < 1e-4 * maximum(g)
end

@testset "the equilibrium" begin
    eq = solve_equilibrium(m)
    @test abs(eq.S) < 1e-6
    @test 0 < eq.r < m.ρ
    @test issorted(last.(sort(eq.history)))     # S rises with r along the bisection
    # simulated households have the same median wealth as A' g = 0
    a_sim, _ = simulate_households(eq.sol, m; N = 5_000, T = 150.0, Δt = 0.02)
    cdf = cumsum(Δa .* vec(sum(eq.g; dims = 2)))
    @test abs(median(a_sim) - a[findfirst(>=(0.5), cdf)]) < 0.01
end

# ---------------------------------------------------------------- Part B: income that follows a diffusion
@testset "income that follows a diffusion" begin
    md = IncomeDiffusion(I = 60, J = 20, amax = 4.0)
    Λ = income_generator(md)
    @test maximum(abs, sum(Λ; dims = 2)) < 1e-12                      # every row sums to zero
    sol = solve_hjb(md, 0.04)
    @test sol.converged
    @test size(sol.A) == (md.I * md.J, md.I * md.J)
    @test maximum(abs, sum(sol.A; dims = 2)) < 1e-10
    @test all(sol.s[1, :] .>= 0)                                       # no saving below the borrowing limit
    @test all(diff(sol.c; dims = 2) .> 0)                              # consumption rises with income
    g = stationary_density(sol)
    @test sol.Δa * sum(g) ≈ 1
    @test all(g .>= -1e-12)
    # the income marginal of g is the stationary distribution of income alone
    @test maximum(abs, sol.Δa .* vec(sum(g; dims = 1)) .- income_density(md)) < 1e-10
    # which approaches the normal N(z̄, σ²/(2θ)) of the Ornstein-Uhlenbeck process as the
    # income grid gets finer: the upwind drift adds a variance error of order Δz
    variance_error(J) = let m = IncomeDiffusion(; J), z = income_grid(m), π = income_density(m)
        abs(sum(π .* (z .- m.z̄) .^ 2) / (m.σ^2 / (2m.θ)) - 1)
    end
    errs = variance_error.((20, 40, 80, 160))
    @test issorted(errs; rev = true)
    @test errs[end] < 0.03
    @test abs(sum(income_density(md) .* income_grid(md)) - md.z̄) < 1e-3
end
