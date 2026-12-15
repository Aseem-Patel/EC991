using EC991Week10, Test, LinearAlgebra, SparseArrays, Statistics, Random

# ---------------------------------------------------------------- Part A: one product line
m = AghionHowitt()

@testset "prices, wages and profits" begin
    @test is_drastic(m)
    @test markup(m) ≈ 1 / m.α
    low = AghionHowitt(α = 0.5, γ = 1.1)                    # the lecture's non-drastic example
    @test !is_drastic(low)
    @test limit_price(low, 100) ≈ 121
    @test markup(low) * 100 ≈ 121
    @test markup(AghionHowitt(α = 0.5, γ = 1.5)) * 100 ≈ 200
    s = static_equilibrium(m, 1.0, 80.0)
    @test s.w ≈ m.α^2 * 80.0^(m.α - 1)
    @test s.π ≈ (1 - m.α) / m.α * s.w * 80                  # profit is (1-α)/α of the wage bill
    s2 = static_equilibrium(m, m.γ, 80.0)                   # one innovation later
    @test s2.w ≈ m.γ * s.w
    @test s2.π ≈ m.γ * s.π
end

@testset "research employment" begin
    @test profit_ratio(m) ≈ 1
    @test research_return(m, 10) ≈ 90 / 70
    @test research_employment(m) ≈ 20
    z, history = solve_research(m)
    @test z ≈ 20 atol = 1e-7
    @test all(research_return(m, a) > research_return(m, b) for (a, b) in ((0, 10), (10, 50), (50, 99)))
    @test research_employment(AghionHowitt(ρ = 0.2)) == 0   # R(0) ≤ 1: nobody does research
    @test solve_research(AghionHowitt(ρ = 0.2))[1] == 0
    # occupational indifference: the wage equals λ times the value of the next blueprint
    s = static_equilibrium(m, 1.0, m.L - 20)
    @test m.λ * innovation_value(m.γ * s.π, m.ρ, m.λ * 20) ≈ s.w
    @test research_employment(AghionHowitt(L = 80.0)) ≈ 10
end

@testset "growth and welfare" begin
    @test growth_rate(m) ≈ 0.02 * log(1.5)
    @test expected_output_growth(m, 20) ≈ 0.01
    @test planner_research(m) ≈ 70
    @test welfare(m, 30) / welfare(m, 20) ≈ (70 / 80)^0.6 * 0.05 / 0.045
    zs = 0:0.5:99
    @test zs[argmax(welfare.(Ref(m), zs))] == 70            # the formula's maximiser is the grid's
    low = AghionHowitt(γ = 1.375)
    @test research_employment(low) ≈ 380 / 23
    @test planner_research(low) ≈ 10
    @test_throws ArgumentError welfare(AghionHowitt(γ = 2.0), 80)
end

@testset "simulated innovations match the formulas" begin
    rng = Xoshiro(1)
    T = [waiting_time(0.02, rng) for _ in 1:100_000]
    @test abs(mean(T) - 50) < 0.5                            # E[T] = 1/rate
    @test abs(mean(T .> 50) - exp(-1)) < 0.005               # Pr(T > s) = exp(-rate s)
    N = innovation_counts(0.02, 100.0; paths = 100_000)
    @test abs(mean(N) - 2) < 0.02                            # Poisson: mean and variance rate × t
    @test abs(var(N) - 2) < 0.05
    @test abs(log(mean(1.5 .^ N)) / 100 - 0.01) < 5e-4       # log of mean output
    @test mean(N) * log(1.5) / 100 < log(mean(1.5 .^ N)) / 100
    dates = innovation_dates(0.5, 20.0)
    @test issorted(dates) && all(0 .< dates .<= 20)
    @test count_by(dates, 20.0) == length(dates)
    @test isempty(innovation_dates(0.0, 100.0))
    d = discounted_profits(100, 0.05, 0.10)
    @test abs(mean(d) - innovation_value(100, 0.05, 0.10)) < 4 * std(d) / sqrt(length(d))
    @test discounted_consumption(m, 0.0; paths = 10) ≈ fill(welfare(m, 0.0), 10)   # no research: no risk
    U = discounted_consumption(m, 20.0)
    @test abs(mean(U) - welfare(m, 20.0)) < 4 * std(U) / sqrt(length(U))
end

# ---------------------------------------------------------------- Part B: many product lines
k = KletteKortum()
b = solve_bgp(k)

@testset "the balanced growth path" begin
    @test b.ω ≈ 1 / 1.1
    @test b.z ≈ 0.05
    @test b.z_e ≈ 0.035
    @test b.x ≈ b.z + b.z_e
    @test b.g ≈ 0.085 * log(1.25)
    @test abs(bellman_residual(k, b)) < 1e-12
    @test b.v ≈ k.ψ * b.ω                                    # free entry
    @test b.z ≈ incumbent_intensity(k, b.v, b.ω)             # the incumbents' first-order condition
    @test sum(b.labour) ≈ k.L                                # the labour market clears
    # x in the model's parameters
    @test b.x ≈ profit_share(k) * k.L / k.ψ + (k.η - 1) / k.η * b.z - k.ρ / k.γ
    @test_throws ArgumentError solve_bgp(KletteKortum(ψ = 3.0))
    # a higher entry cost: more innovation by incumbents, less entry, less growth
    hi = solve_bgp(KletteKortum(ψ = 2.5))
    @test hi.z > b.z && hi.z_e < b.z_e && hi.g < b.g
end

@testset "the firm's Bellman equation on a grid" begin
    fv = solve_firm_value(k, b.ω, b.x)
    @test fv.residual < 1e-9
    @test fv.iterations < 20
    @test maximum(abs, fv.V[1:100] ./ (1:100) .- b.v) < 1e-8      # V_n = n v away from the top of the grid
    @test maximum(abs, fv.z[1:100] .- b.z) < 1e-8                 # the same intensity at every size
    @test fv.V[end] / 200 < b.v                                   # at the top the firm cannot grow
    A = fv.A
    @test sum(A[1, :]) ≈ -b.x                                     # a one-line firm exits at rate x
    @test maximum(abs, sum(A; dims = 2)[2:end]) < 1e-10           # every other row sums to zero
    @test all(v >= 0 for (i, j, v) in zip(findnz(A)...) if i != j)
end

@testset "the firm-size distribution" begin
    μ = size_distribution(b.z, b.z_e, 400)
    @test sum((1:400) .* μ) ≈ 1                                   # the lines add up to one
    @test sum(μ) ≈ firm_mass(b.z, b.z_e)
    @test μ[1] * b.x ≈ b.z_e                                      # exit equals entry
    @test all(μ[n] * n * (b.z + b.x) ≈ μ[n-1] * (n - 1) * b.z + μ[n+1] * (n + 1) * b.x for n in 2:50)
    @test stationary_sizes(b.z, b.z_e, b.x) ≈ size_distribution(b.z, b.z_e, 200)
    @test sum(firm_shares(b.z, b.z_e, 400)) ≈ 1
    @test firm_shares(0.1, 0.07, 20) ≈ firm_shares(b.z, b.z_e, 20)   # only z_e / z matters
end

@testset "firms one by one" begin
    z, x = b.z, b.x
    S = simulate_firms(z, x; n0 = 1, T = 10, firms = 100_000)
    @test all(S[1, :] .== 1)
    for t in (1, 10)
        @test abs(mean(S[t+1, :]) - expected_size(1, t; z, x)) < 0.01
        @test abs(var(S[t+1, :]) - size_variance(1, t; z, x)) < 0.02
        @test abs(mean(S[t+1, :] .== 0) - exit_probability(1, t; z, x)) < 0.005
    end
    @test all(S[t+1, f] == 0 for f in 1:1000, t in 1:9 if S[t, f] == 0)     # exit is for good
    S5 = simulate_firms(z, x; n0 = 5, T = 1, firms = 100_000)[2, :]
    @test abs(mean(S5) / 5 - mean(S[2, :])) < 0.005                # mean growth does not depend on size
    @test abs(var(S5 ./ 5) - var(S[2, :]) / 5) < 0.003             # its variance falls like 1/n
    @test exit_probability(1, 0.01; z, x) ≈ x * 0.01 rtol = 1e-2   # a one-line firm exits at rate x
end

@testset "an economy of product lines" begin
    e = simulate_economy(k, b; J = 20_000, T = 300)
    @test sum(e.lines) == 20_000                                   # every line has one owner
    @test e.firms[end] == length(e.lines)
    @test abs(e.logQ[end] / 300 - b.g) < 0.02 * b.g                # growth is x log γ
    @test abs(e.firms[end] / e.J - firm_mass(b.z, b.z_e)) < 0.02
    @test abs(e.incumbent_share - b.z / b.x) < 0.01
    @test abs(mean(e.entry[201:end]) / e.J - b.z_e) < 0.002        # entry per line is z_e
    @test abs(mean(e.exit[201:end]) - mean(e.entry[201:end])) < 0.02 * mean(e.entry[201:end])
    @test maximum(abs, size_shares(e.lines, 5) .- firm_shares(b.z, b.z_e, 5)) < 0.02
    one = simulate_economy(b.z, b.z_e, k.γ; J = 1, T = 50)         # one line: a staircase of steps log γ
    @test all(d ≈ 0 || isapprox(d / log(k.γ), round(d / log(k.γ)); atol = 1e-9) for d in diff(one.logQ))
end
