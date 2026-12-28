# The numbers of the Julia package that test_julia_reference.py compares with.
# Run from this folder:  julia --project=../../EC991Week10 make_reference.jl
# Each line of reference.txt is a name and its numbers, matrices column by column.
using EC991Week10, Random, Statistics

open(joinpath(@__DIR__, "reference.txt"), "w") do io
    save(name, x) = println(io, name, " ", join(Float64.(vec(collect(x))), " "))

    # Part A: a drastic, a non-drastic, a small and an impatient economy
    zs = 0:5:95
    for (i, m) in enumerate((AghionHowitt(), AghionHowitt(α = 0.5, γ = 1.1), AghionHowitt(L = 80.0, γ = 1.375),
                             AghionHowitt(ρ = 0.07, λ = 0.0011)))
        z, history = solve_research(m)
        s = static_equilibrium(m, 1.3, 70.0)
        save("ah$(i)_prices", [monopoly_price(m, 100), limit_price(m, 100), markup(m), is_drastic(m), s.p, s.w, s.π, s.Y])
        save("ah$(i)_research", [profit_ratio(m), research_employment(m), z, length(history), growth_rate(m), planner_research(m)])
        save("ah$(i)_history", reinterpret(Float64, history))
        save("ah$(i)_return", research_return.(Ref(m), zs[zs .< m.L]))
        save("ah$(i)_welfare", welfare.(Ref(m), zs[zs .< m.L]))
        save("ah$(i)_growth", [growth_rate(m, 30); expected_output_growth(m, 30); innovation_value(2.0, m.ρ, m.λ * 30)])
    end

    # The simulators on given draws. Each starts from Xoshiro(1) and calls rand(rng) one number at a
    # time, so these are the draws they use.
    m = AghionHowitt()
    rng = Xoshiro(1)
    save("uniforms", [rand(rng) for _ in 1:3000])
    dates = innovation_dates(0.5, 100.0)
    save("sim_dates", dates)
    save("sim_count_by", [count_by(dates, t) for t in 0:10:100])
    save("sim_counts", innovation_counts(0.02, 100.0; paths = 500))
    save("sim_profits", discounted_profits(100, 0.05, 0.10; draws = 200))
    save("sim_consumption", discounted_consumption(m, 20.0; paths = 50))

    k = KletteKortum()
    b = solve_bgp(k)
    save("sim_firms", simulate_firms(b.z, b.x; n0 = 3, T = 20, firms = 60))
    # The economy draws, in turn, a waiting time and then for each innovation a line, a number that
    # decides who innovates, the incumbent's line if it is an incumbent, and the next waiting time.
    J = 20
    rng = Xoshiro(1)
    draws = [rand(rng)]
    for _ in 1:200
        push!(draws, rand(rng, 1:J) - 1)                      # Python counts from 0
        push!(draws, rand(rng))
        draws[end] < b.z / b.x && push!(draws, rand(rng, 1:J) - 1)
        push!(draws, rand(rng))
    end
    save("economy_draws", draws)
    e = simulate_economy(k, b; J, T = 60)
    for name in (:years, :logQ, :firms, :entry, :exit, :lines, :incumbent_share)
        save("economy_$name", getfield(e, name))
    end
    save("economy_shares", size_shares(e.lines, 5))

    # Part B: the balanced growth path at the defaults and with other research costs
    for (i, k) in enumerate((k, KletteKortum(ψ = 2.5), KletteKortum(η = 2.5), KletteKortum(L = 1.2, γ = 1.3, ζ = 15.0)))
        b = solve_bgp(k)
        save("kk$(i)_bgp", [b.ω, b.v, b.z, b.z_e, b.x, b.g, b.labour..., profit_share(k)])
        fv = solve_firm_value(k, b.ω, b.x)
        save("kk$(i)_V", fv.V)
        save("kk$(i)_z", fv.z)
        save("kk$(i)_A", Matrix(fv.A)[1:10, 1:10])
        save("kk$(i)_iterations", fv.iterations)
        save("kk$(i)_top", Matrix(fv.A)[191:200, 191:200])
        save("kk$(i)_stationary", stationary_sizes(b.z, b.z_e, b.x))
        save("kk$(i)_sizes", size_distribution(b.z, b.z_e, 200))
        save("kk$(i)_shares", [firm_shares(b.z, b.z_e, 20); firm_mass(b.z, b.z_e)])
        (; z, x) = b
        save("kk$(i)_moments", [f(n0, t; z, x) for f in (expected_size, size_variance, exit_probability), n0 in (1, 5), t in (1, 20)])
    end

    # Large simulations, whose means the Python version matches up to sampling error: mean and standard error
    stat(x) = [mean(x), std(x) / sqrt(length(x))]
    b = solve_bgp(k)
    save("stat_profits", stat(discounted_profits(100, 0.05, 0.10)))
    save("stat_counts", stat(innovation_counts(0.02, 100.0; paths = 100_000)))
    save("stat_consumption", stat(discounted_consumption(m, 50.0)))
    S = simulate_firms(b.z, b.x; n0 = 1, T = 20, firms = 100_000)
    save("stat_size", stat(S[21, :]))
    save("stat_alive", stat(S[21, :] .> 0))
    e = simulate_economy(k, b; J = 50_000, T = 300)
    save("stat_economy_shares", [size_shares(e.lines, 6); length(e.lines)])
end
