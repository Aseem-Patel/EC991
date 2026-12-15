# EC991 Week 10: plotting helpers shared by the run scripts and the notebook. No model
# logic here: everything plotted comes from the package. Every legend sits below its
# plot, in one row.
ENV["GKSwstype"] = "100"          # draw without opening a window
using Plots, Statistics

default(fontfamily = "Computer Modern", linewidth = 2.5, framestyle = :box, grid = false)
const c_blue, c_orange, c_grid, c_text = colorant"#2a78d6", colorant"#eb6834", "#d9d8d4", "#52514e"
const c_dark = colorant"#3d3c3a"

# the "\n " under the x label keeps the legend below it in multi-panel figures
base(; xlabel = "", kwargs...) = plot(; xlabel = isempty(xlabel) ? "" : xlabel * "\n ", framestyle = :grid, grid = :y, gridlinewidth = 0.8, foreground_color_grid = c_grid,
                         gridalpha = 1.0, foreground_color_text = c_text, foreground_color_axis = c_grid,
                         foreground_color_border = c_grid, tick_direction = :none,
                         guidefontsize = 14, tickfontsize = 11, legendfontsize = 11, titlefontsize = 14,
                         legend = :outerbottom, legend_column = -1, foreground_color_legend = nothing,
                         margin = 3Plots.mm, left_margin = 6Plots.mm, bottom_margin = 6Plots.mm, kwargs...)

"""
    save_figure(p, file)

Save p as a PNG. Where pdfcrop and pdftoppm are installed (they come with TeX),
the white band that a legend below the plot leaves at the bottom is cut off;
elsewhere the PNG is saved as it is.
"""
function save_figure(p, file)
    if Sys.which("pdfcrop") === nothing || Sys.which("pdftoppm") === nothing
        return savefig(p, file)
    end
    mktempdir() do dir
        pdf = joinpath(dir, "figure.pdf")
        savefig(p, pdf)
        run(pipeline(`pdfcrop --margins 6 $pdf $pdf`; stdout = devnull))
        run(`pdftoppm -png -r 110 -singlefile $pdf $(splitext(file)[1])`)
    end
    return file
end

# the staircase that a list of innovation dates draws: (dates, counts) for a :steppost line
function staircase(dates, T)
    return [0.0; dates; T], [0:length(dates); length(dates)]
end

# ---------------------------------------------------------------- Part A: one product line

"""
    plot_research_return(m)

The expected return to research relative to the wage, R(z), against the number
of researchers z. Research pays more than manufacturing to the left of z*, less
to the right.
"""
function plot_research_return(m::AghionHowitt)
    zs = range(0, m.L; length = 200)
    zstar = research_employment(m)
    p = base(; xlabel = "researchers z", ylabel = "return relative to the wage", size = (850, 520))
    plot!(p, zs, research_return.(Ref(m), zs); color = c_blue, label = "research, R(z)")
    hline!(p, [1]; color = c_dark, linestyle = :dash, linewidth = 1.8, label = "manufacturing")
    scatter!(p, [zstar], [research_return(m, zstar)]; color = c_orange, markersize = 7, markerstrokewidth = 0,
             label = "z* = $(round(zstar; digits = 2))")
    return p
end

"""
    plot_waiting_times(rate; draws = 20_000, seed = 1)

Left, a histogram of simulated waiting times until the next innovation against
the density rate × e^(-rate × s). Right, the share of incumbents still in
business s years after they innovated, against the survival probability
e^(-rate × s).
"""
function plot_waiting_times(rate; draws = 20_000, seed = 1)
    rng = Xoshiro(seed)
    T = sort([waiting_time(rate, rng) for _ in 1:draws])
    smax = 4 / rate
    edges = range(0, smax; length = 41)
    w = step(edges)
    counts = [count(s -> lo <= s < lo + w, T) for lo in edges[1:end-1]]
    s = range(0, smax; length = 200)
    p1 = base(; title = "waiting time until the next innovation", xlabel = "years s", ylabel = "density")
    bar!(p1, edges[1:end-1] .+ w / 2, counts ./ (draws * w); bar_width = w, color = c_blue, alpha = 0.3, linewidth = 0,
         label = "simulated")
    plot!(p1, s, rate .* exp.(-rate .* s); color = c_orange, label = "rate × exp(-rate × s)")
    p2 = base(; title = "still the incumbent after s years", xlabel = "years s", ylabel = "share")
    plot!(p2, T, 1 .- (1:draws) ./ draws; color = c_blue, label = "simulated")
    plot!(p2, s, exp.(-rate .* s); color = c_orange, linestyle = :dash, label = "exp(-rate × s)")
    xlims!(p2, 0, smax)
    return plot(p1, p2; layout = (1, 2), size = (1300, 500), bottom_margin = 8Plots.mm)
end

"""
    plot_growth_paths(m; T = 200.0, histories = 5, paths = 20_000, seed = 1)

Left, log output on a few histories: flat between innovations, up by log γ at
each one, against the expected log change g t. Right, across many histories,
the mean of log output and the log of mean output, against the formulas: the
first grows at λ z log γ, the second at λ z (γ - 1).
"""
function plot_growth_paths(m::AghionHowitt; T = 200.0, histories = 5, paths = 20_000, seed = 1)
    z = research_employment(m)
    rate, step_size = m.λ * z, log(m.γ)
    p1 = base(; title = "log output on $histories histories", xlabel = "years", ylabel = "log output, relative to date 0")
    for h in 1:histories
        d, n = staircase(innovation_dates(rate, T; seed = seed + h), T)
        plot!(p1, d, n .* step_size; seriestype = :steppost, color = c_blue, alpha = 0.55, linewidth = 1.8,
              label = h == 1 ? "histories" : "")
    end
    plot!(p1, [0, T], [0, growth_rate(m, z) * T]; color = c_orange, linestyle = :dash, label = "expected log change")
    rng = Xoshiro(seed)
    dates = [innovation_dates(rate, T, rng) for _ in 1:paths]
    ts = range(0, T; length = 41)
    N = [count_by(d, t) for t in ts, d in dates]
    p2 = base(; title = "across $paths histories", xlabel = "years")
    plot!(p2, ts, vec(mean(N; dims = 2)) .* step_size; color = c_blue, label = "mean of log Y")
    plot!(p2, ts, log.(vec(mean(m.γ .^ N; dims = 2))); color = c_dark, label = "log of mean Y")
    plot!(p2, ts, growth_rate(m, z) .* ts; color = c_orange, linestyle = :dash, label = "formulas")
    plot!(p2, ts, expected_output_growth(m, z) .* ts; color = c_orange, linestyle = :dash, label = "")
    return plot(p1, p2; layout = (1, 2), size = (1300, 500), bottom_margin = 8Plots.mm)
end

"""
    plot_welfare(m; zsim = 0:10:70, paths = 20_000)

Expected lifetime utility U(z) relative to its value at the market's z*, with
the market's and the planner's allocations, and U(z) estimated by simulation
at the points zsim.
"""
function plot_welfare(m::AghionHowitt; zsim = 0:10:70, paths = 20_000)
    zstar, zsp = research_employment(m), planner_research(m)
    U0 = welfare(m, zstar)
    zs = range(0, m.L - 0.5; length = 300)
    p = base(; xlabel = "researchers z", ylabel = "U(z) / U(z*)", size = (850, 520))
    plot!(p, zs, welfare.(Ref(m), zs) ./ U0; color = c_blue, label = "formula")
    scatter!(p, collect(zsim), [mean(discounted_consumption(m, z; paths)) for z in zsim] ./ U0; color = c_dark,
             markersize = 5, markerstrokewidth = 0, marker = :diamond, label = "simulated")
    scatter!(p, [zstar], [1.0]; color = c_orange, markersize = 8, markerstrokewidth = 0,
             label = "market")
    scatter!(p, [zsp], [welfare(m, zsp) / U0]; color = c_orange, markersize = 8, markerstrokewidth = 0, marker = :square,
             label = "planner")
    return p
end

"""
    plot_private_social(m; γs = range(1.36, 1.59; length = 100))

The market's research employment z* and the planner's against the quality step
γ, the other parameters held at m. The market does too much research where its
line is above the planner's.
"""
function plot_private_social(m::AghionHowitt; γs = range(1.36, 1.59; length = 100))
    with(γ) = AghionHowitt(; L = m.L, α = m.α, γ, λ = m.λ, ρ = m.ρ)
    p = base(; xlabel = "quality step γ", ylabel = "researchers", size = (850, 520))
    plot!(p, γs, [research_employment(with(γ)) for γ in γs]; color = c_blue, label = "market z*")
    plot!(p, γs, [planner_research(with(γ)) for γ in γs]; color = c_orange, label = "planner")
    return p
end

# ---------------------------------------------------------------- Part B: many product lines

"""
    plot_lines_to_growth(z, z_e, γ; Js = (1, 10, 100, 10_000), T = 100)

log Q_t - log Q_0 in economies with J product lines. One line gives the
staircase of Part A. With many lines the steps of the lines average out, and
the path is the straight line g t with g = x log γ.
"""
function plot_lines_to_growth(z, z_e, γ; Js = (1, 10, 100, 10_000), T = 100)
    g = (z + z_e) * log(γ)
    p = base(; xlabel = "years", ylabel = "log quality, relative to date 0", size = (850, 520))
    shades = range(colorant"#9cc3ef", colorant"#0b3d7a"; length = length(Js))
    for (J, col) in zip(Js, shades)
        e = simulate_economy(z, z_e, γ; J, T, seed = 3)
        plot!(p, e.years, e.logQ; seriestype = J <= 10 ? :steppost : :path, color = col, linewidth = 2,
              label = "J = $J")
    end
    plot!(p, [0, T], [0, g * T]; color = c_orange, linestyle = :dash, label = "g × t")
    return p
end

"""
    plot_firm_paths(z, x; T = 60, firms = 40, highlight = 3, seed = 2)

The number of lines of `firms` entrants, each with one line at date 0, until
they exit. Each gains a line at rate n z and loses one at rate n x. The
`highlight` firms that last longest are drawn in orange.
"""
function plot_firm_paths(z, x; T = 60, firms = 40, highlight = 3, seed = 2)
    S = simulate_firms(z, x; n0 = 1, T, firms, seed)
    life = [something(findfirst(==(0), S[:, f]), T + 1) for f in 1:firms]     # rows to draw: up to the exit
    order = sortperm(life .+ vec(maximum(S; dims = 1)) ./ 1000)                # longest-lived, then largest, last
    p = base(; xlabel = "years since entry", ylabel = "product lines n", size = (850, 520))
    for (i, f) in enumerate(order)
        top = i > firms - highlight
        plot!(p, 0:life[f]-1, S[1:life[f], f]; seriestype = :steppost, color = top ? c_orange : c_blue,
              alpha = top ? 1.0 : 0.35, linewidth = top ? 2.2 : 1.4,
              label = i == 1 ? "$(firms - highlight) entrants" : i == firms ? "the $highlight that last longest" : "")
    end
    return p
end

"""
    plot_gibrat(z, x; sizes = 1:12, firms = 100_000, seed = 1)

Growth over one year, n_1/n_0 - 1 with exits counted as -1, for firms that
start with n_0 lines. Left, its mean: the same at every size. Right, its
standard deviation: it falls like 1/√n_0.
"""
function plot_gibrat(z, x; sizes = 1:12, firms = 100_000, seed = 1)
    stats = map(sizes) do n0
        g = simulate_firms(z, x; n0, T = 1, firms, seed)[2, :] ./ n0 .- 1
        (mean(g), std(g))
    end
    p1 = base(; title = "mean growth over one year", xlabel = "lines at the start, n", xticks = sizes, ylims = (-0.08, 0.02))
    scatter!(p1, sizes, first.(stats); color = c_blue, markersize = 6, markerstrokewidth = 0, label = "simulated")
    plot!(p1, sizes, [expected_size(1, 1; z, x) - 1 for _ in sizes]; color = c_orange, linestyle = :dash,
          label = "exp(z - x) - 1")
    p2 = base(; title = "standard deviation of growth", xlabel = "lines at the start, n", xticks = sizes)
    scatter!(p2, sizes, last.(stats); color = c_blue, markersize = 6, markerstrokewidth = 0, label = "simulated")
    plot!(p2, sizes, [sqrt(size_variance(n, 1; z, x)) / n for n in sizes]; color = c_orange, linestyle = :dash,
          label = "formula, ∝ 1/√n")
    return plot(p1, p2; layout = (1, 2), size = (1300, 500), bottom_margin = 8Plots.mm)
end

"""
    plot_size_distribution(z, z_e, lines; N = 10)

The share of firms with n lines: the simulated economy (bars), the closed form
and the linear system A'μ + entry = 0.
"""
function plot_size_distribution(z, z_e, lines; N = 10)
    μ = stationary_sizes(z, z_e, z + z_e)
    p = base(; xlabel = "product lines n", ylabel = "share of firms", xticks = 1:N, ylims = (0, 0.75), size = (850, 520))
    bar!(p, 1:N, size_shares(lines, N); bar_width = 0.7, color = c_blue, alpha = 0.35, linewidth = 0,
         label = "simulated economy")
    scatter!(p, 1:N, firm_shares(z, z_e, N); color = c_orange, markersize = 7, markerstrokewidth = 0, label = "closed form")
    scatter!(p, 1:N, μ[1:N] ./ sum(μ); color = c_dark, markersize = 9, marker = :xcross, markerstrokewidth = 2,
             label = "linear system")
    return p
end

"""
    plot_survival(z, x; T = 50, firms = 50_000, seed = 1)

A cohort of entrants, each with one line at age 0. Left, the share still alive
at each age. Right, the average number of lines of the survivors.
"""
function plot_survival(z, x; T = 50, firms = 50_000, seed = 1)
    S = simulate_firms(z, x; n0 = 1, T, firms, seed)
    ages = 0:T
    alive = [mean(S[a+1, :] .> 0) for a in ages]
    avg = [mean(filter(>(0), S[a+1, :])) for a in ages]
    surv = [1 - exit_probability(1, a; z, x) for a in ages]
    p1 = base(; title = "share of entrants still alive", xlabel = "age in years")
    plot!(p1, ages, alive; color = c_blue, label = "simulated")
    plot!(p1, ages, surv; color = c_orange, linestyle = :dash, label = "formula")
    p2 = base(; title = "lines per surviving firm", xlabel = "age in years")
    plot!(p2, ages, avg; color = c_blue, label = "simulated")
    plot!(p2, ages, [expected_size(1, a; z, x) for a in ages] ./ surv; color = c_orange, linestyle = :dash, label = "formula")
    return plot(p1, p2; layout = (1, 2), size = (1300, 500), bottom_margin = 8Plots.mm)
end

"""
    plot_entry_cost(m; ψs = range(0.8, 2.6; length = 60))

The innovation rate of incumbents z, the entry rate z_e and the rate of
creative destruction x = z + z_e against the entry cost ψ, the other
parameters held at m. Growth is x log γ.
"""
function plot_entry_cost(m::KletteKortum; ψs = range(0.8, 2.6; length = 60))
    bs = [solve_bgp(KletteKortum(; L = m.L, γ = m.γ, ρ = m.ρ, ζ = m.ζ, η = m.η, ψ)) for ψ in ψs]
    p = base(; xlabel = "entry cost ψ", ylabel = "rate per year", size = (850, 520))
    plot!(p, ψs, [b.x for b in bs]; color = c_dark, label = "creative destruction")
    plot!(p, ψs, [b.z_e for b in bs]; color = c_orange, label = "entrants")
    plot!(p, ψs, [b.z for b in bs]; color = c_blue, label = "incumbents")
    return p
end
