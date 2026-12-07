# EC991 Week 9: plotting helpers shared by the run scripts and the notebook. No model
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

# ---------------------------------------------------------------- Part A: diffusions

"""
    plot_random_walk_limit(; T = 4.0, steps = (1.0, 1/4, 1/64), seed = 1)

One Brownian path seen through random walks with shorter and shorter periods Δt:
the walk with period Δt is the path read every Δt, so each step is N(0, Δt). As
Δt falls, the walk fills in the path.
"""
function plot_random_walk_limit(; T = 4.0, steps = (1.0, 1/4, 1/64), seed = 1)
    t, W = simulate(brownian_motion(), 0.0; T, Δt = 1/1024, seed)
    p = base(; xlabel = "time t", ylabel = "W(t)", size = (850, 520))
    plot!(p, t, W[:, 1]; color = c_grid, linewidth = 1.5, label = "Δt = 1/1024")
    for (Δt, col) in zip(steps, (c_orange, c_blue, c_dark))
        every = round(Int, Δt * 1024)
        idx = 1:every:length(t)
        plot!(p, t[idx], W[idx, 1]; seriestype = :steppost, color = col, linewidth = 1.8,
              label = Δt == 1 ? "Δt = 1" : "Δt = 1/$(round(Int, 1 / Δt))")
    end
    return p
end

"""
    plot_bm_and_ou(; T = 10.0, paths = 20, θ = 0.5, σ = 1.0, seed = 1)

Left, Brownian motion: the paths fan out, and the band ±2√t (two standard
deviations) keeps widening. Right, Ornstein-Uhlenbeck with the same shocks: the
pull θ (x̄ - x) toward x̄ = 0 stops the fan, and the band settles at
±2σ/√(2θ), two standard deviations of the stationary distribution.
"""
function plot_bm_and_ou(; T = 10.0, paths = 20, θ = 0.5, σ = 1.0, seed = 1)
    t, W = simulate(brownian_motion(; σ), 0.0; T, paths, seed)
    _, X = simulate(ornstein_uhlenbeck(; θ, σ), 0.0; T, paths, seed)
    lim = 1.15 * max(maximum(abs, W), 2σ * sqrt(T))
    p1 = base(; title = "Brownian motion", xlabel = "time t", ylabel = "x(t)", ylims = (-lim, lim))
    p2 = base(; title = "Ornstein-Uhlenbeck, θ = $θ", xlabel = "time t", ylims = (-lim, lim))
    for (p, Y, band) in ((p1, W, 2σ .* sqrt.(t)), (p2, X, 2 .* sqrt.(ou_variance.(t; θ, σ))))
        plot!(p, t, Y; color = c_blue, alpha = 0.35, linewidth = 1, label = permutedims(["paths"; fill("", paths - 1)]))
        plot!(p, t, [band -band]; color = c_orange, linewidth = 2.5, label = ["± 2 standard deviations" ""])
    end
    return plot(p1, p2; layout = (1, 2), size = (1300, 500), bottom_margin = 8Plots.mm)
end

"""
    plot_ou_variance(; θ = 0.5, σ = 1.0, x0 = 3.0, T = 10.0, Δt = 0.5, paths = 5_000)

The variance across paths of an Ornstein-Uhlenbeck process at each date,
simulated by Euler-Maruyama and by the exact step, both with a coarse period Δt,
against the formula σ^2 (1 - e^(-2θt)) / (2θ).
"""
function plot_ou_variance(; θ = 0.5, σ = 1.0, x0 = 3.0, T = 10.0, Δt = 0.5, paths = 5_000)
    t, Xe = simulate(ornstein_uhlenbeck(; θ, σ), x0; T, Δt, paths)
    _, Xx = simulate_ou_exact(x0; θ, σ, T, Δt, paths)
    tf = range(0, T; length = 200)
    p = base(; xlabel = "time t", ylabel = "variance of x(t) across paths", size = (850, 520))
    plot!(p, tf, ou_variance.(tf; θ, σ); color = c_dark, label = "formula")
    scatter!(p, t, vec(var(Xe; dims = 2)); color = c_orange, markersize = 5, markerstrokewidth = 0,
             label = "Euler-Maruyama, Δt = $Δt")
    scatter!(p, t, vec(var(Xx; dims = 2)); color = c_blue, markersize = 5, markerstrokewidth = 0, marker = :diamond,
             label = "exact step, Δt = $Δt")
    return p
end

"""
    plot_poisson(; λ = 0.5, λ1 = 1.2, λ2 = 1.2, T = 20.0, paths = 5)

Left, Poisson counts N(t) with arrival rate λ, against their mean λt. Right, an
income state that switches at rates λ1 (low to high) and λ2 (high to low).
"""
function plot_poisson(; λ = 0.5, λ1 = 1.2, λ2 = 1.2, T = 20.0, paths = 5)
    t, N = poisson_count(λ; T, paths)
    p1 = base(; title = "Poisson count, λ = $λ", xlabel = "time t", ylabel = "N(t)")
    plot!(p1, t, N; seriestype = :steppost, color = c_blue, alpha = 0.6, linewidth = 1.8,
          label = permutedims(["paths"; fill("", paths - 1)]))
    plot!(p1, t, λ .* t; color = c_orange, linestyle = :dash, label = "mean λt")
    t2, j = two_state_path(λ1, λ2; T)
    p2 = base(; title = "income state, λ1 = $λ1, λ2 = $λ2", xlabel = "time t", ylabel = "state j(t)",
              yticks = ([1, 2], ["low, y1", "high, y2"]), ylims = (0.7, 2.3))
    plot!(p2, t2, j; seriestype = :steppost, color = c_blue, linewidth = 1.8, label = "state")
    return plot(p1, p2; layout = (1, 2), size = (1300, 500), bottom_margin = 8Plots.mm)
end

# ---------------------------------------------------------------- Part B: the Huggett model

"""
    plot_policies(sol; ashow = 0.4)

Consumption c_j(a) and saving s_j(a) = da/dt in the two income states, for wealth
up to ashow (where almost all households are). With low income, saving is zero
at the borrowing limit -ϕ and negative above it.
"""
function plot_policies(sol::HJBSolution; ashow = 0.4)
    k = sol.a .<= ashow
    p1 = base(; title = "consumption c(a)", xlabel = "wealth a")
    p2 = base(; title = "saving s(a) = da/dt", xlabel = "wealth a")
    for (p, Y) in ((p1, sol.c), (p2, sol.s))
        plot!(p, sol.a[k], Y[k, 1]; color = c_blue, label = "low income y1")
        plot!(p, sol.a[k], Y[k, 2]; color = c_orange, label = "high income y2")
    end
    hline!(p2, [0]; color = c_grid, linewidth = 1, label = "")
    return plot(p1, p2; layout = (1, 2), size = (1300, 500), bottom_margin = 8Plots.mm)
end

"""
    plot_density(sol, g, a_sim, j_sim; ashow = 0.4, bins = 60)

The stationary densities g_1(a) and g_2(a) from A' g = 0 (lines) against
histograms of simulated households (bars), scaled to the same units. The mass
at the borrowing limit is a point mass: it is left out of both and reported in
the titles.
"""
function plot_density(sol::HJBSolution, g, a_sim, j_sim; ashow = 0.4, bins = 60)
    ϕ, Δa = -sol.a[1], sol.Δa
    edges = range(-ϕ + Δa / 2, ashow; length = bins + 1)
    w = step(edges)
    mid = edges[1:end-1] .+ w / 2
    panels = []
    for (j, col, name) in ((1, c_blue, "low income y1"), (2, c_orange, "high income y2"))
        free = (j_sim .== j) .& (a_sim .> -ϕ)
        counts = [count(x -> lo <= x < lo + w, a_sim[free]) for lo in edges[1:end-1]]
        at_limit = (count((j_sim .== j) .& (a_sim .== -ϕ)) / length(a_sim), Δa * g[1, j])
        p = base(; title = "$name; at -ϕ: $(round(at_limit[1]; digits = 3)) simulated, $(round(at_limit[2]; digits = 3)) A'g = 0",
                 xlabel = "wealth a", ylabel = "density", titlefontsize = 12)
        bar!(p, mid, counts ./ (length(a_sim) * w); bar_width = w, color = col, alpha = 0.3, linewidth = 0,
             label = "simulated households")
        k = 2:findlast(<=(ashow), sol.a)
        plot!(p, sol.a[k], g[k, j]; color = col, label = "A'g = 0")
        push!(panels, p)
    end
    return plot(panels...; layout = (1, 2), size = (1300, 500), bottom_margin = 8Plots.mm)
end

"""
    plot_asset_supply(rs, Ss, eq, ρ)

Asset supply S(r) on a grid of interest rates, with the equilibrium S(r*) = 0.
S rises with r and explodes as r approaches ρ.
"""
function plot_asset_supply(rs, Ss, eq, ρ)
    p = base(; xlabel = "asset supply S(r)", ylabel = "interest rate r", size = (850, 520))
    plot!(p, Ss, rs; color = c_blue, label = "S(r)")
    vline!(p, [0]; color = c_grid, linewidth = 1, label = "")
    hline!(p, [ρ]; color = c_dark, linestyle = :dot, linewidth = 1.5, label = "discount rate")
    scatter!(p, [eq.S], [eq.r]; color = c_orange, markersize = 7, markerstrokewidth = 0,
             label = "r* = $(round(eq.r; digits = 4))")
    return p
end

"""
    plot_kf_path(sol, path, Δt; dates = (0, 2, 10, 50))

The wealth density g_1 + g_2 at several dates, moved forward by the implicit
Kolmogorov forward step from the initial density path[1]. The dashed line is
the stationary density, where the path ends.
"""
function plot_kf_path(sol::HJBSolution, path, Δt, g; dates = (0, 2, 10, 50), ashow = 0.4)
    k = 2:findlast(<=(ashow), sol.a)
    p = base(; xlabel = "wealth a", ylabel = "density g1 + g2", size = (850, 520))
    shades = range(colorant"#9cc3ef", colorant"#0b3d7a"; length = length(dates))
    for (d, col) in zip(dates, shades)
        gd = path[round(Int, d / Δt)+1]
        plot!(p, sol.a[k], gd[k, 1] .+ gd[k, 2]; color = col, label = "t = $d")
    end
    plot!(p, sol.a[k], g[k, 1] .+ g[k, 2]; color = c_orange, linestyle = :dash, label = "stationary")
    return p
end

"""
    plot_convergence(histories)

The largest |HJB residual| at each iteration of the implicit method (log scale),
one line per run; `histories` is a list of (label, history) pairs.
"""
function plot_convergence(histories)
    p = base(; xlabel = "iteration", ylabel = "largest |HJB residual|", yscale = :log10, size = (850, 520))
    for ((label, h), col) in zip(histories, (c_blue, c_orange, c_dark))
        plot!(p, 1:length(h), h; color = col, label, markershape = :circle, markersize = 4, markerstrokewidth = 0)
    end
    return p
end

"""
    plot_surfaces(sol, g, z; ashow = 3.0, every = (3, 2))

The income-diffusion model: saving s(a, z) (left) and the stationary density
g(a, z) (right) as surfaces over wealth a and income z, for wealth up to ashow,
in the colours of the lecture's figure (the "jet" map, with a black mesh drawn
on every `every[1]`-th wealth and `every[2]`-th income point). Saving is
negative for the rich at low income and positive at high income; the density
piles up at the borrowing limit at low income.
"""
function plot_surfaces(sol::HJBSolution, g, z; ashow = 3.0, every = (3, 2))
    k = findall(sol.a .<= ashow)
    km, jm = k[1:every[1]:end], 1:every[2]:length(z)
    opts = (; xlabel = "wealth a", ylabel = "income z", camera = (35, 30), colorbar = false,
            guidefontsize = 12, tickfontsize = 10, titlefontsize = 14,
            foreground_color_text = c_text, foreground_color_axis = c_text, foreground_color_border = c_grid,
            framestyle = :box, grid = true, foreground_color_grid = c_grid, gridalpha = 0.6)
    panels = map((("saving s(a, z)", "s", sol.s), ("density g(a, z)", "g", g))) do (title, zlabel, Y)
        p = surface(sol.a[k], z, permutedims(Y[k, :]); title, zlabel, color = :jet, linewidth = 0, opts...)
        for j in jm                                  # the mesh: lines along wealth, then along income
            plot!(p, sol.a[k], fill(z[j], length(k)), Y[k, j]; seriestype = :path3d, color = :black, linewidth = 0.4, label = "")
        end
        for i in km
            plot!(p, fill(sol.a[i], length(z)), z, Y[i, :]; seriestype = :path3d, color = :black, linewidth = 0.4, label = "")
        end
        p
    end
    return plot(panels...; layout = (1, 2), size = (1300, 600), margin = 6Plots.mm)
end
