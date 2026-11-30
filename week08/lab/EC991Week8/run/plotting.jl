# EC991 Week 8: plotting helpers shared by the run scripts and the notebook. No model
# logic here: everything plotted comes from the package.
ENV["GKSwstype"] = "100"          # draw without opening a window
using Plots

default(fontfamily = "Computer Modern", linewidth = 2.5, framestyle = :box, grid = false)
const c_blue, c_orange, c_grid, c_text = colorant"#2a78d6", colorant"#eb6834", "#d9d8d4", "#52514e"
const c_dark = colorant"#3d3c3a"

base(; kwargs...) = plot(; framestyle = :grid, grid = :y, gridlinewidth = 0.8, foreground_color_grid = c_grid,
                         gridalpha = 1.0, foreground_color_text = c_text, foreground_color_axis = c_grid,
                         foreground_color_border = c_grid, tick_direction = :none,
                         guidefontsize = 14, tickfontsize = 11, legendfontsize = 11, titlefontsize = 14,
                         margin = 3Plots.mm, left_margin = 6Plots.mm, bottom_margin = 6Plots.mm, kwargs...)

# ---------------------------------------------------------------- Part A: sequence space

"""
    plot_jacobian_columns(J; cols = (1, 26, 51, 76, 101), tmax = 150)

Columns of the household Jacobian J^{A,r}: the response of the capital
households bring into each date t to a rise in the interest rate at date s, one
line for each s. Before s, households save in anticipation; after s, the extra
income keeps assets high for a while.
"""
function plot_jacobian_columns(J; cols = (1, 26, 51, 76, 101), tmax = 150)
    p = base(; xlabel = "date t", ylabel = "∂A(t) / ∂r(s)", legend = :topright, xlims = (1, tmax), size = (800, 500))
    shades = range(colorant"#9cc3ef", colorant"#0b3d7a"; length = length(cols))
    for (s, col) in zip(cols, shades)
        plot!(p, 1:tmax, J[1:tmax, s]; color = col, label = "s = $s")
    end
    hline!(p, [0]; color = c_grid, linewidth = 1, label = "")
    return p
end

"""
    plot_transitions(ss, Z, K_shoot, K_newton, dK; tmax = 100)

The MIT shock to productivity, solved three ways: week 7's shooting, the
quasi-Newton method, and the linear response -H_K^{-1} H_Z dZ. Capital, as a
percentage deviation from the steady state.
"""
function plot_transitions(ss, Z, K_shoot, K_newton, dK; tmax = 100)
    t = 1:tmax
    pct(K) = 100 .* (K[t] ./ ss.Ea .- 1)
    p1 = base(; title = "productivity Z", ylabel = "%", xlabel = "t", legend = false, xlims = (0, tmax))
    plot!(p1, t, 100 .* (Z[t] .- 1); color = c_dark)
    p2 = base(; title = "capital K", ylabel = "%", xlabel = "t", legend = :topright, xlims = (0, tmax))
    plot!(p2, t, pct(K_shoot); color = c_blue, label = "shooting (week 7)")
    scatter!(p2, t[1:4:end], pct(K_newton)[1:4:end]; color = c_orange, markersize = 4, markerstrokewidth = 0,
             label = "quasi-Newton")
    plot!(p2, t, 100 .* dK[t] ./ ss.Ea; color = c_dark, linestyle = :dash, linewidth = 1.5, label = "linear")
    return plot(p1, p2; layout = (1, 2), size = (1200, 450))
end

"""
    plot_linear_vs_nonlinear(ss, shocks, dK1; tmax = 100)

Capital after MIT shocks of different sizes ε, divided by ε: the non-linear
paths (solid, one per ε) and the linear response to a unit shock (dashed). If
the economy were linear, every solid line would lie on the dashed one.
"""
function plot_linear_vs_nonlinear(ss, shocks, dK1; tmax = 100)
    t = 1:tmax
    p = base(; xlabel = "t", ylabel = "(K / steady-state K - 1) / ε", legend = :topright, xlims = (0, tmax), size = (800, 500))
    for ((ε, K), col) in zip(shocks, (c_blue, c_orange, colorant"#7a5195"))
        plot!(p, t, (K[t] ./ ss.Ea .- 1) ./ ε; color = col, label = "non-linear, ε = $ε")
    end
    plot!(p, t, dK1[t] ./ ss.Ea; color = c_dark, linestyle = :dash, linewidth = 1.5, label = "linear")
    return p
end

"""
    plot_convergence(histories; xlabel = "iteration", xscale = :identity)

The distance to the solution at each iteration (log scale), one line per method;
`histories` is a list of (label, history) pairs.
"""
function plot_convergence(histories; xlabel = "iteration", xscale = :identity)
    p = base(; xlabel, ylabel = "largest |residual|", yscale = :log10, xscale, legend = :topright,
             size = (800, 500))
    for ((label, h), col) in zip(histories, (c_blue, c_orange, c_dark))
        plot!(p, 1:length(h), h; color = col, label, markershape = length(h) < 30 ? :circle : :none,
              markersize = 4, markerstrokewidth = 0)
    end
    return p
end

# ---------------------------------------------------------------- Part B: continuous time

"""
    plot_hjb_solution(ex, im, m)

The solution of the growth model's HJB equation, explicit (solid) and implicit
(dots): the value V(k), consumption c(k) and saving s(k) = dk/dt. The dotted
vertical line is the steady state k*, where saving is zero.
"""
function plot_hjb_solution(ex, im, m)
    k̄ = steady_state_capital(m)
    every = max(1, length(im.k) ÷ 40)
    idx = 1:every:length(im.k)
    panels = []
    for (title, x, y) in (("value V(k)", ex.V, im.V), ("consumption c(k)", ex.c, im.c),
                          ("saving s(k) = dk/dt", ex.s, im.s))
        p = base(; title, xlabel = "capital k", legend = title == "value V(k)" ? :bottomright : false)
        plot!(p, ex.k, x; color = c_blue, label = "explicit")
        scatter!(p, im.k[idx], y[idx]; color = c_orange, markersize = 3, markerstrokewidth = 0, label = "implicit")
        vline!(p, [k̄]; color = c_dark, linestyle = :dot, linewidth = 1.5, label = "k*")
        title == "saving s(k) = dk/dt" && hline!(p, [0]; color = c_grid, linewidth = 1, label = "")
        push!(panels, p)
    end
    return plot(panels...; layout = (1, 3), size = (1400, 480), bottom_margin = 10Plots.mm)
end

"""
    plot_capital_paths(sol, m; starts = (0.25, 1.75), t_max = 100)

Capital over time from below and from above the steady state, following the
saving policy: both converge to k*.
"""
function plot_capital_paths(sol, m; starts = (0.25, 1.75), t_max = 100)
    k̄ = steady_state_capital(m)
    p = base(; xlabel = "time t", ylabel = "capital k(t)", legend = :topright, size = (800, 500))
    for (share, col) in zip(starts, (c_blue, c_orange))
        t, k = capital_path(sol, share * k̄; t_max)
        plot!(p, t, k; color = col, label = "k(0) = $share k*")
    end
    hline!(p, [k̄]; color = c_dark, linestyle = :dot, linewidth = 1.5, label = "k*")
    return p
end
