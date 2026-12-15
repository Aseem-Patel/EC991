# EC991 Week 10: the code guide's figures, from the package's own functions, as PNGs in
# Week-10/Tutorial/ (drawn with Plots, run/plotting.jl):
#   week10_code_guide_return.png     the return to research R(z) and z*
#   week10_code_guide_waiting.png    waiting times and the incumbent's survival
#   week10_code_guide_growth.png     log output on a few histories and across many
#   week10_code_guide_welfare.png    lifetime utility U(z): formula and simulation
#   week10_code_guide_planner.png    the market's and the planner's research against γ
#   week10_code_guide_lines.png      from one product line to many
#   week10_code_guide_firms.png      the number of lines of a few entrants
#   week10_code_guide_gibrat.png     mean and standard deviation of growth by size
#   week10_code_guide_sizes.png      the firm-size distribution, three ways
#   week10_code_guide_survival.png   survival and size of a cohort of entrants
#   week10_code_guide_entry.png      innovation rates against the entry cost
# Run from the package folder:
#   julia --project=. run/make_figures.jl
using EC991Week10, Random
include("plotting.jl")

tutdir = normpath(joinpath(@__DIR__, "..", ".."))
out(name) = joinpath(tutdir, "week10_code_guide_$name.png")

# Part A
m = AghionHowitt()
save_figure(plot_research_return(m), out("return"))
save_figure(plot_waiting_times(m.λ * research_employment(m)), out("waiting"))
save_figure(plot_growth_paths(m), out("growth"))
save_figure(plot_welfare(m), out("welfare"))
save_figure(plot_private_social(m), out("planner"))

# Part B
k = KletteKortum()
b = solve_bgp(k)
save_figure(plot_lines_to_growth(b.z, b.z_e, k.γ), out("lines"))
save_figure(plot_firm_paths(b.z, b.x), out("firms"))
save_figure(plot_gibrat(b.z, b.x), out("gibrat"))
e = simulate_economy(k, b; J = 50_000, T = 300)
save_figure(plot_size_distribution(b.z, b.z_e, e.lines), out("sizes"))
save_figure(plot_survival(b.z, b.x), out("survival"))
save_figure(plot_entry_cost(k), out("entry"))
println("wrote the code guide's figures to $tutdir")
