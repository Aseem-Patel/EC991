### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 64be63a1-b3e5-5987-b721-b5c2a318bb8b
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "EC991Week8"))
    Pkg.instantiate()
    using EC991Week8, Plots, Printf, LinearAlgebra, SparseArrays
    using Markdown: Markdown, @md_str
    BLAS.set_num_threads(1)
end

# ╔═╡ 7773418a-c6c3-56ee-8b2f-854d3354f533
md"""
# EC991 Week 8 lab: sequence-space Jacobians and continuous time

**Aseem Patel, University of Essex, Autumn 2026**

This notebook follows the week 8 lecture, *Sequence-Space Jacobians and Continuous Time*, and runs the code that does what it describes. The code lives in the package `EC991Week8`, in the folder next to this notebook. Every section puts the maths first and the code underneath. Slide numbers are the lecture's.

**The one idea.** Both halves of the lecture replace many cheap steps with a few smarter ones.

| | Part A: sequence space | Part B: continuous time |
|---|---|---|
| the problem | week 7's MIT shock to the Aiyagari economy | the growth model's HJB equation on a grid |
| the slow way | shooting: dampened updates of the capital path | explicit: ``V_i^{n+1} = V_i^n + h R_i^n`` with a tiny ``h`` |
| the fast way | Jacobians once, then Newton steps | implicit: one sparse linear solve per step, large ``h`` |
| what we check | same path, a fraction of the time | same ``V``, a fraction of the time |

**Open this file in Pluto**, not as a script. Cells are reactive, each name is defined in exactly one cell, and several lines in one cell go inside `begin ... end` or `let ... end`. Section 3 builds a Jacobian the slow way on purpose, so that cell takes a while.

**Timings.** Every timed cell runs its method once on a tiny problem first, so the times below are run time, not Julia compiling the code. Your numbers will differ from your neighbour's; the ratios will not.
"""

# ╔═╡ 83d3ec2c-605b-533e-8e7f-cc6db45064b3
md"""
The helper below pulls a named block out of the package source so it can be shown next to the maths. It is only for reading.
"""

# ╔═╡ 05ab4be6-c392-5875-a73b-6679e2e7e379
function source(name)
    dir = dirname(pathof(EC991Week8))
    for f in readdir(dir; join = true)
        text = read(f, String)
        m = match(Regex("# >>> \\Q$name\\E\\n(.*?)# <<< \\Q$name\\E", "s"), text)
        m === nothing || return Markdown.parse("```julia\n" * m.captures[1] * "```")
    end
    error("no source block called $name")
end

# ╔═╡ 0183f666-d85f-5b23-83ab-2223e5a914f9
md"""
# Part A: the sequence-space Jacobian

## 1. The economy (slides 4 to 7)

Week 7's economy, unchanged: ``\beta = 0.96``, ``\gamma = 2``, ``\alpha = 0.33``, ``\delta = 0.05``, seven income states, one period a year, productivity ``Z`` in front of the production function. The steady state is week 7's, with ``r = 0.0377``:
"""

# ╔═╡ bf2e8a74-e820-52b6-b256-627af42ce88f
ss = solve_steady_state(Economy())

# ╔═╡ eff2adbb-d239-526e-8b3b-fb7cb981c23a
(; r = ss.r, w = ss.w, K = ss.K)

# ╔═╡ 09507e30-a09f-5ab9-a569-87ad700fd11d
md"""
## 2. Blocks (slides 8 to 12)

The economy is two blocks. The **firm block** turns capital and productivity into prices at each date,

```math
r_t = \alpha Z_t (K_t/N)^{\alpha - 1} - \delta, \qquad w_t = (1 - \alpha) Z_t (K_t/N)^{\alpha}.
```
"""

# ╔═╡ da3b3862-33cf-5d50-8b2b-e0e576029bee
source("price_paths")

# ╔═╡ 936fad0a-860f-590f-8a13-1b8cba1298ff
md"""
The **household block** turns the whole path of prices into the path of assets: households backwards from the steady state at ``T + 1`` (one EGM step per date, as in week 7), then the distribution forwards from the steady state at ``t = 1``. ``A_t`` is the capital households bring into ``t``, so ``A_1`` is fixed by the initial distribution.
"""

# ╔═╡ ef3011a6-96f4-5feb-a9a6-c5b07fbac6b3
source("household_backward")

# ╔═╡ 6c6603f4-ed11-5971-97fe-fd3767b45327
source("household_forward")

# ╔═╡ 959509d0-186b-5a1e-9d12-a8f696883524
md"""
Put together, the equilibrium is the path ``K = (K_1, \ldots, K_T)`` with

```math
H(Z, K) = A(Z, K) - K = 0 .
```
"""

# ╔═╡ ded545ff-4c61-5baa-a3d4-845a590e1409
source("market_clearing")

# ╔═╡ a85f8454-5fe0-5c4b-a0cf-dd807f1638d4
md"""
Differentiate around the steady state: ``H_Z\, dZ + H_K\, dK = 0``, so

```math
dK = -H_K^{-1} H_Z\, dZ .
```

Everything below is about getting ``H_K`` and ``H_Z``, two ``T \times T`` matrices, quickly.

## 3. The household Jacobian, the direct way (slides 13 to 28)

The chain rule (slides 13 to 23) needs the household Jacobians, ``J^{A,r}_{t,s} = \partial A_t / \partial r_s``: how the capital households bring into ``t`` responds to the interest rate at ``s``. The direct way raises ``r_s`` by a little and runs the whole household block again, once for each ``s``:
"""

# ╔═╡ 20dac4af-386f-52b2-aade-b2170858d8ce
source("jacobian_direct")

# ╔═╡ ae48bb0a-fec9-5c5e-807b-516df8b1ecef
md"""
## 4. The fake news algorithm (slides 29 to 31)

The fake news algorithm gets the same matrix from **one** backward pass. News at date ``s`` that the interest rate will be higher affects households at ``t < s`` only through how far away the news is, ``s - t``. So one pass with the news at the last date ``T`` gives the response to news at every distance. Then:

1. ``y_u``: how today's saving moves with news ``u`` periods ahead, and ``\mathcal{D}_u``: how tomorrow's distribution moves
2. expectation vectors ``\mathcal{E}_k``: what a household will hold ``k`` periods from now, from the steady state alone
3. the fake news matrix: ``F_{0,s} = y_s`` and ``F_{t,s} = \mathcal{E}_{t-1} \cdot \mathcal{D}_s``
4. add up along the diagonals: ``J_{t,s} = F_{t,s} + J_{t-1,s-1}``
"""

# ╔═╡ b38f3919-fa91-5377-8a75-98b5af0eb5ea
source("jacobian_fake_news")

# ╔═╡ 67b1ff48-dfac-5426-bfde-dc9590edf3bd
source("expectation_step")

# ╔═╡ 474548c5-7f0b-5b46-9189-9aa903f6b024
md"""
Both ways, on a horizon of ``T_{\text{short}}`` years. Edit it: the direct way grows with ``T^2``, the fake news algorithm much more slowly.
"""

# ╔═╡ dd1c546c-74b6-50d6-bee0-f14e99ad9007
T_short = 100

# ╔═╡ 5bf7b726-bdb7-565f-b3c5-741e8b45bd80
jac_race = let
    jacobian_direct(ss, 5); jacobian_fake_news(ss, 5)          # compile first
    t_direct = @elapsed J_d = jacobian_direct(ss, T_short)
    t_fake = @elapsed J_f = jacobian_fake_news(ss, T_short)
    (; t_direct, t_fake, speedup = t_direct / t_fake,
       largest_difference = maximum(abs, J_d - J_f), largest_entry = maximum(abs, J_d))
end

# ╔═╡ f05e3d50-cb23-5c0f-a1a4-9be4deb4ff19
md"""
The two matrices agree to about ``10^{-5}`` of the largest entry: the difference is the step ``h`` of the numerical derivative, not the algorithm.

From now on, the horizon is ``T = 300``, and only the fake news algorithm.
"""

# ╔═╡ 78f2a292-0d64-505e-9203-7a8112454db3
T = 300

# ╔═╡ 5e6faa19-af41-5663-b753-9f3cd5ec86b4
J = ssj_jacobians(ss, T)

# ╔═╡ 96d56080-e7e4-51b8-a14d-83bd94b295b1
md"""
Slide 29's picture: columns of ``J^{A,r}``. A rise in the interest rate at ``s``, known from ``t = 1``. Before ``s``, households start saving in anticipation; at ``s`` the extra interest income jumps assets up; afterwards the extra wealth is slowly spent.
"""

# ╔═╡ f2bcfbf1-b4f6-5650-86d1-f91cfa256140
let cols = (1, 26, 51, 76, 101), t = 1:150
    p = plot(xlabel = "date t", ylabel = "∂A(t) / ∂r(s)", legend = :topright, linewidth = 2.5)
    for s in cols
        plot!(p, t, J.JAr[t, s]; label = "s = $s")
    end
    p
end

# ╔═╡ ed1d3c72-bd27-55c5-bae6-a81cbe128f90
md"""
## 5. The chain rule (slides 13 to 23)

The firm block is static, so its Jacobians are diagonal, and the chain rule is two matrix products:

```math
H_K = J^{A,r} J^{r,K} + J^{A,w} J^{w,K} - I, \qquad H_Z = J^{A,r} J^{r,Z} + J^{A,w} J^{w,Z}.
```
"""

# ╔═╡ 4bba3106-f504-56c4-95ae-767590d67efe
source("ssj_jacobians")

# ╔═╡ 75cb8001-436c-50f8-9ea1-1a1ff8943a48
md"""
## 6. The linear impulse response (slide 32)

Week 7's MIT shock: ``\log Z_1 = \varepsilon``, then ``\log Z_t = \rho_Z \log Z_{t-1}``. To first order ``dZ_t = \log Z_t``, and the response is one linear solve:
"""

# ╔═╡ ac7ef63f-5e0c-5272-9b8c-7cbe78e0b7ea
source("linear_irf")

# ╔═╡ e924c8b7-0adc-57e3-8d6b-8522f149f9ff
Z = mit_shock_path(T)

# ╔═╡ 22a9f07b-037e-5da2-94c7-e1970b0a4679
dK = linear_irf(J, log.(Z))

# ╔═╡ 1c359207-8237-593c-ab49-6c4135835852
md"""
## 7. The non-linear transition: shooting against Newton (slides 33 and 34)

**Shooting (week 7).** Move the guess part of the way to what households supply, ``K \leftarrow K + \omega H``. Many cheap iterations.
"""

# ╔═╡ b887871e-0618-56dd-a20e-522cdfe53b5f
source("solve_shooting")

# ╔═╡ 75a2ba62-68c9-508e-a6af-d4d8d6a5d2eb
md"""
**Quasi-Newton.** Use the steady state's ``H_K`` for every step, ``K^{j+1} = K^j - H_K^{-1} H(Z, K^j)``. Each iteration costs the same as one shooting iteration; there are far fewer.
"""

# ╔═╡ 3aa82d76-7f3f-5cce-915b-65841aef076e
source("solve_newton")

# ╔═╡ b468ce97-af65-5e48-848d-ac337dfd82c4
race_A = let
    Z5 = mit_shock_path(5)                                     # compile first
    J5 = ssj_jacobians(ss, 5); solve_shooting(ss, Z5); solve_newton(ss, Z5, J5); linear_irf(J5, log.(Z5))
    t_shoot = @elapsed sh = solve_shooting(ss, Z)
    t_jac = @elapsed ssj_jacobians(ss, T)
    t_linear = @elapsed linear_irf(J, log.(Z))
    t_newton = @elapsed nw = solve_newton(ss, Z, J)
    (; sh, nw, t_shoot, t_jac, t_linear, t_newton)
end

# ╔═╡ 9d3d2fe2-213f-53e4-8686-918ad0cbbb83
md"""
| method | iterations | seconds |
|---|---:|---:|
| shooting (week 7, ``\omega = 0.2``) | $(race_A.sh.iterations) | $(@sprintf("%.3f", race_A.t_shoot)) |
| Jacobians ``H_K``, ``H_Z`` (once) | | $(@sprintf("%.3f", race_A.t_jac)) |
| linear response | | $(@sprintf("%.4f", race_A.t_linear)) |
| quasi-Newton | $(race_A.nw.iterations) | $(@sprintf("%.3f", race_A.t_newton)) |

Shooting and quasi-Newton paths differ by at most $(@sprintf("%.1e", maximum(abs, race_A.sh.K - race_A.nw.K))): the same solution.
"""

# ╔═╡ c333b697-ad15-5ce4-8c50-14cf34713b74
md"""
The distance to the solution at each iteration. Shooting closes a fixed fraction of the gap each time; Newton squares it.
"""

# ╔═╡ 97d37e5b-1ec5-5b78-8ccd-fb3bbaab8059
plot([race_A.sh.history, race_A.nw.history]; yscale = :log10, label = ["shooting" "quasi-Newton"],
     xlabel = "iteration", ylabel = "max |A - K|", linewidth = 2.5, markershape = [:none :circle])

# ╔═╡ 99bc7479-c5e5-51bf-88d2-3f81dbf7e076
md"""
All three answers, as percentage deviations of capital from the steady state:
"""

# ╔═╡ 98c0e432-e11c-5ced-880a-a717b16548d1
let t = 1:100, pct(K) = 100 .* (K[t] ./ ss.Ea .- 1)
    plot(t, pct(race_A.sh.K); label = "shooting", linewidth = 2.5, xlabel = "t", ylabel = "capital K (%)")
    scatter!(t[1:4:end], pct(race_A.nw.K)[1:4:end]; label = "quasi-Newton", markerstrokewidth = 0)
    plot!(t, 100 .* dK[t] ./ ss.Ea; label = "linear", linestyle = :dash, linewidth = 2, color = :black)
end

# ╔═╡ 018a4b9d-d78d-5602-9ed2-b68e2988d5df
md"""
## 8. Your turn: bigger and more persistent shocks

Once ``J`` exists, a new shock costs one linear solve, or a few Newton steps. Edit the shock and its persistence. The non-linear path is divided by ``\varepsilon``, so if the economy were linear it would lie on the dashed line.
"""

# ╔═╡ 42214c9e-9817-5ca4-a222-a9025cfb425c
ε_shock = 0.10

# ╔═╡ 34f6c69e-8719-5aa5-a3b3-39687626654c
ρ_Z = 0.9

# ╔═╡ 21c2a24a-1893-5b83-82ef-1b4ed5740e68
let Zε = mit_shock_path(T; ε = ε_shock, ρ_Z), t = 1:100
    nw = solve_newton(ss, Zε, J)
    lin = linear_irf(J, log.(Zε))
    gap = 100 * maximum(abs, ss.Ea .+ lin - nw.K) / maximum(abs, nw.K .- ss.Ea)
    p = plot(t, (nw.K[t] ./ ss.Ea .- 1) ./ ε_shock; label = "non-linear", linewidth = 2.5, xlabel = "t",
             ylabel = "(K / steady-state K - 1) / ε", title = @sprintf("Newton: %d iterations; linear error %.1f%% of the peak", nw.iterations, gap))
    plot!(p, t, lin[t] ./ ss.Ea ./ ε_shock; label = "linear", linestyle = :dash, linewidth = 2, color = :black)
end

# ╔═╡ 2d0f0c5d-29e9-52fe-86d1-eb8469827017
md"""
# Part B: continuous time

## 9. The growth model (slides 45, 49 and 57)

```math
\rho V(k) = \max_c \; u(c) + V'(k) \big( F(k) - \delta k - c \big), \qquad u(c) = \frac{c^{1-\gamma}}{1-\gamma}, \quad F(k) = A k^{\alpha},
```

with ``\gamma = 2``, ``\alpha = 0.3``, ``\delta = 0.05``, ``\rho = 0.05``, ``A = 1``, on ``I = 1{,}000`` equally spaced points between ``0.001 k^*`` and ``2 k^*``. The steady state has ``F'(k^*) = \rho + \delta``.
"""

# ╔═╡ d826032d-4e57-5eb2-98f6-14e99c578d81
m = Growth()

# ╔═╡ 116e65c4-ba67-52ac-ac1c-b05bc27348d9
steady_state_capital(m)

# ╔═╡ dbf17912-7afc-5d60-8ba8-a51eac8de55a
md"""
## 10. The upwind scheme (slides 58 to 64)

Forward and backward differences of ``V`` each give a consumption ``c = (V')^{-1/\gamma}`` and a saving ``s = F(k) - \delta k - c``. Use the forward difference where saving is positive, the backward one where it is negative, and zero saving in between:
"""

# ╔═╡ 0a08e0e7-6f88-5a98-a8a8-f4797ee72053
source("upwind")

# ╔═╡ f8baedac-e6d8-5f4b-86fe-e8db89da6d0f
md"""
## 11. The explicit method (slides 68 and 69)

At each iteration: the policy from ``\mathbf{V}^n``, the HJB discrepancy at each grid point, and a direct update,

```math
R_i^n = u(c_i^n) + (V^n)'(k_i)\, s_i^n - \rho V_i^n, \qquad V_i^{n+1} = V_i^n + h R_i^n .
```
"""

# ╔═╡ 6941f6a8-b22f-59db-9d2b-eab16a1aa4c2
source("hjb_residual")

# ╔═╡ 786b8f52-a42e-5637-afff-1c32ce7ac989
source("hjb_explicit")

# ╔═╡ ee459a97-aa67-505d-947f-d30a75a1fc82
md"""
Stability needs a small step, roughly ``h \le \Delta k / \max_i |s_i|`` (the CFL condition):
"""

# ╔═╡ 7ea98cfb-4493-513a-8182-0a867ae8a9f9
source("cfl_step")

# ╔═╡ 27da398a-0f24-5986-8588-da9e446c7266
md"""
## 12. The implicit method (slides 65 to 67 and 70 to 72)

Hold the policy fixed and put the new values on the right:

```math
\Big[ \Big( \rho + \frac{1}{h} \Big) \mathbf{I} - \mathbf{A}^n \Big] \mathbf{V}^{n+1} = \mathbf{u}^n + \frac{1}{h} \mathbf{V}^n .
```

``\mathbf{A}^n`` is tridiagonal: each row has the drift to the point below, the point above, and minus their sum on the diagonal.
"""

# ╔═╡ 4fa482f3-04db-53e2-a3f8-afdd04ac3863
source("drift_matrix")

# ╔═╡ c467a463-ffe7-53cd-abfe-29756916b76c
source("hjb_implicit")

# ╔═╡ 08e687c7-c0dd-57a1-85f4-16496671ce9d
md"""
## 13. The race, and the same answer

Both methods start from the same guess and stop when the largest ``|R_i^n|`` is below ``10^{-6}``:
"""

# ╔═╡ 4cecf63d-6eb9-5ea8-9c00-03b6e023fa43
race_B = let
    hjb_explicit(Growth(I = 20)); hjb_implicit(Growth(I = 20))   # compile first
    t_explicit = @elapsed ex = hjb_explicit(m)
    t_implicit = @elapsed im = hjb_implicit(m)
    (; ex, im, t_explicit, t_implicit)
end

# ╔═╡ 357b1948-264e-59a3-8624-217993d1a1b9
md"""
| method | step ``h`` | iterations | seconds |
|---|---:|---:|---:|
| explicit | $(@sprintf("%.2e", race_B.ex.h)) | $(race_B.ex.iterations) | $(@sprintf("%.3f", race_B.t_explicit)) |
| implicit | $(@sprintf("%.0f", race_B.im.h)) | $(race_B.im.iterations) | $(@sprintf("%.4f", race_B.t_implicit)) |

Largest difference in ``V``: $(@sprintf("%.1e", maximum(abs, race_B.ex.V - race_B.im.V))); in ``c``: $(@sprintf("%.1e", maximum(abs, race_B.ex.c - race_B.im.c))). The implicit method is about $(round(Int, race_B.t_explicit / race_B.t_implicit)) times faster.
"""

# ╔═╡ 8fce20e2-b5ef-5101-9249-91fd4477312f
md"""
The residual at each iteration (both axes on a log scale):
"""

# ╔═╡ 5190fc1c-e5bf-5e09-bfa7-3a8e83c3b7b3
plot([race_B.ex.history, race_B.im.history]; xscale = :log10, yscale = :log10, label = ["explicit" "implicit"],
     xlabel = "iteration", ylabel = "max |R|", linewidth = 2.5, markershape = [:none :circle])

# ╔═╡ af00940b-5acd-5643-bb27-16db1be0815c
md"""
**What the solution looks like.** Explicit (line) and implicit (dots) on top of each other. Saving is positive below ``k^*``, negative above, and zero at ``k^*``, where consumption is ``F(k^*) - \delta k^*``.
"""

# ╔═╡ fa395464-28c5-50be-abe8-6c9f30ebc4f1
let ex = race_B.ex, im = race_B.im, k̄ = steady_state_capital(m), idx = 1:25:m.I
    panel(title, x, y) = begin
        p = plot(ex.k, x; title, label = "explicit", linewidth = 2.5, xlabel = "capital k")
        scatter!(p, im.k[idx], y[idx]; label = "implicit", markersize = 3, markerstrokewidth = 0)
        vline!(p, [k̄]; label = "k*", linestyle = :dot, color = :black)
    end
    plot(panel("value V(k)", ex.V, im.V), panel("consumption c(k)", ex.c, im.c),
         panel("saving s(k)", ex.s, im.s); layout = (1, 3), size = (1000, 330), legend = false)
end

# ╔═╡ 1fbf8e91-5fef-5448-bb49-bc5792c79cbf
md"""
The saving policy is ``\dot{k} = s(k)``: follow it from below and from above ``k^*``.
"""

# ╔═╡ 945f2109-bdc3-5fb2-926c-fbc8ce5721da
source("capital_path")

# ╔═╡ 27119478-afd2-57f3-82c0-c15fceef6994
let k̄ = steady_state_capital(m), p = plot(xlabel = "time t", ylabel = "capital k(t)", linewidth = 2.5)
    for share in (0.25, 1.75)
        t, k = capital_path(race_B.im, share * k̄)
        plot!(p, t, k; label = "k(0) = $share k*", linewidth = 2.5)
    end
    hline!(p, [k̄]; label = "k*", linestyle = :dot, color = :black)
end

# ╔═╡ c6a95066-a337-526f-a726-c5f7995b8535
md"""
## 14. Your turn: grid size and step size

**Grid size.** A finer grid makes ``\Delta k`` smaller, so the explicit step must shrink with it, and the number of iterations grows. The implicit method does not care. Edit the grid sizes:
"""

# ╔═╡ 3fc58bb1-be57-5813-b647-d211c68c748d
grid_sizes = [250, 500, 1000, 2000]

# ╔═╡ 26bbf154-861c-5f9a-9b81-2b336f2bc183
let rows = map(grid_sizes) do I
        mI = Growth(; I)
        t_ex = @elapsed ex = hjb_explicit(mI)
        t_im = @elapsed im = hjb_implicit(mI)
        "| $I | $(ex.iterations) | $(@sprintf("%.3f", t_ex)) | $(im.iterations) | $(@sprintf("%.4f", t_im)) |"
    end
    Markdown.parse("| ``I`` | explicit: iterations | seconds | implicit: iterations | seconds |\n|---:|---:|---:|---:|---:|\n" *
                   join(rows, "\n"))
end

# ╔═╡ 61427dd2-b6ed-55b5-92d2-57e733785dd9
md"""
**Step size.** Multiply the explicit step by `h_factor`. Somewhere between 3 and 5 it blows up. The implicit step can be anything; edit `h_implicit` and watch the iterations.
"""

# ╔═╡ 97dc0924-20ef-5d06-9add-a8d429975a90
h_factor = 5

# ╔═╡ 101f60d9-26cc-5c94-8802-ad36681342d2
let sol = hjb_explicit(m; h = h_factor * cfl_step(m))
    (; converged = sol.converged, iterations = sol.iterations, last_residual = sol.history[end])
end

# ╔═╡ 12d9883b-37c9-5e0c-8f26-7f317356be05
h_implicit = 10.0

# ╔═╡ 24800788-0232-5bdd-9578-ae19bcf823f4
hjb_implicit(m; h = h_implicit).iterations

# ╔═╡ 595c5480-45eb-579a-8f00-b2a8dfab22d4
md"""
## 15. Try

1. **Part A.** Set `T_short = 200`. How much longer does the direct Jacobian take? And the fake news one?
2. **Part A.** Set `ρ_Z = 0.97` and `ε_shock = 0.1`. Does the linear error grow or shrink with persistence? Why?
3. **Part A.** The Jacobian answers any shock to ``Z``. Build a shock that is announced today and arrives in 10 years, `dZ = [zeros(9); 0.01 .* 0.9 .^ (0:T-10)]`, and plot `linear_irf(J, dZ)`. When does capital start to move?
4. **Part B.** Raise ``\gamma`` to 5 with `Growth(γ = 5.0)`. Does capital converge to ``k^*`` faster or more slowly? Why?
5. **Part B.** Check the Euler equation of slides 46 and 47 on the solution: ``\dot{c}/c = (F'(k) - \delta - \rho)/\gamma``, with ``\dot{c} = c'(k)\, s(k)``. Where on the grid is the error largest?
"""

# ╔═╡ Cell order:
# ╠═64be63a1-b3e5-5987-b721-b5c2a318bb8b
# ╟─7773418a-c6c3-56ee-8b2f-854d3354f533
# ╟─83d3ec2c-605b-533e-8e7f-cc6db45064b3
# ╠═05ab4be6-c392-5875-a73b-6679e2e7e379
# ╟─0183f666-d85f-5b23-83ab-2223e5a914f9
# ╠═bf2e8a74-e820-52b6-b256-627af42ce88f
# ╠═eff2adbb-d239-526e-8b3b-fb7cb981c23a
# ╟─09507e30-a09f-5ab9-a569-87ad700fd11d
# ╠═da3b3862-33cf-5d50-8b2b-e0e576029bee
# ╟─936fad0a-860f-590f-8a13-1b8cba1298ff
# ╠═ef3011a6-96f4-5feb-a9a6-c5b07fbac6b3
# ╠═6c6603f4-ed11-5971-97fe-fd3767b45327
# ╟─959509d0-186b-5a1e-9d12-a8f696883524
# ╠═ded545ff-4c61-5baa-a3d4-845a590e1409
# ╟─a85f8454-5fe0-5c4b-a0cf-dd807f1638d4
# ╠═20dac4af-386f-52b2-aade-b2170858d8ce
# ╟─ae48bb0a-fec9-5c5e-807b-516df8b1ecef
# ╠═b38f3919-fa91-5377-8a75-98b5af0eb5ea
# ╠═67b1ff48-dfac-5426-bfde-dc9590edf3bd
# ╟─474548c5-7f0b-5b46-9189-9aa903f6b024
# ╠═dd1c546c-74b6-50d6-bee0-f14e99ad9007
# ╠═5bf7b726-bdb7-565f-b3c5-741e8b45bd80
# ╟─f05e3d50-cb23-5c0f-a1a4-9be4deb4ff19
# ╠═78f2a292-0d64-505e-9203-7a8112454db3
# ╠═5e6faa19-af41-5663-b753-9f3cd5ec86b4
# ╟─96d56080-e7e4-51b8-a14d-83bd94b295b1
# ╠═f2bcfbf1-b4f6-5650-86d1-f91cfa256140
# ╟─ed1d3c72-bd27-55c5-bae6-a81cbe128f90
# ╠═4bba3106-f504-56c4-95ae-767590d67efe
# ╟─75cb8001-436c-50f8-9ea1-1a1ff8943a48
# ╠═ac7ef63f-5e0c-5272-9b8c-7cbe78e0b7ea
# ╠═e924c8b7-0adc-57e3-8d6b-8522f149f9ff
# ╠═22a9f07b-037e-5da2-94c7-e1970b0a4679
# ╟─1c359207-8237-593c-ab49-6c4135835852
# ╠═b887871e-0618-56dd-a20e-522cdfe53b5f
# ╟─75a2ba62-68c9-508e-a6af-d4d8d6a5d2eb
# ╠═3aa82d76-7f3f-5cce-915b-65841aef076e
# ╠═b468ce97-af65-5e48-848d-ac337dfd82c4
# ╠═9d3d2fe2-213f-53e4-8686-918ad0cbbb83
# ╟─c333b697-ad15-5ce4-8c50-14cf34713b74
# ╠═97d37e5b-1ec5-5b78-8ccd-fb3bbaab8059
# ╟─99bc7479-c5e5-51bf-88d2-3f81dbf7e076
# ╠═98c0e432-e11c-5ced-880a-a717b16548d1
# ╟─018a4b9d-d78d-5602-9ed2-b68e2988d5df
# ╠═42214c9e-9817-5ca4-a222-a9025cfb425c
# ╠═34f6c69e-8719-5aa5-a3b3-39687626654c
# ╠═21c2a24a-1893-5b83-82ef-1b4ed5740e68
# ╟─2d0f0c5d-29e9-52fe-86d1-eb8469827017
# ╠═d826032d-4e57-5eb2-98f6-14e99c578d81
# ╠═116e65c4-ba67-52ac-ac1c-b05bc27348d9
# ╟─dbf17912-7afc-5d60-8ba8-a51eac8de55a
# ╠═0a08e0e7-6f88-5a98-a8a8-f4797ee72053
# ╟─f8baedac-e6d8-5f4b-86fe-e8db89da6d0f
# ╠═6941f6a8-b22f-59db-9d2b-eab16a1aa4c2
# ╠═786b8f52-a42e-5637-afff-1c32ce7ac989
# ╟─ee459a97-aa67-505d-947f-d30a75a1fc82
# ╠═7ea98cfb-4493-513a-8182-0a867ae8a9f9
# ╟─27da398a-0f24-5986-8588-da9e446c7266
# ╠═4fa482f3-04db-53e2-a3f8-afdd04ac3863
# ╠═c467a463-ffe7-53cd-abfe-29756916b76c
# ╟─08e687c7-c0dd-57a1-85f4-16496671ce9d
# ╠═4cecf63d-6eb9-5ea8-9c00-03b6e023fa43
# ╠═357b1948-264e-59a3-8624-217993d1a1b9
# ╟─8fce20e2-b5ef-5101-9249-91fd4477312f
# ╠═5190fc1c-e5bf-5e09-bfa7-3a8e83c3b7b3
# ╟─af00940b-5acd-5643-bb27-16db1be0815c
# ╠═fa395464-28c5-50be-abe8-6c9f30ebc4f1
# ╟─1fbf8e91-5fef-5448-bb49-bc5792c79cbf
# ╠═945f2109-bdc3-5fb2-926c-fbc8ce5721da
# ╠═27119478-afd2-57f3-82c0-c15fceef6994
# ╟─c6a95066-a337-526f-a726-c5f7995b8535
# ╠═3fc58bb1-be57-5813-b647-d211c68c748d
# ╠═26bbf154-861c-5f9a-9b81-2b336f2bc183
# ╟─61427dd2-b6ed-55b5-92d2-57e733785dd9
# ╠═97dc0924-20ef-5d06-9add-a8d429975a90
# ╠═101f60d9-26cc-5c94-8802-ad36681342d2
# ╠═12d9883b-37c9-5e0c-8f26-7f317356be05
# ╠═24800788-0232-5bdd-9578-ae19bcf823f4
# ╟─595c5480-45eb-579a-8f00-b2a8dfab22d4
