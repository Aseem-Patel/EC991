### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 34da9c85-2527-5279-88cd-452a52beda84
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "EC991Week10"))
    Pkg.instantiate()
    using EC991Week10, Plots, Printf, Statistics, LinearAlgebra, SparseArrays, Random
    using Markdown: Markdown, @md_str
    include(joinpath(@__DIR__, "EC991Week10", "run", "plotting.jl"))
end

# ╔═╡ 78c2691b-27ab-5830-b01e-b717d75cd633
md"""
# EC991 Week 10 lab: growth through creative destruction

**Aseem Patel, University of Essex, Autumn 2026**

This notebook follows the week 10 lecture, *Growth through Creative Destruction*, and runs the code that does what it describes. The code lives in the package `EC991Week10`, in the folder next to this notebook. Every section puts the maths first and the code underneath. Slide numbers are the lecture's.

**The one idea.** An innovation is a Poisson arrival. We can draw the date of the next one exactly, so a whole economy can be simulated one innovation at a time. With one product line the economy grows in steps. With many product lines the steps average out, and the same arrivals also move product lines between firms.

| | Part A: one product line | Part B: many product lines |
|---|---|---|
| the model | Aghion and Howitt (1992), the lecture | Klette and Kortum (2004), where the lecture ends |
| what an innovation does | replaces the single incumbent | moves one line from one firm to another |
| what we solve | research employment ``z^*`` from occupational choice | innovation by incumbents ``z`` and by entrants ``z_e`` |
| what we simulate | histories of innovation dates | firms that gain and lose lines, and an economy of lines |
| what we check | the value of an innovation, the two growth rates, the planner's welfare | growth, entry and exit, the firm-size distribution |

**Open this file in Pluto**, not as a script. Cells are reactive, each name is defined in exactly one cell, and several lines in one cell go inside `begin ... end` or `let ... end`. The figures are drawn by `run/plotting.jl` in the package, which the first cell loads.
"""

# ╔═╡ b8403cd1-a420-59f6-a56c-2a1fe570f8b3
md"""
The helper below pulls a named block out of the package source so it can be shown next to the maths. It is only for reading.
"""

# ╔═╡ 37c951ee-2ec7-5ba7-8624-7bca2245f1fe
function source(name)
    dir = dirname(pathof(EC991Week10))
    for f in readdir(dir; join = true)
        text = read(f, String)
        m = match(Regex("# >>> \\Q$name\\E\\n(.*?)# <<< \\Q$name\\E", "s"), text)
        m === nothing || return Markdown.parse("```julia\n" * m.captures[1] * "```")
    end
    error("no source block called $name")
end

# ╔═╡ f4acf08f-3bee-5155-b709-ac79efb98553
md"""
# Part A: one product line

## 1. The economy (slides 4 to 9, 57 and 58)

A mass ``L`` of individuals each work in manufacturing or in research, ``y + z = L``. One worker makes one engine, and final output is ``Y = A y^\alpha``. The best design has quality ``A_k = A_0 \gamma^k`` after ``k`` innovations. Each researcher discovers a new design at rate ``\lambda`` per year, so new designs arrive at rate ``\lambda z``.

The defaults are the lecture's example, with time in years: ``L = 100``, ``\alpha = 0.6``, ``\gamma = 1.5``, ``\lambda = 0.001`` and ``\rho = 0.06``.
"""

# ╔═╡ c1b3ae26-f141-5604-bb42-842ed2f1bed2
source("AghionHowitt")

# ╔═╡ e4cf6051-aea5-5e26-adae-7d3c6a16228c
m = AghionHowitt()

# ╔═╡ e440f09b-ce46-5a46-8282-fc0ab695af36
md"""
## 2. Prices, wages and profits (slides 17 to 36)

The buyer pays its marginal product for the ``y`` engines, ``p = \alpha A y^{\alpha - 1}``. The incumbent would like to charge the monopoly price ``w/\alpha``. It cannot charge more than the limit price ``\gamma^{1/\alpha} w``, at which the buyer is indifferent between the new engine and the old one sold at cost:

```math
p = \min\Big\{ \frac{w}{\alpha},\; \gamma^{1/\alpha} w \Big\}, \qquad \text{markup} = \frac{p}{w} = \min\Big\{ \frac{1}{\alpha},\; \gamma^{1/\alpha} \Big\} .
```

The innovation is **drastic** when the limit price does not bind, ``\gamma \ge \alpha^{-\alpha}``. Then ``w = \alpha^2 A y^{\alpha - 1}`` and the incumbent's profit is ``\pi = \frac{1 - \alpha}{\alpha}\, w y``.
"""

# ╔═╡ d21a3a03-9525-56d2-ae83-5270e5ad920a
source("pricing")

# ╔═╡ 02772c68-1fef-5baa-a92b-d63916e648ad
source("static_equilibrium")

# ╔═╡ 992c110a-ec73-5adf-9cf6-dde8a199a0e7
md"""
The lecture's two cases with ``w = 100`` and ``\alpha = 0.5``, and our economy:
"""

# ╔═╡ e03b9e8e-bb03-5c0f-bc88-220cfaee481e
let rows = map(((0.5, 1.1), (0.5, 1.5), (m.α, m.γ))) do (α, γ)
        e = AghionHowitt(; α, γ)
        @sprintf("| %.1f | %.1f | %.1f | %.1f | %.1f | %s |", α, γ, monopoly_price(e, 100), limit_price(e, 100),
                 markup(e) * 100, is_drastic(e) ? "drastic" : "non-drastic")
    end
    Markdown.parse("| ``\\alpha`` | ``\\gamma`` | monopoly price | limit price | price charged | |\n|---:|---:|---:|---:|---:|:---|\n" *
                   join(rows, "\n"))
end

# ╔═╡ aa4d6c64-d705-5396-9d70-aa74f20c205e
md"""
With 80 workers in manufacturing, one innovation multiplies the wage and the profit by ``\gamma = 1.5``. Their ratio stays at ``\pi / (w y) = (1 - \alpha)/\alpha = 2/3``.
"""

# ╔═╡ e531e5c3-99bb-5fb0-916b-0526732e415b
let before = static_equilibrium(m, 1.0, 80.0), after = static_equilibrium(m, m.γ, 80.0)
    (; wage_before = before.w, wage_after = after.w, profit_before = before.π, profit_after = after.π,
       profit_over_wage_bill = before.π / (before.w * 80))
end

# ╔═╡ f3cf1eff-e5fd-59f6-a406-daac769092ab
md"""
## 3. Innovations arrive at random (slides 8, 9, 39 and 40)

Week 9 built a Poisson process from short periods: in each period of length ``\Delta t`` an event arrives with probability ``\text{rate} \times \Delta t``. Here the rate is ``\lambda z``. There is a second way to simulate it, with no ``\Delta t``. The lecture's survival probability says how long we wait for the next innovation:

```math
\Pr(T > s) = e^{-\lambda z s} .
```

Evaluated at the random date ``T``, the right side is a uniform number between 0 and 1. So draw a uniform ``U`` and solve ``U = e^{-\lambda z T}`` for ``T``:

```math
T = -\frac{\log U}{\lambda z} .
```

Adding up such waiting times gives the dates of all the innovations on one history.
"""

# ╔═╡ 5189b4b8-c610-5a14-8441-976d79762c86
source("waiting_time")

# ╔═╡ 0a375860-91fa-5f9c-91e4-13d90ff90b2e
source("innovation_dates")

# ╔═╡ 3d6eb6fe-e110-5270-a037-c0d9db1eb6a8
md"""
With 20 researchers the rate is ``\lambda z = 0.02`` per year. Edit `arrival_rate` to change it.
"""

# ╔═╡ cf9a5aa6-2715-5d8f-a5dc-18c23782d53c
arrival_rate = 0.02

# ╔═╡ bce9c480-9b5d-5ed4-ab99-dd896d310959
plot_waiting_times(arrival_rate)

# ╔═╡ f040ab56-20b4-5850-83b3-be5266be0798
md"""
The incumbent expects to stay in business for ``1/(\lambda z)`` years:
"""

# ╔═╡ d425d89d-ced9-5a9b-85e4-d5a1de3f8e1a
let rng = Xoshiro(1), T = [waiting_time(arrival_rate, rng) for _ in 1:100_000]
    rows = map((10, 50, 100)) do s
        @sprintf("| %d | %.3f | %.3f |", s, mean(T .> s), exp(-arrival_rate * s))
    end
    Markdown.parse(@sprintf("Mean waiting time: %.1f years simulated, %.1f from the formula.\n\n", mean(T), 1 / arrival_rate) *
                   "| ``s`` | share with ``T > s`` | ``e^{-\\lambda z s}`` |\n|---:|---:|---:|\n" * join(rows, "\n"))
end

# ╔═╡ e364429f-b4ed-5797-bf4f-17a295cfe300
md"""
## 4. The value of an innovation (slides 38 to 46)

A blueprint pays ``\pi`` per year until the next innovation. Discount the profits at ``\rho`` and weight them by the probability of still being the incumbent:

```math
V = \int_0^\infty e^{-\rho s}\, e^{-\lambda z s}\, \pi \, ds = \frac{\pi}{\rho + \lambda z} .
```

The simulation does the same thing one history at a time. Draw the date ``T`` at which the incumbent is displaced, and add up the discounted profits earned until then:

```math
\int_0^T e^{-\rho s} \pi \, ds = \frac{\pi}{\rho}\big(1 - e^{-\rho T}\big) .
```

The average across histories is ``V``.
"""

# ╔═╡ 643513ae-76d3-5462-854c-1c844b295f7e
source("innovation_value")

# ╔═╡ 7291918d-132b-59d2-9105-56ff751167ab
source("discounted_profits")

# ╔═╡ 652a54a2-b95a-59a8-b8a0-165060f7802c
md"""
The lecture's example: profits of 100 per year, ``\rho = 0.05`` and a displacement rate of ``0.10``.
"""

# ╔═╡ d7eb86ec-1a7c-57c3-9ca2-37172e9ca07c
let d = discounted_profits(100, 0.05, 0.10)
    (; simulated = mean(d), standard_error = std(d) / sqrt(length(d)), formula = innovation_value(100, 0.05, 0.10),
       never_displaced = 100 / 0.05)
end

# ╔═╡ 5e144dac-25e1-5f55-9c00-5d3b31c6c500
md"""
## 5. Who does research? (slides 48 to 58)

An individual is indifferent between the two occupations when the wage equals the expected payoff from research, ``w_k = \lambda V_{k+1}``. The next incumbent's profit is ``\pi_{k+1} = \varphi\, w_k (L - z)`` with ``\varphi = \frac{1 - \alpha}{\alpha} \gamma``, so the return to research relative to the wage is

```math
\mathcal{R}(z) = \frac{\lambda V_{k+1}}{w_k} = \frac{\lambda \varphi (L - z)}{\rho + \lambda z} .
```

It falls with ``z`` for two reasons: fewer engines are sold, and the next innovation arrives sooner. Setting ``\mathcal{R}(z) = 1`` gives

```math
z^* = \max\Big\{ 0,\; \frac{\varphi L - \rho/\lambda}{1 + \varphi} \Big\} .
```

The code also finds ``z^*`` by bisection on ``\mathcal{R}(z) = 1``, which needs no formula.
"""

# ╔═╡ 1c0c31d2-0331-5b1b-b77b-baaa9161fe4e
source("research_return")

# ╔═╡ b3a06246-6cb7-5782-bc0b-4765f74d4c4f
source("research_employment")

# ╔═╡ 1812b33f-6493-5ab3-b0d4-429a24971bde
source("solve_research")

# ╔═╡ 143936d8-d53a-56ad-8e01-745c98973420
z_star = research_employment(m)

# ╔═╡ 84ea8807-c660-5e8d-9097-5d5529d7b677
let (z, history) = solve_research(m)
    (; formula = z_star, bisection = z, steps = length(history))
end

# ╔═╡ 04f0ffd5-7fd7-5494-8736-e3043b3c418c
plot_research_return(m)

# ╔═╡ 65dd81b7-2562-5c02-bb21-5877f9d812b8
let rows = map(0:10:40) do z
        R = research_return(m, z)
        @sprintf("| %d | %d | %.2f | %s |", z, m.L - z, R, R > 1.005 ? "research" : R < 0.995 ? "manufacturing" : "indifferent")
    end
    Markdown.parse("| ``z`` | ``L - z`` | ``\\mathcal{R}(z)`` | preferred occupation |\n|---:|---:|---:|:---|\n" * join(rows, "\n"))
end

# ╔═╡ 819a0b4e-d2c5-5af4-bf62-9af2b8f38f17
md"""
At ``z^*`` the wage equals ``\lambda`` times the value of the next blueprint, whatever the level of ``A``:
"""

# ╔═╡ 7f7413f3-99c6-59b2-8641-32c31a47d6b1
let s = static_equilibrium(m, 1.0, m.L - z_star), V = innovation_value(m.γ * s.π, m.ρ, m.λ * z_star)
    (; wage = s.w, λ_times_V = m.λ * V)
end

# ╔═╡ 756ea1ec-4505-5151-8ce7-ecde0c61e468
md"""
## 6. Growth comes in steps (slides 59 to 62, 71 and 72)

Output is ``Y_t = Y_0 \gamma^{N_t}``, where ``N_t`` counts the innovations up to ``t``. It is flat between innovations and jumps by the factor ``\gamma`` at each one. Two growth rates follow, and they differ:

```math
\frac{\mathbb{E}[\log Y_t] - \log Y_0}{t} = \lambda z \log \gamma, \qquad \frac{\log \mathbb{E}[Y_t] - \log Y_0}{t} = \lambda z (\gamma - 1) .
```

The first is expected log growth, ``g``. The second is the growth rate of expected output, which is what matters for welfare when utility is linear. An innovation adds ``\log \gamma`` to the log of output and the fraction ``\gamma - 1`` of output to its level, and ``\gamma - 1 > \log \gamma``.
"""

# ╔═╡ 8dc521d1-e4be-54e4-8224-8b9fb8d4043b
source("growth_rate")

# ╔═╡ 53388f9a-6f9a-5ce6-852c-80b2a19fba0c
source("innovation_counts")

# ╔═╡ a97b8a45-6438-5e6d-9593-eb623e5855d5
plot_growth_paths(m)

# ╔═╡ 87ffe660-820b-55fd-b24f-011d9c58ff0a
md"""
Over 100 years, across 100,000 histories:
"""

# ╔═╡ e64b46d0-2105-5cb9-bf7b-d85b967e182e
let N = innovation_counts(m.λ * z_star, 100.0; paths = 100_000)
    (; innovations = mean(N), mean_of_log_Y = mean(N) * log(m.γ) / 100, formula_log = growth_rate(m),
       log_of_mean_Y = log(mean(m.γ .^ N)) / 100, formula_level = expected_output_growth(m, z_star))
end

# ╔═╡ 684ceffc-e5ea-5224-8227-890d31012845
md"""
**Growth and turnover.** Every innovation displaces the incumbent, so the turnover rate is ``\lambda z^*`` and ``g = \log \gamma / \mathbb{E}[T]``: with ``\mathbb{E}[T] = 50`` years, ``g = \log(1.5)/50 = 0.81\%``.

## 7. Your turn: what moves growth? (slides 63 to 67)

Edit the parameters of `my_economy`.
"""

# ╔═╡ afcdb36a-e000-5f3e-a27b-87687874848c
my_economy = AghionHowitt(L = 100.0, α = 0.6, γ = 1.5, λ = 0.001, ρ = 0.06)

# ╔═╡ ea5079ba-dc1c-50a4-8aa2-4b9b4a9e0bc8
let z = research_employment(my_economy)
    (; drastic = is_drastic(my_economy), φ = profit_ratio(my_economy), z_star = z, growth = growth_rate(my_economy),
       years_as_incumbent = 1 / (my_economy.λ * z))
end

# ╔═╡ b22b3cc3-384b-5553-9704-34b2e2ccb680
md"""
One change at a time from the baseline. A larger step ``\gamma`` raises growth twice: each innovation is bigger and more people do research. A larger population raises the share of the population in research, the scale effect.
"""

# ╔═╡ f2465bc0-1b3a-552c-be8d-b159211a958f
let cases = (("baseline", m), ("larger step, γ = 1.6", AghionHowitt(γ = 1.6)),
             ("better research, λ = 0.0012", AghionHowitt(λ = 0.0012)), ("more patient, ρ = 0.05", AghionHowitt(ρ = 0.05)),
             ("smaller population, L = 80", AghionHowitt(L = 80.0)), ("higher markup, α = 0.5", AghionHowitt(α = 0.5)))
    rows = map(cases) do (name, e)
        z = research_employment(e)
        @sprintf("| %s | %.1f | %.1f%% | %.2f%% |", name, z, 100z / e.L, 100 * growth_rate(e))
    end
    Markdown.parse("| | ``z^*`` | research share | growth per year |\n|:---|---:|---:|---:|\n" * join(rows, "\n"))
end

# ╔═╡ 753ee7e5-9835-540c-9aa1-809f15a46643
md"""
## 8. The planner (slides 69 to 77)

With a constant number ``z`` of researchers, expected productivity grows at ``\lambda z (\gamma - 1)``, so expected lifetime utility is

```math
U(z) = \mathbb{E}_0 \int_0^\infty e^{-\rho t} A_t (L - z)^\alpha \, dt = \frac{A_0 (L - z)^\alpha}{\rho - \lambda z (\gamma - 1)} .
```

More research lowers consumption today and raises the growth rate of expected consumption. The planner's choice is

```math
z^{SP} = \max\Big\{ 0,\; \frac{L - \alpha \rho / b}{1 - \alpha} \Big\}, \qquad b = \lambda (\gamma - 1) .
```

The simulation checks ``U(z)`` directly: on each history, consumption is constant between innovations, so its discounted sum is exact.
"""

# ╔═╡ 9c4ea666-a1e3-59ac-99b7-3a26b489057b
source("welfare")

# ╔═╡ 05b427e9-8ebc-5b4d-acfd-c0f8a234d9a0
source("planner_research")

# ╔═╡ ad19a273-944b-50b1-b6dd-abb322da615f
source("discounted_consumption")

# ╔═╡ 85d0d955-4ac6-5500-9750-d0136da80ba3
z_planner = planner_research(m)

# ╔═╡ 57523829-a5b6-5f53-8b47-2fa4edfcd93b
plot_welfare(m)

# ╔═╡ 99e5bf10-c7e3-5f44-90a8-b8e448840623
let rows = map((0.0, 20.0, 50.0, 70.0)) do z
        U = discounted_consumption(m, z)
        @sprintf("| %.0f | %.2f | %.2f | %.2f |", z, welfare(m, z), mean(U), std(U) / sqrt(length(U)))
    end
    Markdown.parse("| ``z`` | ``U(z)``, formula | simulated | standard error |\n|---:|---:|---:|---:|\n" * join(rows, "\n"))
end

# ╔═╡ 32805485-2aa7-578b-a0bf-c942d6d68f4e
md"""
The market does too little research here: ``z^* = 20`` against ``z^{SP} = 70``. It need not. The entrant ignores the profits the previous incumbent loses, and with a small step ``\gamma`` this business-stealing effect dominates. The two lines cross near ``\gamma = 1.39``:
"""

# ╔═╡ 832a0718-58de-5871-aa23-18f6c9dda52f
plot_private_social(m)

# ╔═╡ 4e02ed69-3eac-5ec2-86b0-21c3567aa231
let e = AghionHowitt(γ = 1.375)
    (; drastic = is_drastic(e), market = research_employment(e), planner = planner_research(e))
end

# ╔═╡ 6271a54e-7afd-59cc-a7de-9940a9f9fe5e
md"""
# Part B: many product lines

## 9. From one product line to many (slides 78, 79, 82 and 83)

Read the note `week10_klette_kortum.html` first. It sits next to this notebook and derives, step by step, every equation that Part B uses. Each of its sections names the function that computes it. This section is a summary.

In Part A an innovation and the exit of a firm are the same event. Klette and Kortum (2004) separate them. There is a unit mass of product lines ``j \in [0, 1]``, and a **firm** is the set of lines it currently produces. Its size is its number of lines ``n``. An innovation takes one line from one firm and gives it to another.

**Production.** Final output combines all the lines, ``\log Y = \int_0^1 \log y_j \, dj``. With this aggregator the buyer spends the same amount on every line: ``p_j y_j = Y``. The producer of line ``j`` has productivity ``A_j`` and uses labour only, ``y_j = A_j \ell_j``, so its marginal cost is ``w / A_j``.

**Innovation and pricing.** An innovation on line ``j`` multiplies ``A_j`` by ``\gamma > 1``, as in Part A. The previous producer can still produce with ``A_j / \gamma``, at marginal cost ``\gamma w / A_j``. The new producer charges this limit price. Its cost is the share ``1/\gamma`` of sales, so on every line

```math
\text{profit} = \pi Y, \quad \pi = 1 - \frac{1}{\gamma}, \qquad \text{labour} = \frac{1}{\gamma \omega}, \quad \omega = \frac{w}{Y} .
```

Three letters change meaning from Part A:

| | Part A | Part B |
|---|---|---|
| ``z`` | number of researchers | innovation rate per line of an incumbent firm |
| ``\pi`` | profit of the incumbent, in units of output | profit on a line as a share of its sales |
| ``y`` | manufacturing employment, the number of engines | ``y_j``, output of line ``j`` |

The defaults, with time in years: ``L = 1``, ``\gamma = 1.25``, ``\rho = 0.05``, ``\zeta = 20``, ``\eta = 2`` and ``\psi = 2``. The last three are research costs, defined next.
"""

# ╔═╡ 68478520-d4e1-54f3-a785-fb3548a98c2e
source("KletteKortum")

# ╔═╡ 04425539-940a-5096-a7cd-39943e2c283c
source("profit_share")

# ╔═╡ 7dff31ed-116c-58c3-9a3d-3f9d0a85d264
k = KletteKortum()

# ╔═╡ 9d16526f-5c17-5468-8832-59ea6b4eda3a
md"""
## 10. Incumbents, entrants and creative destruction

**Incumbents.** A firm with ``n`` lines that hires ``\zeta n z^\eta`` researchers, with ``\eta > 1``, innovates at rate ``n z``. ``z`` is its innovation rate per line. Each innovation lands on a line drawn at random from all the lines, improves it, and adds it to the firm.

**Entrants.** New firms have no line. An entry rate ``z_e`` needs ``\psi z_e`` researchers, and each entrant starts with one line, also drawn at random.

**Creative destruction.** A given line is hit by incumbents at rate ``z`` and by entrants at rate ``z_e``. So its producer is displaced at rate

```math
x = z + z_e .
```

This is Part A's ``\lambda z``. A firm with ``n`` lines therefore moves as follows:

```math
n \to n + 1 \ \text{ at rate } n z, \qquad n \to n - 1 \ \text{ at rate } n x .
```

A firm that loses its last line exits.

## 11. The balanced growth path

**Households** have log utility, so on a balanced growth path ``r - g = \rho``.

**The firm.** Let ``V_t(n)`` be the value of a firm with ``n`` lines. Its Bellman equation has the profit, the research cost, the gain of a line and the loss of a line:

```math
r V_t(n) - \dot{V}_t(n) = \max_{z \ge 0} \Big\{ n \pi Y_t - \zeta w_t\, n z^\eta + n z \big[ V_t(n+1) - V_t(n) \big] \Big\} + n x \big[ V_t(n-1) - V_t(n) \big] .
```

Every term is proportional to ``n``. Guess ``V_t(n) = n\, v\, Y_t``, with ``v`` the value of one line relative to output. Dividing by ``n Y_t`` and using ``r - g = \rho``:

```math
\rho v = \pi - x v + \max_{z \ge 0} \big\{ z v - \zeta \omega z^\eta \big\} .
```

**Four conditions** pin down ``(\omega, v, z, z_e)``:

| | condition | gives |
|---|---|---|
| incumbents' research | ``v = \zeta \omega \eta z^{\eta - 1}`` | ``z`` given ``v / \omega`` |
| free entry | ``v = \psi \omega`` | ``z = \big( \psi / (\zeta \eta) \big)^{1/(\eta - 1)}`` |
| value of a line | ``v (\rho + z_e) = \pi - \zeta \omega z^\eta`` | ``z_e = \pi / (\psi \omega) - z / \eta - \rho`` |
| labour market | ``L = \frac{1}{\gamma \omega} + \zeta z^\eta + \psi z_e`` | ``\omega = 1 / (L + \rho \psi)`` |

**Growth.** Over a short period ``dt`` a share ``x\, dt`` of the lines climbs one rung, so average log quality rises by ``x \log \gamma \, dt``:

```math
g = x \log \gamma = (z + z_e) \log \gamma .
```
"""

# ╔═╡ 12897fd0-93bb-5ab4-9c4a-a367626dafb4
source("incumbent_intensity")

# ╔═╡ 06880aa8-cc88-531f-94fe-e2ed3ad3d03d
source("solve_bgp")

# ╔═╡ 09e071e0-03f5-52c6-83ba-4c63401c0375
b = solve_bgp(k)

# ╔═╡ 2311bc6d-d7db-56f1-8611-18a608ac32f5
md"""
The Bellman equation holds, the labour market clears, and research spending is the same share of sales at every size, ``\zeta \omega z^\eta``:
"""

# ╔═╡ 72d0f650-9012-5d9b-b7f0-f5b218fb930e
(; bellman_residual = bellman_residual(k, b), labour_used = sum(b.labour), research_over_sales = k.ζ * b.ω * b.z^k.η,
   years_between_owners = 1 / b.x, growth_from_entrants = b.z_e / b.x)

# ╔═╡ a27c0243-daec-5875-948f-648f55df3243
md"""
## 12. Is the value really linear in size?

The guess ``V(n) = n v Y`` can be checked without assuming it. Write ``V_n`` for the value of a firm with ``n`` lines relative to output, with ``V_0 = 0``, and take ``\omega`` and ``x`` from section 11:

```math
\rho V_n = \max_{z} \Big\{ n \pi - \zeta \omega\, n z^\eta + n z \big( V_{n+1} - V_n \big) \Big\} + n x \big( V_{n-1} - V_n \big) .
```

This is week 9's ``\rho \mathbf{V} = \mathbf{u} + \mathbf{A} \mathbf{V}`` with the number of lines as the state. Row ``n`` of ``\mathbf{A}`` has the rate ``n z_n`` of moving up and the rate ``n x`` of moving down. The first-order condition gives ``z_n`` from ``V_{n+1} - V_n``, and the implicit method does the rest.
"""

# ╔═╡ 4d7c620b-207a-5b9d-bd09-022cd7997782
source("size_generator")

# ╔═╡ b0aab781-36d4-5324-8e8d-e2fe0709a4e7
md"""
The matrix for sizes 1 to 5. Row 1 sums to ``-x``: a firm with one line that loses it is gone.
"""

# ╔═╡ 00d9304b-c8c6-562e-b261-0c683034182a
round.(Matrix(size_generator(fill(b.z, 5), b.x)); digits = 3)

# ╔═╡ bee70356-9d91-5b5f-8b90-2273c3967b3f
source("solve_firm_value")

# ╔═╡ 34ae09a5-2f09-5f64-8a84-8efc3a79f2ce
firm = solve_firm_value(k, b.ω, b.x)

# ╔═╡ f7027308-3d8b-5551-8f4f-c6970e38e916
let rows = map((1, 2, 10, 100, 190, 200)) do n
        @sprintf("| %d | %.5f | %.5f |", n, firm.V[n] / n, firm.z[n])
    end
    Markdown.parse(@sprintf("%d iterations. The closed form has ``v = \\psi\\omega`` = %.5f and ``z`` = %.5f.\n\n", firm.iterations, b.v, b.z) *
                   "| ``n`` | ``V_n / n`` | ``z_n`` |\n|---:|---:|---:|\n" * join(rows, "\n"))
end

# ╔═╡ 7fe4318d-aa68-54f5-b595-f94b89a43825
md"""
The value per line and the innovation rate are the same at every size, except near the top of the grid, where the firm cannot grow further.

## 13. Firms one by one

Take ``z`` and ``x`` as given and follow one firm. With ``n`` lines its next event arrives at rate ``n (z + x)``, so the waiting time is drawn as in section 3. The event is a gain with probability ``z / (z + x)`` and a loss otherwise.
"""

# ╔═╡ 83d15744-534a-5173-b59d-40c2e7b8b0d0
source("simulate_firms")

# ╔═╡ 90142214-2348-5bbe-b3d6-afae5f10624e
md"""
Forty entrants. Most lose their only line within a few years. A few get a second line first.
"""

# ╔═╡ 20f469d4-33a0-5abb-b840-866c33d337f0
plot_firm_paths(b.z, b.x)

# ╔═╡ 82bd3c7e-2026-582a-b52a-22e33dc0393f
md"""
**Growth by size.** The ``n`` lines of a firm are ``n`` independent copies of a one-line firm. So expected growth is the same at every size, and its variance falls like ``1/n``:

```math
\mathbb{E}\Big[ \frac{n_t}{n_0} \Big] = e^{(z - x) t}, \qquad \operatorname{Var}\Big[ \frac{n_t}{n_0} \Big] = \frac{1}{n_0}\, \frac{z + x}{x - z}\, e^{-(x - z) t} \big( 1 - e^{-(x - z) t} \big) \approx \frac{(z + x)\, t}{n_0} .
```

Large firms pool gains and losses across many lines. In the data the standard deviation of growth also falls with size, but more slowly than ``1/\sqrt{n}``.
"""

# ╔═╡ 40bcc7b3-9e02-5a71-91a6-d63f150e7c92
source("size_moments")

# ╔═╡ 65717d93-3415-5cd8-b885-3cc4cfee2251
plot_gibrat(b.z, b.x)

# ╔═╡ 79490676-4a34-50de-9458-24f5e6462315
let rows = map((1, 2, 5, 10, 20)) do n0
        S = simulate_firms(b.z, b.x; n0, T = 1, firms = 100_000)[2, :]
        growth = S ./ n0 .- 1
        @sprintf("| %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |", n0, mean(growth), expected_size(1, 1; z = b.z, x = b.x) - 1,
                 std(growth), sqrt(size_variance(n0, 1; z = b.z, x = b.x)) / n0, mean(S .== 0),
                 exit_probability(n0, 1; z = b.z, x = b.x))
    end
    Markdown.parse("| ``n_0`` | mean growth | formula | st. dev. | formula | exit within a year | formula |\n|---:|---:|---:|---:|---:|---:|---:|\n" *
                   join(rows, "\n"))
end

# ╔═╡ 4fcf6bfa-516c-587a-bd6c-ef7b843feec7
md"""
**Exit and age.** Only small firms exit: a firm with five lines must lose all five. A cohort of entrants thins out quickly, and the survivors are the firms that grew.
"""

# ╔═╡ 745e8cf3-8282-53d1-9c6f-2eca4efce861
plot_survival(b.z, b.x)

# ╔═╡ 6eb68590-420b-55e6-b81b-f21c894aaaeb
md"""
## 14. The firm-size distribution

Let ``\mu_n`` be the mass of firms with ``n`` lines. In a stationary distribution the flows out of each size equal the flows in, exit equals entry, and the lines add up to one:

```math
\mu_n\, n (z + x) = \mu_{n-1} (n - 1) z + \mu_{n+1} (n + 1) x, \qquad \mu_1 x = z_e, \qquad \sum_{n \ge 1} n \mu_n = 1 .
```

The solution is

```math
\mu_n = \frac{z_e}{z}\, \frac{1}{n} \Big( \frac{z}{x} \Big)^n .
```

On the grid of section 12 the same conditions are one linear system. ``\mathbf{A}'\boldsymbol{\mu}`` collects the flows between sizes, as ``\mathbf{A}'\mathbf{g}`` did in week 9, and entrants arrive at size 1:

```math
0 = \mathbf{A}' \boldsymbol{\mu} + z_e\, \mathbf{e}_1 .
```
"""

# ╔═╡ e765a499-f8e3-5997-9a46-0f0973fbd963
source("size_distribution")

# ╔═╡ ef0da39f-f524-5080-9a7c-9bb0efca2f00
source("stationary_sizes")

# ╔═╡ b1bd5f49-d3dd-54de-b56b-4e68bbfe0235
let μ = stationary_sizes(b.z, b.z_e, b.x), closed = size_distribution(b.z, b.z_e, 200)
    (; largest_gap = maximum(abs, μ .- closed), lines = sum((1:200) .* μ), firms_per_line = sum(μ),
       formula = firm_mass(b.z, b.z_e), exit = μ[1] * b.x, entry = b.z_e)
end

# ╔═╡ 1fc3b7ee-bee0-5fe5-a12d-1b9da1252850
md"""
## 15. A whole economy of product lines

Now simulate everything at once: ``J`` product lines, each owned by some firm. Each line is hit at rate ``x``, so the next innovation anywhere arrives at rate ``J x``. When it arrives:

1. it lands on a line drawn at random, and that line climbs one rung
2. with probability ``z/x`` the innovator is an incumbent, and otherwise a new firm. To draw an incumbent, draw a second line at random and take its owner: a firm with ``n`` lines is then ``n`` times as likely as a firm with one
3. the innovator takes the line. The previous owner loses it, and exits if it was its last

At date 0 every line belongs to a different firm. Edit `n_lines`.
"""

# ╔═╡ 4d0f6e52-d366-51f6-9bef-749138d0125b
source("simulate_economy")

# ╔═╡ deb7a54f-e11f-5221-983e-891c188ad0c3
n_lines = 50_000

# ╔═╡ be854c5f-a6cd-546e-b5b7-408819c19bb9
economy = simulate_economy(k, b; J = n_lines, T = 300)

# ╔═╡ bc0b0458-4672-5f3e-ae12-7b263ed9992c
(; growth = economy.logQ[end] / 300, formula_g = b.g, firms_per_line = economy.firms[end] / n_lines,
   formula_firms = firm_mass(b.z, b.z_e), entry_per_line = mean(economy.entry[201:end]) / n_lines,
   exit_per_line = mean(economy.exit[201:end]) / n_lines, z_e = b.z_e, by_incumbents = economy.incumbent_share,
   z_over_x = b.z / b.x, largest_firm = maximum(economy.lines))

# ╔═╡ 5d99698e-a54f-530c-aa57-c6db483c98ee
md"""
The share of firms with ``n`` lines, three ways: the simulated economy, the closed form of section 14 and its linear system. All firms are identical when they enter. The differences in size come only from their histories of gains and losses.
"""

# ╔═╡ 7d6e5580-3d6b-5121-a51a-d18178d8b523
source("size_shares")

# ╔═╡ 1ff270e2-fc43-5f68-a143-bfa77239ff86
plot_size_distribution(b.z, b.z_e, economy.lines)

# ╔═╡ 61fea9ab-52d8-5463-b1ad-172d93be77fd
md"""
**Back to Part A.** With ``J = 1`` the economy has one product line: quality rises in steps of ``\log \gamma``, as in section 6. As ``J`` grows the steps of the different lines average out, and the path is the straight line ``g\, t``.
"""

# ╔═╡ f1f225dd-88b4-5b5e-8c62-b2884f83f9f3
plot_lines_to_growth(b.z, b.z_e, k.γ)

# ╔═╡ 89de70c0-aace-5018-b3f0-e374a1969a05
md"""
## 16. Your turn: the cost of entry

A higher entry cost ``\psi`` raises the value of a line relative to the wage, ``v / \omega = \psi``, so incumbents innovate more. Entrants innovate less, and by more: growth falls. Fewer entrants also means larger firms. Edit `ψ_try` (the model has entry only up to about ``\psi = 2.7`` at these parameters).
"""

# ╔═╡ 3b1d988b-f40d-5159-a49e-40d81cc5ec58
ψ_try = 2.5

# ╔═╡ 3a09605d-4f32-59e7-ae51-f90dea9cc6d6
let b2 = solve_bgp(KletteKortum(ψ = ψ_try))
    (; z = b2.z, z_e = b2.z_e, x = b2.x, growth = b2.g, firms_per_line = firm_mass(b2.z, b2.z_e),
       share_with_one_line = firm_shares(b2.z, b2.z_e, 1)[1])
end

# ╔═╡ 71fe42c9-d197-525b-a3bd-e9599dbf2960
plot_entry_cost(k)

# ╔═╡ f8b8a53a-e9b1-5d9b-826c-502a94ae50f7
md"""
## 17. Try

1. **Part A.** Set `AghionHowitt(γ = 1.3)`. Is the innovation drastic? Compare ``z^*`` with what it would be if the incumbent could charge the monopoly price, ``\varphi = \frac{1-\alpha}{\alpha}\gamma``. Why does the limit price lower research?
2. **Part A.** Simulate the count of innovations with week 9's step instead: in each period of length ``\Delta t = 0.01`` an innovation arrives with probability ``\lambda z \Delta t``. Compare the mean and the variance of ``N_{100}`` with `innovation_counts(0.02, 100.0)`.
3. **Part A.** Double ``\lambda``. What happens to ``z^*``, to the expected time as the incumbent and to ``g``? Check ``g = \log \gamma / \mathbb{E}[T]``.
4. **Part A.** Estimate ``U(z)`` by simulation at ``z = 80`` and ``z = 90``. How does the standard error compare with the one at ``z = 20``? Which histories drive it?
5. **Part B.** Follow 100,000 firms that start with 20 lines, `simulate_firms(b.z, b.x; n0 = 20, T = 30, firms = 100_000)`. What share is alive after 30 years? Compare with one-line firms and with `exit_probability`.
6. **Part B.** Plot `economy.firms` against `economy.years`. How long does the number of firms take to settle? Start the argument from the rate ``x - z = z_e`` at which a firm's expected size shrinks.
7. **Part B.** Change `simulate_economy` so that it also returns the year in which each firm alive at ``T`` entered. Are older firms larger? Compare with the right panel of the cohort figure in section 13.
8. **Part B.** Solve `solve_firm_value(k, b.ω, b.x; N = 20)`. Where does ``V_n / n`` leave ``v``, and why does the top of the grid matter less as ``N`` grows?
9. **Part B.** Set ``\eta = 2.5`` in `KletteKortum`. Which of ``z``, ``z_e`` and ``g`` change, and in which direction? Read the answer from the four conditions of section 11 first.
"""

# ╔═╡ Cell order:
# ╠═34da9c85-2527-5279-88cd-452a52beda84
# ╟─78c2691b-27ab-5830-b01e-b717d75cd633
# ╟─b8403cd1-a420-59f6-a56c-2a1fe570f8b3
# ╠═37c951ee-2ec7-5ba7-8624-7bca2245f1fe
# ╟─f4acf08f-3bee-5155-b709-ac79efb98553
# ╠═c1b3ae26-f141-5604-bb42-842ed2f1bed2
# ╠═e4cf6051-aea5-5e26-adae-7d3c6a16228c
# ╟─e440f09b-ce46-5a46-8282-fc0ab695af36
# ╠═d21a3a03-9525-56d2-ae83-5270e5ad920a
# ╠═02772c68-1fef-5baa-a92b-d63916e648ad
# ╟─992c110a-ec73-5adf-9cf6-dde8a199a0e7
# ╠═e03b9e8e-bb03-5c0f-bc88-220cfaee481e
# ╟─aa4d6c64-d705-5396-9d70-aa74f20c205e
# ╠═e531e5c3-99bb-5fb0-916b-0526732e415b
# ╟─f3cf1eff-e5fd-59f6-a406-daac769092ab
# ╠═5189b4b8-c610-5a14-8441-976d79762c86
# ╠═0a375860-91fa-5f9c-91e4-13d90ff90b2e
# ╟─3d6eb6fe-e110-5270-a037-c0d9db1eb6a8
# ╠═cf9a5aa6-2715-5d8f-a5dc-18c23782d53c
# ╠═bce9c480-9b5d-5ed4-ab99-dd896d310959
# ╟─f040ab56-20b4-5850-83b3-be5266be0798
# ╠═d425d89d-ced9-5a9b-85e4-d5a1de3f8e1a
# ╟─e364429f-b4ed-5797-bf4f-17a295cfe300
# ╠═643513ae-76d3-5462-854c-1c844b295f7e
# ╠═7291918d-132b-59d2-9105-56ff751167ab
# ╟─652a54a2-b95a-59a8-b8a0-165060f7802c
# ╠═d7eb86ec-1a7c-57c3-9ca2-37172e9ca07c
# ╟─5e144dac-25e1-5f55-9c00-5d3b31c6c500
# ╠═1c0c31d2-0331-5b1b-b77b-baaa9161fe4e
# ╠═b3a06246-6cb7-5782-bc0b-4765f74d4c4f
# ╠═1812b33f-6493-5ab3-b0d4-429a24971bde
# ╠═143936d8-d53a-56ad-8e01-745c98973420
# ╠═84ea8807-c660-5e8d-9097-5d5529d7b677
# ╠═04f0ffd5-7fd7-5494-8736-e3043b3c418c
# ╠═65dd81b7-2562-5c02-bb21-5877f9d812b8
# ╟─819a0b4e-d2c5-5af4-bf62-9af2b8f38f17
# ╠═7f7413f3-99c6-59b2-8641-32c31a47d6b1
# ╟─756ea1ec-4505-5151-8ce7-ecde0c61e468
# ╠═8dc521d1-e4be-54e4-8224-8b9fb8d4043b
# ╠═53388f9a-6f9a-5ce6-852c-80b2a19fba0c
# ╠═a97b8a45-6438-5e6d-9593-eb623e5855d5
# ╟─87ffe660-820b-55fd-b24f-011d9c58ff0a
# ╠═e64b46d0-2105-5cb9-bf7b-d85b967e182e
# ╟─684ceffc-e5ea-5224-8227-890d31012845
# ╠═afcdb36a-e000-5f3e-a27b-87687874848c
# ╠═ea5079ba-dc1c-50a4-8aa2-4b9b4a9e0bc8
# ╟─b22b3cc3-384b-5553-9704-34b2e2ccb680
# ╠═f2465bc0-1b3a-552c-be8d-b159211a958f
# ╟─753ee7e5-9835-540c-9aa1-809f15a46643
# ╠═9c4ea666-a1e3-59ac-99b7-3a26b489057b
# ╠═05b427e9-8ebc-5b4d-acfd-c0f8a234d9a0
# ╠═ad19a273-944b-50b1-b6dd-abb322da615f
# ╠═85d0d955-4ac6-5500-9750-d0136da80ba3
# ╠═57523829-a5b6-5f53-8b47-2fa4edfcd93b
# ╠═99e5bf10-c7e3-5f44-90a8-b8e448840623
# ╟─32805485-2aa7-578b-a0bf-c942d6d68f4e
# ╠═832a0718-58de-5871-aa23-18f6c9dda52f
# ╠═4e02ed69-3eac-5ec2-86b0-21c3567aa231
# ╟─6271a54e-7afd-59cc-a7de-9940a9f9fe5e
# ╠═68478520-d4e1-54f3-a785-fb3548a98c2e
# ╠═04425539-940a-5096-a7cd-39943e2c283c
# ╠═7dff31ed-116c-58c3-9a3d-3f9d0a85d264
# ╟─9d16526f-5c17-5468-8832-59ea6b4eda3a
# ╠═12897fd0-93bb-5ab4-9c4a-a367626dafb4
# ╠═06880aa8-cc88-531f-94fe-e2ed3ad3d03d
# ╠═09e071e0-03f5-52c6-83ba-4c63401c0375
# ╟─2311bc6d-d7db-56f1-8611-18a608ac32f5
# ╠═72d0f650-9012-5d9b-b7f0-f5b218fb930e
# ╟─a27c0243-daec-5875-948f-648f55df3243
# ╠═4d7c620b-207a-5b9d-bd09-022cd7997782
# ╟─b0aab781-36d4-5324-8e8d-e2fe0709a4e7
# ╠═00d9304b-c8c6-562e-b261-0c683034182a
# ╠═bee70356-9d91-5b5f-8b90-2273c3967b3f
# ╠═34ae09a5-2f09-5f64-8a84-8efc3a79f2ce
# ╠═f7027308-3d8b-5551-8f4f-c6970e38e916
# ╟─7fe4318d-aa68-54f5-b595-f94b89a43825
# ╠═83d15744-534a-5173-b59d-40c2e7b8b0d0
# ╟─90142214-2348-5bbe-b3d6-afae5f10624e
# ╠═20f469d4-33a0-5abb-b840-866c33d337f0
# ╟─82bd3c7e-2026-582a-b52a-22e33dc0393f
# ╠═40bcc7b3-9e02-5a71-91a6-d63f150e7c92
# ╠═65717d93-3415-5cd8-b885-3cc4cfee2251
# ╠═79490676-4a34-50de-9458-24f5e6462315
# ╟─4fcf6bfa-516c-587a-bd6c-ef7b843feec7
# ╠═745e8cf3-8282-53d1-9c6f-2eca4efce861
# ╟─6eb68590-420b-55e6-b81b-f21c894aaaeb
# ╠═e765a499-f8e3-5997-9a46-0f0973fbd963
# ╠═ef0da39f-f524-5080-9a7c-9bb0efca2f00
# ╠═b1bd5f49-d3dd-54de-b56b-4e68bbfe0235
# ╟─1fc3b7ee-bee0-5fe5-a12d-1b9da1252850
# ╠═4d0f6e52-d366-51f6-9bef-749138d0125b
# ╠═deb7a54f-e11f-5221-983e-891c188ad0c3
# ╠═be854c5f-a6cd-546e-b5b7-408819c19bb9
# ╠═bc0b0458-4672-5f3e-ae12-7b263ed9992c
# ╟─5d99698e-a54f-530c-aa57-c6db483c98ee
# ╠═7d6e5580-3d6b-5121-a51a-d18178d8b523
# ╠═1ff270e2-fc43-5f68-a143-bfa77239ff86
# ╟─61fea9ab-52d8-5463-b1ad-172d93be77fd
# ╠═f1f225dd-88b4-5b5e-8c62-b2884f83f9f3
# ╟─89de70c0-aace-5018-b3f0-e374a1969a05
# ╠═3b1d988b-f40d-5159-a49e-40d81cc5ec58
# ╠═3a09605d-4f32-59e7-ae51-f90dea9cc6d6
# ╠═71fe42c9-d197-525b-a3bd-e9599dbf2960
# ╟─f8b8a53a-e9b1-5d9b-826c-502a94ae50f7
