### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ d9b089bd-e8f1-5c30-92bd-d86e37c40c3e
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "EC991Week9"))
    Pkg.instantiate()
    using EC991Week9, Plots, Printf, Statistics, LinearAlgebra, SparseArrays
    using Markdown: Markdown, @md_str
    include(joinpath(@__DIR__, "EC991Week9", "run", "plotting.jl"))
end

# ╔═╡ 4bffe583-c2bc-5ab8-8fd4-47203dbaf8a3
md"""
# EC991 Week 9 lab: heterogeneous agents in continuous time

**Aseem Patel, University of Essex, Autumn 2026**

This notebook follows the week 9 lecture, *Heterogeneous Agents in Continuous Time*, and runs the code that does what it describes. The code lives in the package `EC991Week9`, in the folder next to this notebook. Every section puts the maths first and the code underneath. Slide numbers are the lecture's.

**The one idea.** In continuous time, randomness and choices both arrive one short period ``\Delta t`` at a time. Part A builds the randomness from that short period; Part B puts the household's choices and its income switches into one matrix ``\mathbf{A}``, and the distribution comes from its transpose.

| | Part A: simulating randomness | Part B: the Huggett model |
|---|---|---|
| the object | a diffusion ``dx = \mu(x)\, dt + \sigma(x)\, dW`` and a Poisson process | households who save and switch income at Poisson rates |
| the tool | one step of length ``\Delta t``: Euler-Maruyama | the ``2I \times 2I`` matrix ``\mathbf{A}``: ``\rho \mathbf{V} = \mathbf{u} + \mathbf{A} \mathbf{V}`` and ``\mathbf{A}' \mathbf{g} = 0`` |
| what we check | simulated means and variances against the formulas | the density from ``\mathbf{A}'\mathbf{g} = 0`` against simulated households |

**Open this file in Pluto**, not as a script. Cells are reactive, each name is defined in exactly one cell, and several lines in one cell go inside `begin ... end` or `let ... end`. The figures are drawn by `run/plotting.jl` in the package, which the first cell loads.
"""

# ╔═╡ c7f585a9-193b-5429-beb7-e0ca6f88ba38
md"""
The helper below pulls a named block out of the package source so it can be shown next to the maths. It is only for reading.
"""

# ╔═╡ 4bacd9f2-1424-5569-815e-8d1b19a6b906
function source(name)
    dir = dirname(pathof(EC991Week9))
    for f in readdir(dir; join = true)
        text = read(f, String)
        m = match(Regex("# >>> \\Q$name\\E\\n(.*?)# <<< \\Q$name\\E", "s"), text)
        m === nothing || return Markdown.parse("```julia\n" * m.captures[1] * "```")
    end
    error("no source block called $name")
end

# ╔═╡ e4ce3dd1-e49c-5e48-b92d-c45a49ff6c74
md"""
# Part A: simulating randomness in continuous time

## 1. From a random walk to Brownian motion (slides 6 to 12)

Let a period last ``\Delta t``. A random walk whose change over one unit of time is ``N(0, 1)`` must move by ``\sqrt{\Delta t}`` times a standard normal each period:

```math
W(t + \Delta t) = W(t) + \sqrt{\Delta t}\; \varepsilon_t, \qquad \varepsilon_t \sim N(0, 1).
```

The change over one unit of time is the sum of ``1/\Delta t`` independent moves, each with variance ``\Delta t``, so its variance is 1 whatever ``\Delta t`` is. As ``\Delta t \to 0`` this walk becomes the standard Brownian motion, with ``\operatorname{Var} W(t) = t``.

The same step simulates any diffusion ``dx = \mu(x)\, dt + \sigma(x)\, dW``: over one period, add the drift times ``\Delta t`` and the diffusion times the Brownian move. This is the **Euler-Maruyama** scheme:

```math
x(t + \Delta t) = x(t) + \mu\big(x(t)\big)\, \Delta t + \sigma\big(x(t)\big) \sqrt{\Delta t}\; \varepsilon_t .
```
"""

# ╔═╡ d779f494-5a0f-563c-9545-9d9909f763dd
source("Diffusion")

# ╔═╡ d6552c58-b6dc-558f-8951-2844b17ee9d2
source("examples")

# ╔═╡ ee8e4984-4a94-5387-ab98-9d767be3700c
source("simulate")

# ╔═╡ 4d23d707-0b27-5a26-baa9-420ec2a2ce65
md"""
One Brownian path read every ``\Delta t``: each walk is the path seen with a coarser period. As ``\Delta t`` falls, the walk fills in the path.
"""

# ╔═╡ 3d06b84d-1585-5a5b-b2b8-76e28801f4d3
plot_random_walk_limit()

# ╔═╡ c7bd0742-6f74-54b8-8b68-ea5b06aed329
md"""
The variance across 5,000 simulated paths grows one for one with time:
"""

# ╔═╡ ea220632-8e2f-57d9-92b6-4abf577674eb
bm = let
    t, W = simulate(brownian_motion(), 0.0; T = 4.0, Δt = 0.01, paths = 5_000)
    [(t = t[k], mean = mean(W[k, :]), variance = var(W[k, :])) for k in (101, 201, 401)]
end

# ╔═╡ a1759b35-90cd-591f-bcd9-c3ac39050939
md"""
## 2. Brownian motion fans out; Ornstein-Uhlenbeck settles (slides 13 to 24)

Brownian motion is not stationary: its variance ``\sigma^2 t`` grows without bound. Make the drift pull ``x`` back towards ``\bar{x}``, more strongly the further away it is:

```math
dx = \theta (\bar{x} - x)\, dt + \sigma\, dW .
```

Starting from ``x(0) = x_0``, the mean and the variance at date ``t`` are

```math
\mathbb{E}[x(t)] = \bar{x} + (x_0 - \bar{x})\, e^{-\theta t}, \qquad \operatorname{Var}[x(t)] = \frac{\sigma^2}{2\theta}\big(1 - e^{-2\theta t}\big) \;\to\; \frac{\sigma^2}{2\theta}.
```

The mean forgets ``x_0`` at rate ``\theta``; the variance stops growing at ``\sigma^2 / (2\theta)``, the variance of the stationary distribution ``N(\bar{x}, \sigma^2/(2\theta))``.
"""

# ╔═╡ 7c15bf00-a691-5510-9e9a-3fbef9d04702
source("ou_moments")

# ╔═╡ 7068f527-b4c6-5e20-8c54-258b0ce8d9c0
md"""
The same shocks drive both panels. The orange band is two standard deviations either side of the mean: it widens for ever on the left and settles on the right. Edit `θ_ou` to change the pull.
"""

# ╔═╡ d4d63de9-5461-55cd-b37f-f0948817ac4b
θ_ou = 0.5

# ╔═╡ 289980a5-f3d4-5d14-8b03-070dd1d24c22
plot_bm_and_ou(; θ = θ_ou)

# ╔═╡ 551aba6a-a707-5a74-8f2e-43ce51a06cbb
md"""
Mean and variance across 10,000 paths from ``x_0 = 3``, against the formulas:
"""

# ╔═╡ bc8c82da-a2b7-50c5-979c-cbab539461da
let θ = θ_ou, x0 = 3.0
    t, X = simulate(ornstein_uhlenbeck(; θ), x0; T = 10.0, Δt = 0.01, paths = 10_000)
    rows = map((0.5, 1.0, 2.0, 5.0, 10.0)) do s
        k = round(Int, s / 0.01) + 1
        @sprintf("| %.1f | %.3f | %.3f | %.3f | %.3f |", s, mean(X[k, :]), ou_mean(x0, s; θ), var(X[k, :]),
                 ou_variance(s; θ))
    end
    Markdown.parse("| ``t`` | mean | formula | variance | formula |\n|---:|---:|---:|---:|---:|\n" * join(rows, "\n"))
end

# ╔═╡ 68fec8d0-71c9-5db5-8325-e4f82e2e0747
md"""
## 3. The step matters: Euler-Maruyama against the exact step (slides 20 and 21)

With ``\Delta t = 1``, Euler-Maruyama turns Ornstein-Uhlenbeck into the lecture's AR(1), ``x_{t+1} = \theta \bar{x} + (1 - \theta) x_t + \sigma \varepsilon_t``. Its autocorrelation is ``1 - \theta\Delta t`` where the true one is ``e^{-\theta \Delta t}``, so its long-run variance is off:

```math
\operatorname{Var}_{\text{Euler}} = \frac{\sigma^2 \Delta t}{1 - (1 - \theta \Delta t)^2} = \frac{\sigma^2}{\theta\,(2 - \theta \Delta t)} \;>\; \frac{\sigma^2}{2\theta}.
```

The error vanishes as ``\Delta t \to 0``. For Ornstein-Uhlenbeck there is also an exact step: given ``x(t)``, ``x(t + \Delta t)`` is normal with the mean and variance of section 2, with ``t`` replaced by ``\Delta t``.
"""

# ╔═╡ e6ac21a1-7b18-556b-8ee5-d1a22a721f37
source("simulate_ou_exact")

# ╔═╡ 5ea050fc-41b1-521c-bfee-b90ad5fe3b9b
md"""
Edit the period `Δt_coarse`. The exact step stays on the formula for any period; Euler-Maruyama drifts above it as the period grows.
"""

# ╔═╡ eba06a10-71e2-52e3-b944-b809987032ff
Δt_coarse = 0.5

# ╔═╡ 81c473ef-db1d-5fa6-a29b-69622bb4d783
plot_ou_variance(; θ = θ_ou, Δt = Δt_coarse)

# ╔═╡ b5ad9325-26f0-5b20-aa92-ba4c6702df88
let θ = θ_ou, Δt = Δt_coarse
    (; Euler_long_run = 1 / (θ * (2 - θ * Δt)), exact_long_run = 1 / (2θ))
end

# ╔═╡ 294ef3a1-1b76-5426-b5a9-9d6a5694432f
md"""
## 4. The Poisson process (slides 25 to 33)

In each period of length ``\Delta t`` an event arrives with probability ``\lambda \Delta t``. ``\lambda`` is the **arrival rate**, the expected number of events per unit of time. The count ``N(t)`` of events up to ``t`` has ``\mathbb{E}[N(t)] = \operatorname{Var}[N(t)] = \lambda t``.
"""

# ╔═╡ 85e68484-1f01-51da-9c40-190b855ca59a
source("poisson_count")

# ╔═╡ db8119c7-1f54-5986-8615-6747f32131ed
md"""
**A state that switches.** Income is ``y_1`` or ``y_2``; it leaves ``y_1`` at rate ``\lambda_1`` and ``y_2`` at rate ``\lambda_2``. In the long run the flows out of each state balance, ``\lambda_1 g_1 = \lambda_2 g_2``, so the share of time spent with low income is ``\lambda_2 / (\lambda_1 + \lambda_2)``. Part B uses this process for income.
"""

# ╔═╡ 06bb615f-8348-5e72-9654-8e8e296771d4
source("two_state_path")

# ╔═╡ 90da4949-a34e-5ccd-b814-d57c240487d2
plot_poisson()

# ╔═╡ 23b4e690-dea8-59c2-813c-ec557e35b788
let λ1 = 0.5, λ2 = 1.5
    _, N = poisson_count(0.5; T = 10.0, paths = 10_000)
    _, j = two_state_path(λ1, λ2; T = 10_000.0)
    (; count_mean = mean(N[end, :]), count_variance = var(N[end, :]), λt = 5.0,
       share_low = time_shares(j)[1], formula = λ2 / (λ1 + λ2))
end

# ╔═╡ 28de457f-1fe5-5a70-a136-a9f0c26c6d7d
md"""
# Part B: the Huggett model in continuous time

## 5. Households (slides 75 to 78)

Households differ in wealth ``a`` and income ``y \in \{y_1, y_2\}``, which switches at rates ``\lambda_1, \lambda_2`` as in section 4:

```math
\max \; \mathbb{E}_0 \int_0^\infty e^{-\rho t} u(c_t)\, dt \quad \text{s.t.} \quad da_t = (y_t + r a_t - c_t)\, dt, \qquad a_t \ge -\phi .
```

The HJB equation has one line per income state; the last term is the expected gain from a switch:

```math
\rho V_1(a) = \max_c \; u(c) + V_1'(a)(y_1 + r a - c) + \lambda_1 \big( V_2(a) - V_1(a) \big),
```

and the same for state 2 with the indices swapped. Bonds are in zero net supply, so in equilibrium ``S(r) = \int a\, g_1(a)\, da + \int a\, g_2(a)\, da = 0``.

The defaults: ``u(c) = c^{1-\gamma}/(1-\gamma)`` with ``\gamma = 2``, ``\rho = 0.05``, ``y = (0.1, 0.2)``, ``\lambda = (1.2, 1.2)``, ``\phi = 0.15``, and 1,000 wealth points on ``[-\phi, 1]``.
"""

# ╔═╡ 39d51f53-bee6-5d02-a341-9fcb6f0088a7
source("Huggett")

# ╔═╡ e71ba9c0-5730-5868-aa9d-7c9f638bfd15
m = Huggett()

# ╔═╡ 5c57b4fd-7811-5fba-93af-725a563f6c9f
md"""
## 6. The upwind scheme and the borrowing limit (slides 81 to 87)

Week 8's upwind scheme, run on both income states at once: the forward difference of ``V`` where saving is positive, the backward one where it is negative. The borrowing limit enters as a **boundary condition** at ``a = -\phi``:

```math
V_i'(-\phi) \ge u'(y_i - r\phi), \qquad i = 1, 2 .
```

The code sets the missing backward difference at ``-\phi`` to ``u'(y_i - r\phi)``. Consumption there is ``y_i - r\phi``, so backward saving is zero and no one moves below ``-\phi``.
"""

# ╔═╡ 44f72d9f-d1be-5afa-a6ce-0eebe1b7d5a1
source("upwind")

# ╔═╡ 46c6d0ab-353b-5b73-8647-92bcd0fbbae3
md"""
## 7. The matrix ``\mathbf{A}`` (slides 85 to 88)

Stack ``V_1`` on all ``I`` grid points, then ``V_2``. The discretised HJB is ``\rho \mathbf{V} = \mathbf{u} + \mathbf{A}\mathbf{V}``, where ``\mathbf{A}`` has two parts:

- the **drift**: within each state, each row moves to the point below at rate ``-\min(s_B, 0)/\Delta a`` and to the point above at rate ``\max(s_F, 0)/\Delta a``
- the **switches**: ``\lambda_1`` from state 1 to state 2 at the same wealth, ``I`` entries to the right, and ``\lambda_2`` back

Every off-diagonal entry is a rate of moving to another point, and every row sums to zero.
"""

# ╔═╡ 6efc0324-b50c-50cb-b996-01efcec21fc0
source("drift_matrix")

# ╔═╡ deadbf3e-f49c-5fb0-84e2-54f695dbd1f2
source("switching_matrix")

# ╔═╡ 0b77edfb-79f6-502f-a179-1ac1f2ff9e7c
source("transition_matrix")

# ╔═╡ 29a6a9e9-0620-5de3-8c12-d9647a612436
md"""
The non-zero entries on a grid of 30 points: two tridiagonal blocks for the drift, two diagonals ``I`` entries away for the switches.
"""

# ╔═╡ e95b7610-a154-5cf0-b5cb-6026a75d3fec
let mS = Huggett(I = 30)
    A = solve_hjb(mS, 0.03).A
    spy(A; markersize = 3, color = c_blue, legend = false, size = (420, 420), title = "non-zero entries of A")
end

# ╔═╡ f183a451-7a69-55d6-b54b-aac0e56b9eb4
md"""
## 8. The implicit method (slides 85 to 87)

``\mathbf{A}`` depends on ``\mathbf{V}`` through the policy, so the HJB is non-linear. Week 8's implicit method: hold the policy at ``\mathbf{V}^n`` fixed and solve one sparse linear system for all ``2I`` values,

```math
\Big[ \Big( \rho + \frac{1}{h} \Big) \mathbf{I} - \mathbf{A}^n \Big] \mathbf{V}^{n+1} = \mathbf{u}^n + \frac{1}{h} \mathbf{V}^n .
```
"""

# ╔═╡ 216a0d2f-dfeb-5cba-9d6d-7bfe87883f71
source("hjb_residual")

# ╔═╡ c7951a01-72c1-5d80-beb9-e890aef38f21
source("solve_hjb")

# ╔═╡ 744b8877-51d2-508e-be26-54096f71b42b
sol = solve_hjb(m, 0.03)

# ╔═╡ 24743a07-f369-5212-96b3-87ff5182db76
(; iterations = sol.iterations, residual = sol.history[end], rows_of_A_sum_to = maximum(abs, sum(sol.A; dims = 2)),
   saving_at_limit_low = sol.s[1, 1], saving_at_limit_high = sol.s[1, 2])

# ╔═╡ a4ffa839-6a89-5960-a043-f5745d9a33f0
md"""
With low income, saving is zero at the borrowing limit and negative above it: the household runs down wealth until it hits ``-\phi``. With high income, it saves everywhere it has mass.
"""

# ╔═╡ b3596850-4380-544e-b06f-0786ba2900cb
plot_policies(sol)

# ╔═╡ bc079537-e7e8-51f7-bc46-4e0394850781
md"""
## 9. The Kolmogorov forward equation: ``\mathbf{A}'\mathbf{g} = 0`` (slides 89 and 90)

The stationary density solves

```math
0 = -\frac{d}{da}\big[ s_1(a) g_1(a) \big] - \lambda_1 g_1(a) + \lambda_2 g_2(a),
```

and the same for state 2. On the grid this is ``\mathbf{A}' \mathbf{g} = 0``: the same matrix, transposed. Row ``k`` of ``\mathbf{A}`` says where mass at point ``k`` goes; column ``k`` says where mass arriving at point ``k`` comes from (the toy example in the appendix, slides 102 to 109).

``\mathbf{A}'\mathbf{g} = 0`` fixes ``\mathbf{g}`` only up to scale, since every row of ``\mathbf{A}`` sums to zero. Replace one equation with ``\Delta a \sum_k (g_1(a_k) + g_2(a_k)) = 1``:
"""

# ╔═╡ 6fe0e932-15b5-569f-8541-d7734550f77f
source("stationary_density")

# ╔═╡ 7d429e66-97da-5350-ae1d-3cdfd82c2b09
g = stationary_density(sol)

# ╔═╡ 5be1643a-537c-5d31-8147-d6e65637d2d4
(; largest_ATg = maximum(abs, transpose(sol.A) * vec(g)), mass = sol.Δa * sum(g),
   share_low_income = sol.Δa * sum(g[:, 1]), formula = m.λ[2] / sum(m.λ), at_borrowing_limit = sol.Δa * sum(g[1, :]))

# ╔═╡ c092038d-293a-5e64-b748-6abfd17e4429
md"""
The share with low income is ``\lambda_2/(\lambda_1 + \lambda_2)``, as in section 4. Some households sit exactly at ``-\phi``: a point mass, which the grid puts in its first point.

## 10. A check: simulate the households (slides 30 and 31)

Draw 20,000 households, start them at ``a = 0``, and run each one forward: wealth moves by ``s_i(a)\, \Delta t``, and income switches with probability ``\lambda_i \Delta t``, Part A's Poisson step. After 200 years their wealth should be distributed as ``\mathbf{g}``.
"""

# ╔═╡ 929ecfc3-4a6d-55b8-ae86-842929f09743
source("simulate_households")

# ╔═╡ 1c3d6c8c-b8a5-5ca6-a2c5-54e54c5df99f
sim = let
    eq0 = solve_equilibrium(m)
    a_sim, j_sim = simulate_households(eq0.sol, m; N = 20_000, T = 200.0, Δt = 0.01)
    (; eq0, a_sim, j_sim)
end

# ╔═╡ c66bcce1-d7c6-50cf-8387-6da458a62294
plot_density(sim.eq0.sol, sim.eq0.g, sim.a_sim, sim.j_sim)

# ╔═╡ 30121cb5-9791-5a67-ae52-be33f0322e75
let s = sim.eq0.sol, cdf = cumsum(s.Δa .* vec(sum(sim.eq0.g; dims = 2)))
    rows = map((0.1, 0.25, 0.5, 0.75, 0.9)) do q
        @sprintf("| %.0f%% | %.4f | %.4f |", 100q, quantile(sim.a_sim, q), s.a[findfirst(>=(q), cdf)])
    end
    Markdown.parse("| quantile | simulated | ``\\mathbf{A}'\\mathbf{g} = 0`` |\n|---:|---:|---:|\n" * join(rows, "\n"))
end

# ╔═╡ b9e1fac6-0cdb-5eeb-8ac2-cfc9a152b2a3
md"""
## 11. The distribution over time

Away from the stationary point, the density moves by ``\dot{\mathbf{g}} = \mathbf{A}' \mathbf{g}``. The implicit step ``(\mathbf{I} - \Delta t\, \mathbf{A}')\, \mathbf{g}^{n+1} = \mathbf{g}^n`` keeps the mass at one and the density non-negative for any ``\Delta t``. Start everyone between ``0.2`` and ``0.3``:
"""

# ╔═╡ 6eb819f5-7866-577c-998e-47b97070b21c
source("kf_step")

# ╔═╡ 704c5b2f-63af-5b34-a425-61c8ae6322a7
kf = let s = sim.eq0.sol
    g0 = zeros(size(sim.eq0.g))
    g0[0.2 .<= s.a .<= 0.3, :] .= 1.0
    g0 ./= s.Δa * sum(g0)
    kf_path(s, g0; Δt = 0.5, steps = 100)
end

# ╔═╡ 69d50068-6e30-5eae-97e3-6ac3bf3a135c
plot_kf_path(sim.eq0.sol, kf, 0.5, sim.eq0.g)

# ╔═╡ fdebc24d-dc69-576d-9c5b-98a25c6bef25
md"""
## 12. The equilibrium interest rate (slide 91)

Asset supply ``S(r)`` rises with ``r`` and explodes as ``r \to \rho``. Bisection: raise ``r`` when ``S(r) < 0``, lower it when ``S(r) > 0``. Each HJB solve starts from the last ``\mathbf{V}``, so it takes a few iterations only.
"""

# ╔═╡ 7cd96425-c7d2-541e-a651-09cddda427f0
source("asset_supply")

# ╔═╡ b442d680-6b6f-5a71-a17c-3986b7e441b6
source("solve_equilibrium")

# ╔═╡ 5e291460-28ee-5d21-9a60-08c504811859
eq = solve_equilibrium(m)

# ╔═╡ 8b0d9da3-f6aa-5cd0-8879-c9d29fb6f861
(; r_star = eq.r, S = eq.S, bisection_steps = length(eq.history))

# ╔═╡ dd79902f-7b61-5e88-8286-ba0bc7494fd6
let rs = [0.0, 0.01, 0.02, 0.025, 0.03, 0.035, 0.0375, 0.04, 0.0425, 0.045, 0.0465, 0.048]
    Ss = map(r -> (s = solve_hjb(m, r); asset_supply(s, stationary_density(s))), rs)
    plot_asset_supply(rs, Ss, eq, m.ρ)
end

# ╔═╡ 73d6934f-c094-5354-8e45-963ed668f1e8
md"""
## 13. Your turn: the grid

The upwind scheme is accurate to first order in ``\Delta a``: halve ``\Delta a`` and the error in ``r^*`` roughly halves. The point mass at ``-\phi`` is spread over the first grid cell, so it also moves with ``\Delta a``. Edit the grid sizes:
"""

# ╔═╡ 97226f1e-7482-5742-996b-6d8c9941eb6b
grid_sizes = [250, 500, 1000, 2000]

# ╔═╡ 50157fde-b3df-5dad-a108-5c1ddd8d6c12
let rows = map(grid_sizes) do I
        mI = Huggett(; I)
        secs = @elapsed e = solve_equilibrium(mI)
        @sprintf("| %d | %.5f | %.5f | %.4f | %.2f |", I, e.sol.Δa, e.r, e.sol.Δa * sum(e.g[1, :]), secs)
    end
    Markdown.parse("| ``I`` | ``\\Delta a`` | ``r^*`` | mass at ``-\\phi`` | seconds |\n|---:|---:|---:|---:|---:|\n" *
                   join(rows, "\n"))
end

# ╔═╡ 8a04633a-55c6-4cb2-b590-2621fd01896c
md"""
## 14. A continuum of income types (slides 54 and 92 to 95)

Income now follows an Ornstein-Uhlenbeck diffusion instead of switching between two values, kept in ``[z_{\min}, z_{\max}]`` by reflecting barriers:

```math
dz = \theta (\bar{z} - z)\, dt + \sigma\, dW
```

The HJB equation gains the two terms of the income diffusion:

```math
\rho V(a, z) = \max_c\; u(c) + V_a(a, z)\, (z + r a - c) + V_z(a, z)\, \theta (\bar{z} - z) + \frac{\sigma^2}{2}\, V_{zz}(a, z)
```

On a grid of ``J`` income points, ``V_z`` is the upwind difference and ``V_{zz}`` the three-point difference of slide 54. Together they give a ``J \times J`` matrix ``\Lambda`` of income moves: income moves only to a neighbouring point, and every row sums to zero. Stack ``\mathbf{V} = (\mathbf{V}_1, \ldots, \mathbf{V}_J)``, with ``\mathbf{V}_j`` the ``I`` values at income ``z_j``:

```math
\underbrace{\mathbf{A}}_{IJ \times IJ} = \begin{pmatrix} \mathbf{A}_1 & & \\ & \ddots & \\ & & \mathbf{A}_J \end{pmatrix} + \Lambda \otimes \mathbf{I}_I
```

The saving blocks ``\mathbf{A}_j`` are those of the two-state model. With two income points and ``\Lambda = \begin{pmatrix} -\lambda_1 & \lambda_1 \\ \lambda_2 & -\lambda_2 \end{pmatrix}``, this is the Huggett matrix of section 7. The upwind scheme, the implicit method and ``\mathbf{A}'\mathbf{g} = 0`` are unchanged. The interest rate is held fixed at ``r = 0.04``, as in the lecture's figure.
"""

# ╔═╡ f3db3fdd-5f25-4e18-b023-c602c477a6f9
source("income_generator")

# ╔═╡ f1efb865-b0cb-414c-8b56-a65ee5d737b3
source("transition_matrix_diffusion")

# ╔═╡ 7ef52d80-8f76-4e3c-b382-54077cd6864f
mz = IncomeDiffusion()

# ╔═╡ 0709ab72-c846-43b7-9711-119b7a62bf2d
sol_z, g_z = let s = solve_hjb(mz, 0.04)
    s, stationary_density(s)
end

# ╔═╡ 6ce3dde2-ff7f-4605-be7d-0de28864a468
(; converged = sol_z.converged, iterations = sol_z.iterations, states = size(sol_z.A, 1), mass = sol_z.Δa * sum(g_z))

# ╔═╡ 2411659d-a7f7-4e96-a248-b141db104634
plot_surfaces(sol_z, g_z, income_grid(mz))

# ╔═╡ 453ca63a-a764-4e66-993c-53cc7221dc82
md"""
**Reading the surfaces.** With low income and some wealth, households run their wealth down: saving is negative. With high income they save. At the borrowing limit ``a = 0``, saving is never negative. The density piles up at the borrowing limit among households with low income, and spreads to higher wealth as income rises.
"""

# ╔═╡ 45e0d634-33c1-5554-83a5-9ba5ccd47d3c
md"""
## 15. Try

1. **Part A.** Simulate a geometric Brownian motion, `simulate(geometric_brownian_motion(μ = 0.05, σ = 0.2), 1.0; T = 10, paths = 10_000)`. Itô's lemma (slide 64) gives ``d \log x = (\mu - \sigma^2/2)\, dt + \sigma\, dW``. Check the mean and the variance of ``\log x(10)``.
2. **Part A.** Set `θ_ou` to 0.05 and to 5. How long until the variance reaches half its stationary value? Compare with ``\log 2 / (2\theta)``.
3. **Part B.** Income switches more often: `Huggett(λ = (3.0, 3.0))`. Does ``r^*`` rise or fall? Why?
4. **Part B.** Loosen the borrowing limit to ``\phi = 0.3``, then raise ``\gamma`` to 4. Which way does ``r^*`` move each time?
5. **Part B.** Print `Matrix(solve_hjb(Huggett(I = 5, amax = 0.25), 0.03).A)`. Which entries are drift and which are switches? Check that each row sums to zero, and say why the first row has no drift.
6. **Part B.** Solve at ``r = 0.03`` with `h = 10.0`, `100.0` and `1e5`. How many iterations does each take?
7. **Part B.** Compute the variance of income, `sum(income_density(m) .* (income_grid(m) .- 1) .^ 2)`, for `m = IncomeDiffusion(J = 20)`, `40` and `80`, and compare it with ``\sigma^2 / (2\theta)``. By how much does the gap shrink each time ``J`` doubles? Why?
"""

# ╔═╡ Cell order:
# ╠═d9b089bd-e8f1-5c30-92bd-d86e37c40c3e
# ╟─4bffe583-c2bc-5ab8-8fd4-47203dbaf8a3
# ╟─c7f585a9-193b-5429-beb7-e0ca6f88ba38
# ╠═4bacd9f2-1424-5569-815e-8d1b19a6b906
# ╟─e4ce3dd1-e49c-5e48-b92d-c45a49ff6c74
# ╠═d779f494-5a0f-563c-9545-9d9909f763dd
# ╠═d6552c58-b6dc-558f-8951-2844b17ee9d2
# ╠═ee8e4984-4a94-5387-ab98-9d767be3700c
# ╟─4d23d707-0b27-5a26-baa9-420ec2a2ce65
# ╠═3d06b84d-1585-5a5b-b2b8-76e28801f4d3
# ╟─c7bd0742-6f74-54b8-8b68-ea5b06aed329
# ╠═ea220632-8e2f-57d9-92b6-4abf577674eb
# ╟─a1759b35-90cd-591f-bcd9-c3ac39050939
# ╠═7c15bf00-a691-5510-9e9a-3fbef9d04702
# ╟─7068f527-b4c6-5e20-8c54-258b0ce8d9c0
# ╠═d4d63de9-5461-55cd-b37f-f0948817ac4b
# ╠═289980a5-f3d4-5d14-8b03-070dd1d24c22
# ╟─551aba6a-a707-5a74-8f2e-43ce51a06cbb
# ╠═bc8c82da-a2b7-50c5-979c-cbab539461da
# ╟─68fec8d0-71c9-5db5-8325-e4f82e2e0747
# ╠═e6ac21a1-7b18-556b-8ee5-d1a22a721f37
# ╟─5ea050fc-41b1-521c-bfee-b90ad5fe3b9b
# ╠═eba06a10-71e2-52e3-b944-b809987032ff
# ╠═81c473ef-db1d-5fa6-a29b-69622bb4d783
# ╠═b5ad9325-26f0-5b20-aa92-ba4c6702df88
# ╟─294ef3a1-1b76-5426-b5a9-9d6a5694432f
# ╠═85e68484-1f01-51da-9c40-190b855ca59a
# ╟─db8119c7-1f54-5986-8615-6747f32131ed
# ╠═06bb615f-8348-5e72-9654-8e8e296771d4
# ╠═90da4949-a34e-5ccd-b814-d57c240487d2
# ╠═23b4e690-dea8-59c2-813c-ec557e35b788
# ╟─28de457f-1fe5-5a70-a136-a9f0c26c6d7d
# ╠═39d51f53-bee6-5d02-a341-9fcb6f0088a7
# ╠═e71ba9c0-5730-5868-aa9d-7c9f638bfd15
# ╟─5c57b4fd-7811-5fba-93af-725a563f6c9f
# ╠═44f72d9f-d1be-5afa-a6ce-0eebe1b7d5a1
# ╟─46c6d0ab-353b-5b73-8647-92bcd0fbbae3
# ╠═6efc0324-b50c-50cb-b996-01efcec21fc0
# ╠═deadbf3e-f49c-5fb0-84e2-54f695dbd1f2
# ╠═0b77edfb-79f6-502f-a179-1ac1f2ff9e7c
# ╟─29a6a9e9-0620-5de3-8c12-d9647a612436
# ╠═e95b7610-a154-5cf0-b5cb-6026a75d3fec
# ╟─f183a451-7a69-55d6-b54b-aac0e56b9eb4
# ╠═216a0d2f-dfeb-5cba-9d6d-7bfe87883f71
# ╠═c7951a01-72c1-5d80-beb9-e890aef38f21
# ╠═744b8877-51d2-508e-be26-54096f71b42b
# ╠═24743a07-f369-5212-96b3-87ff5182db76
# ╟─a4ffa839-6a89-5960-a043-f5745d9a33f0
# ╠═b3596850-4380-544e-b06f-0786ba2900cb
# ╟─bc079537-e7e8-51f7-bc46-4e0394850781
# ╠═6fe0e932-15b5-569f-8541-d7734550f77f
# ╠═7d429e66-97da-5350-ae1d-3cdfd82c2b09
# ╠═5be1643a-537c-5d31-8147-d6e65637d2d4
# ╟─c092038d-293a-5e64-b748-6abfd17e4429
# ╠═929ecfc3-4a6d-55b8-ae86-842929f09743
# ╠═1c3d6c8c-b8a5-5ca6-a2c5-54e54c5df99f
# ╠═c66bcce1-d7c6-50cf-8387-6da458a62294
# ╠═30121cb5-9791-5a67-ae52-be33f0322e75
# ╟─b9e1fac6-0cdb-5eeb-8ac2-cfc9a152b2a3
# ╠═6eb819f5-7866-577c-998e-47b97070b21c
# ╠═704c5b2f-63af-5b34-a425-61c8ae6322a7
# ╠═69d50068-6e30-5eae-97e3-6ac3bf3a135c
# ╟─fdebc24d-dc69-576d-9c5b-98a25c6bef25
# ╠═7cd96425-c7d2-541e-a651-09cddda427f0
# ╠═b442d680-6b6f-5a71-a17c-3986b7e441b6
# ╠═5e291460-28ee-5d21-9a60-08c504811859
# ╠═8b0d9da3-f6aa-5cd0-8879-c9d29fb6f861
# ╠═dd79902f-7b61-5e88-8286-ba0bc7494fd6
# ╟─73d6934f-c094-5354-8e45-963ed668f1e8
# ╠═97226f1e-7482-5742-996b-6d8c9941eb6b
# ╠═50157fde-b3df-5dad-a108-5c1ddd8d6c12
# ╟─8a04633a-55c6-4cb2-b590-2621fd01896c
# ╠═f3db3fdd-5f25-4e18-b023-c602c477a6f9
# ╠═f1efb865-b0cb-414c-8b56-a65ee5d737b3
# ╠═7ef52d80-8f76-4e3c-b382-54077cd6864f
# ╠═0709ab72-c846-43b7-9711-119b7a62bf2d
# ╠═6ce3dde2-ff7f-4605-be7d-0de28864a468
# ╠═2411659d-a7f7-4e96-a248-b141db104634
# ╟─453ca63a-a764-4e66-993c-53cc7221dc82
# ╟─45e0d634-33c1-5554-83a5-9ba5ccd47d3c
