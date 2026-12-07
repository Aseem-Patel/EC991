"""
EC991 week 9 lab: heterogeneous agents in continuous time.

Part A, simulating randomness in continuous time (lecture, Part 1):

  diffusions.jl   Euler-Maruyama for any diffusion dx = μ(x) dt + σ(x) dW,
                  Brownian motion, Ornstein-Uhlenbeck (with its exact step and
                  moments), the Poisson count and a state that switches at
                  Poisson rates

Part B, the Huggett model in continuous time (lecture, Part 5):

  huggett.jl      the household's HJB equation with two income states on a
                  wealth grid: the upwind scheme, the borrowing limit as a
                  boundary condition, the 2I x 2I matrix A, the implicit method
  income_diffusion.jl  income that follows an Ornstein-Uhlenbeck diffusion on a
                  grid of J points instead of two states: the J x J matrix of
                  income moves and the (IJ) x (IJ) matrix A
  distribution.jl the Kolmogorov forward equation on the grid: A'g = 0 for the
                  stationary density, g moved forward in time, and households
                  simulated one by one for comparison
  equilibrium.jl  asset supply S(r) and the equilibrium interest rate by
                  bisection

Nothing here plots, prints or times. That lives in the run scripts.
"""
module EC991Week9

using LinearAlgebra
using SparseArrays
using Random

include("diffusions.jl")
include("huggett.jl")
include("income_diffusion.jl")
include("distribution.jl")
include("equilibrium.jl")

export Diffusion, brownian_motion, ornstein_uhlenbeck, geometric_brownian_motion, simulate,
       ou_mean, ou_variance, simulate_ou_exact, poisson_count, two_state_path, time_shares
export Households, Huggett, IncomeDiffusion, income_grid, income_generator, income_density, asset_grid, utility, upwind, drift_matrix, switching_matrix, transition_matrix, hjb_residual,
       initial_guess, HJBSolution, solve_hjb
export stationary_density, kf_step, kf_path, simulate_households
export asset_supply, Equilibrium, solve_equilibrium

end
