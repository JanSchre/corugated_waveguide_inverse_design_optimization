0using Pkg
Pkg.activate(".")
Pkg.instantiate()

include("CoupledMode.jl")
include("Objectives.jl")
include("Visualization.jl")
include("FieldMapPlot.jl")

using .CoupledMode
using .Objectives
using .Visualization
using Optimization, OptimizationBBO
using Plots\
using DSP

# Define simulation parameters
const L = 1000.0
const npts = 21
const δ₀ = collect(LinRange(-3, 3, 121))
const amplitude_target = abs.(δ₀) .< 3.1  # Flat amplitude target

# Initial guess: symmetric Δ, flat κ with edge tapering
vec_Δ = vcat(collect(LinRange(0, L, npts)), collect(LinRange(-0.5, 0.5, npts)))
vec_κ = vcat(collect(LinRange(0, L, npts)), 0.5 .* ones(npts))
vec_κ[npts+1] = 0.0
vec_κ[end] = 0.0
vec_0 = vcat(vec_κ, vec_Δ)  # Ensure vec_0 has size 4 * npts

# Bounds for optimization
lb = copy(vec_0); ub = copy(vec_0)
# Allow tuning of y_κ and y_Δ within ranges
lb[npts+1:2npts] .= 0.0; ub[npts+1:2npts] .= 0.18
lb[3npts+1:end] .= -0.6; ub[3npts+1:end] .= 0.6

# Fix endpoints in x for κ and Δ
lb[1] = 0.0; ub[1] = 0.0
lb[npts] = L; ub[npts] = L
lb[2npts+1] = 0.0; ub[2npts+1] = 0.0
lb[3npts] = L; ub[3npts] = L

# Fix κ edges to zero
lb[npts+1] = 0.0; ub[npts+1] = 0.0
lb[2npts] = 0.0; ub[2npts] = 0.0

# Optimization problem setup
prob = OptimizationProblem((u, p) -> objective_transmission(u, δ₀; amplitude_target=amplitude_target), vec_0, [], lb=lb, ub=ub)
sol = solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited(); maxtime=10.0)

# Evaluate result
t, _, _, _, _, _, _ = eval_transmission(sol.u, δ₀)
plt = plot_amplitude_phase_comparison(δ₀, t, amplitude_target, "Transmission")
savefig("optimized_transmission.png")
display(plt)