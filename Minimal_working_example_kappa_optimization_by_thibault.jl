# Minimal working example
using DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW, Interpolations
using Optimization, OptimizationBBO

function coupled_mode_equations!(du::Array{ComplexF64,2}, u::Array{ComplexF64,2}, p, z)
    # Unpack parameters
    κ, δ = p
    κ = κ(z)    # Evaluate the coupling coefficient for the current position

    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]

    # Compute RHS of the coupled mode equations
    @. dA = -1im * δ * A + κ * B
    @. dB = 1im * δ * B + conj(κ) * A
end

# Parameters
L = 5.0 # Length (normalized units)
δ = collect(-3:0.05:3) # Detuning (normalized units) 

# Inintial conditions
u0 = Array{ComplexF64,2}(undef, (size(δ, 1), 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0

# Target reflection coefficient (intensity reflection coefficient)
target = abs.(δ) .< 1.0

function eval(x, p)
    # Coupling coefficient is a lerp function of the position
    κ = scale(interpolate(x, BSpline(Cubic())), range(0, L, length=size(x, 1)))

    # Create the ODE problem
    params = (κ, p)
    prob = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol = solve(prob, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob.tspan)

    # Transmission and reflection coefficients
    t = sol.u[1][:, 2] ./ sol.u[end][:, 2]
    r = sol.u[end][:, 1] ./ sol.u[end][:, 2]

    return r, t
end


difference_to_target_counter = 0

#  Objective function
function objective(x, p)
    r, t = eval(x, p)
    global difference_to_target_counter += 1
    
    # Plot the difference between the reflection and the target
    if difference_to_target_counter % 100 == 0
        plt = plot(δ, abs2.(abs2.(r)) .- target, label="Reflection", title="Difference between reflection and target")
        display(plt)
    end

    # Cost function
    return sum(abs2.(abs2.(r) .- target))
end

x0 = ones(8)   # Initial guess
p = δ           # Parameters
prob = OptimizationProblem(objective, x0, p, lb=zeros(size(x0)), ub=2 * ones(size(x0)))
sol = solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxtime=20.0)

# Reflection spectrum
h = plot(δ, target, label="Target", xlabel="δ", ylabel="Amplitude")
plot!(δ, abs2.(eval(x0, p)[1]), label="Initial guess")
plot!(δ, abs2.(eval(sol.u, p)[1]), label="Optimized")
display(h)

# Coupling coefficient as function of the position  
kappa = scale(interpolate(sol.u, BSpline(Cubic())), range(0, L, length=size(sol.u, 1)))
h = plot(0:0.01:L, kappa(0:0.01:L), xlabel="z", ylabel="κ(z)", label="Optimized coupling coefficient")
display(h)