# Minimal working example
using DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW, Interpolations
using Optimization, OptimizationBBO

npts = 50

function coupled_mode_equations!(du::Array{ComplexF64,2}, u::Array{ComplexF64,2}, params, z)
    # Unpack parameters
    κ, Δ, δ₀ = params
    κ = κ(z)        # Evaluate the coupling coefficient for the current position
    δ = δ₀ .- Δ(z)   # Compute detuning as a function of the corrugation wavelength

    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]

    # Compute RHS of the coupled mode equations
    @. dA = -1im * δ * A + κ * B
    @. dB = 1im * δ * B + conj(κ) * A
end

# Range of detunings to cover
δ₀ = collect(-3:0.05:3) # Detuning (normalized units) 

# Length of the waveguide
L = 40.0

# Inintial conditions
# u0 = Array{ComplexF64,2}(undef, (size(collect(-3:0.05:3), 1), 2))
u0 = Array{ComplexF64,2}(undef, (size(collect(LinRange(-3,3,2000)), 1), 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0

# Target reflection coefficient (intensity reflection coefficient)
# target = abs.(collect(-3:0.05:3)) .< 1.0
target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) # two bandgaps
# target = abs.(δ).^2 # Aplitude cant be > 1 as it is normalized...

function eval(u, p)
    δ₀ = p

    # Defining interpolation functions for κ and Λ
    κ = scale(interpolate(u[1:npts], BSpline(Cubic())), range(0, L, length=npts))
    Δ = scale(interpolate(u[npts+1:end], BSpline(Cubic())), range(0, L, length=npts))

    # Create the ODE problem
    params = (κ, Δ, δ₀)
    prob = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol = solve(prob, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob.tspan)

    # Transmission and reflection coefficients
    t = sol.u[1][:, 2] ./ sol.u[end][:, 2]
    r = sol.u[end][:, 1] ./ sol.u[end][:, 2]

    return r, t
end

i = 0

function objective(u, p)
    """
    Objective function for the optimization problem

    u: Array - Optimization variables
    p: Array - Problem parameters
    """
    # println(p)
    r, t = eval(u, p)

    global i += 1
    # Plot the difference between the reflection and the target
    if i % 5000 == 0
        plt = plot(collect(-3:0.05:3), abs2.(abs2.(r)) .- target, label="Difference", legend=:top, title="Iteration $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.05:3), abs2.(abs2.(r)), label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), target, label="target reflection", marker=:circle, linestyle=:dash)
        display(plt)
    end

    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return sum(abs2.(abs2.(r) .- target))
end

# The optimization variable(s)
xκ = ones(npts)
xΛ = zeros(npts)
x0 = vcat(xκ, xΛ)

# Problem parameters (i.e. constant, the algo does not touch these values)
p = δ₀

# Define bounds
lb = Array{Float64}(undef, 1, length(xκ) + length(xΛ))
ub = Array{Float64}(undef, 1, length(xκ) + length(xΛ))
lb[1:length(xκ)] .= 0.0
ub[1:length(xκ)] .= 2.0
lb[length(xκ)+1:end] .= -2
ub[length(xκ)+1:end] .= 2

# Sovle optimization problem
prob = OptimizationProblem(objective, x0, p, lb=lb, ub=ub)
sol = solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxtime=15.0)


# Extracting the optimized κ and Λ
κ = scale(interpolate(sol.u[1:npts], BSpline(Cubic())), range(0, L, length=npts))
Δ = scale(interpolate(sol.u[npts+1:end], BSpline(Cubic())), range(0, L, length=npts))

# Reflection spectrum
h = plot(collect(-3:0.05:3), target, label="Target", xlabel="δ", ylabel="Amplitude", marker=:circle, linestyle=:dash)
plot!(collect(-3:0.05:3), abs2.(eval(x0, p)[1]), label="Initial guess")
plot!(collect(-3:0.05:3), abs2.(eval(sol.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)


# Plotting κ - Coupling coefficient as function of the position  
h = plot(0:0.05:L, κ(0:0.05:L), xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, label="Optimized coupling coefficient")
display(h)

# Plotting Λ - Coupling coefficient as function of the position  
h = plot(0:0.05:L, Δ(0:0.05:L), xlabel="z", ylabel="Λ(z)", marker=:cross, linestyle=:dot, label="Optimized corrugation wavelength")
display(h)