# what exactly is the definition of δ = δ₀ .- Δ(z)
# --> centered around 0, corresponds to input wavenumbers δ₀, all in normalized units without offset
# why do the lb and ub definitions change from 0.0 and 2.0 to 0.0 and -2.0?
# What is the problem with the phase heatmaps again?
# In waveguide simulation: warum plt = heatmap(sort!(<<<<<<kappa_z(sol.t)>>>>>>>>>>>), sort!(real.(δ)), angle.(A), ylabel="δ", xlabel="z", title="Reflection Φ_A")?
#TODO: Fix heatmap plotting
# --> need to alter save at position as in simulation and write function to extract A and B
# heatmaps in simulation have a Problem! decouple delat and z!

using Dates, DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW, Interpolations
using Optimization, OptimizationBBO


# Get the current date and time
now = Dates.now()
timestamp = Dates.format(now, "yyyy-mm-dd_HH-MM-SS")

npts = 50

function coupled_mode_equations!(du::Array{ComplexF64,2}, u::Array{ComplexF64,2}, params, z)
    # Unpack parameters
    κ, Δ, δ₀ = params
    # z = 1.66666

    # κ = p[1](z)
    # κ = κ.(z)        # Evaluate the coupling coefficient for the current position
    κ = sin.(z)
    δ = δ₀ .- Δ.(z)   # Compute detuning 

    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]
    # println()
    # println("size of delta, kappa, A and B inside coupled_mode_equations")
    # print(size(δ))
    # print(size(κ))
    # print(size(A))
    # print(size(B))
    # Compute RHS of the coupled mode equations
    @. dA = -1im * δ * A + κ * B
    @. dB = 1im * δ * B + conj(κ) * A
end

# Range of detunings to cover
δ₀ = collect(-3:0.05:3) # Detuning (normalized units) 

# Length of the waveguide
L = 10.0

# Inintial conditions
u0 = Array{ComplexF64,2}(undef, (size(collect(-3:0.05:3), 1), 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0

# Target reflection coefficient (intensity reflection coefficient)
# target = abs.(collect(-3:0.05:3)) .< 1.0
target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) # two bandgaps # try to make a own guess. # make connection to Haus 2 kappa guess for inf grating
# target = abs.(δ).^2 # Aplitude cant be > 1 as it is normalized...

function eval(u, p)
    δ₀ = p

    # Defining interpolation functions for κ and Λ
    κ = scale(interpolate(u[1:npts], BSpline(Linear())), range(0, L, length=npts))
    Δ = scale(interpolate(u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))
    # z_values = collect(LinRange(0, npts, npts))
    z_intermediate = collect(LinRange(0, L, npts))
    κ_intermediate = κ(z_intermediate)
    Δ_intermediate = Δ(z_intermediate)
    δ₀_intermediate = collect(LinRange(-3,3,npts))
    δ_intermediate = δ₀_intermediat .- Δ_intermediate
    # Create the ODE problem
    params = (κ, Δ, δ₀)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    t = sol_coupled_modes.u[1][:, 2] ./ sol_coupled_modes.u[end][:, 2]
    r = sol_coupled_modes.u[end][:, 1] ./ sol_coupled_modes.u[end][:, 2]

    return r, t, κ_intermediate, Δ_intermediate, δ_intermediate, δ₀_intermediate, z_intermediate
end

function get_A_and_B(p)

    number_of_gridpoints_in_z_for_heatmap = 999 # Defines z dimension of A and B needs to equal size(z_values) - 1
    δ₀ = collect(LinRange(-L,L,1000)) # Defines δ dimension of A and B in the heatmap

    u0 = Array{ComplexF64, 2}(undef, (length(δ₀), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    # prob = ODEProblem(coupled_mode_equations!, u0, (0, L), p)
    prob_coupled_modes_all_z = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), p)
    sol_coupled_modes_all_z = solve(prob_coupled_modes_all_z, RK4(), reltol=1e-6, abstol=1e-6, saveat=L/number_of_gridpoints_in_z_for_heatmap)

    # print(sol_coupled_modes_all_z.t)
    
    # intermediate_kappa_values = p[1].(z_values)
    # plt1 = plot(z_values, intermediate_kappa_values, label="kappa values", marker=:circle, title= "intermediate kappa values plotted in get_r_of_mode_a", xlabel="z", ylabel="kappa_z(z)", legend=:top)
    # display(plt1)
    # # print(p[1].(z_values))

    u = sol_coupled_modes_all_z.u
    println("print size of u")
    print(size(u))
    u = cat(u..., dims=3)
    # r = u  ./ u[:,:,end]
    A = u[:,1,:]./u[:,2,end]
    B = u[:,2,:]./u[:,2,end]
    println()
    println("size A inside get_r_of_mode_")
    print(size(A))
    
    #Frage: How is sol.u defined here? 
    # print(size(sol.u[1])) # warum is size(sol.u[1]) = (121, 2) ??? 
    # print(size(sol.u[end][:, 1])) # Is this A? 
    # println(sol.u[end][:, 2])
    
    # δ₀ = p

    # # Defining interpolation functions for κ and Λ
    # κ = scale(interpolate(u[1:npts], BSpline(Cubic())), range(0, L, length=npts))
    # Δ = scale(interpolate(u[npts+1:end], BSpline(Cubic())), range(0, L, length=npts))

    # # Create the ODE problem
    # params = (κ, Δ, δ₀)
    # prob = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # # Only evaluate the solution a 0 and L (we only need the initial and final values)
    # sol = solve(prob, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob.tspan) # only save at prob.tspan need to alter for heatmaps


    # Transmission and reflection coefficients
    # t = sol.u[1][:, 2] ./ sol.u[end][:, 2]
    # r = sol.u[end][:, 1] ./ sol.u[end][:, 2]
    # u = sol.u
    # u = cat(u..., dims=3)

    # A = sol.u[end][:, 1]
    # B = sol.u[end][:, 2]

    return A, B
end

i = 0

function objective_reflection(u, p)
    """
    Objective function for the optimization problem

    u: Array - Optimization variables
    p: Array - Problem parameters
    """
    r, t, κ_intermediate, Δ_intermediate, δ_intermediate, δ₀_intermediat, z_intermediate  = eval(u, p)
    global i += 1

    # Plot the difference between the reflection and the target
    if i % 500 == 0
        # print individual plots
        p1 = plot(collect(-3:0.05:3), abs2.(r) .- target, label="Difference", legend=:top, title="Iteration $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.05:3), abs2.(r), label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), target, label="target reflection", marker=:circle, linestyle=:dash)
        p2 = plot(0:0.05:L, κ_intermediate, xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, label="Optimized coupling coefficient κ(z)")
        p3 = plot(0:0.05:L, Δ_intermediate, xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, label="Optimized Δ(z)")
        plot!(0:0.05:L, δ₀_intermediat, xlabel="z", ylabel="δ₀(z)", marker=:cross, linestyle=:dot, label="Optimized δ₀(z)")
        plot!(z_intermediate, δ_intermediate, xlabel="z", ylabel="δ(z)", marker=:cross, linestyle=:dot, label="Optimized δ(z)")
        # Combine the plots into one figure with a 3x1 layout
        triple_intermediat_plot = plot(p1, p2, p3, layout=(3, 1), size=(600, 800))

        # Display the combined figure
        savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\optimization intermediat steps\\optimization_triple_intermediat_step_$i.png")
        display(triple_intermediat_plot)


    end

    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return sum(abs2.(abs2.(r) .- target)) # only two abs2 here for well behaved cost function --> smooth optim function 
end

function objective_transmission(u, p)
    """
    Objective function for the optimization problem

    u: Array - Optimization variables
    p: Array - Problem parameters
    """
    r, t, κ_intermediate, Δ_intermediate, δ_intermediate, δ₀_intermediat, z_intermediate = eval(u, p)
    global i += 1

    # Plot the difference between the reflection and the target
    if i % 500 == 0
        plt = plot(collect(-3:0.05:3), abs2.(abs2.(t)) .- target, label="Difference", legend=:bottom, title="Transmission - Iteration $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.05:3), abs2.(abs2.(t)), label="current transmission", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), target, label="target transmission", marker=:circle, linestyle=:dash)
        savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\optimization intermediat steps\\optimization_transmission_intermediat_step_$i.png")
        display(plt)

    end

    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return sum(abs2.(abs2.(t) .- target))
end

function plot_heatmap_over_z_and_δ_for_transmission_and_reflection(p) # B is the transmitted mode A the reflected mode
    A, B = get_A_and_B(p)
    println()
    println("print size of A")
    print(size(A))
    println()
    println("print size of B")
    print(size(B))
    number_of_gridpoints_in_z_for_heatmap = 1000
    z_values = collect(LinRange(0, L, number_of_gridpoints_in_z_for_heatmap))
    println()
    println("print size of z_values")
    print(size(z_values))
    println()
    
    # Unpack parameters
    κ, Δ, δ₀ = p
    println()
    println("size of real.(δ₀) in plot_heat")
    print(size(real.(δ₀)))
    κ = κ(z_values)        # Evaluate the coupling coefficient for the current position
    Δ = Δ(z_values)   # Compute detuning

    # print(δ₀)
    # δ = δ₀ .- Δ(z_values)   # Compute detuning 
    δ = δ₀ .- Δ   # Compute detuning
    println()
    println("size of real.(δ) in plot_heat")
    print(size(real.(δ)))

    plt = plot(z_values,δ, label="δ(z)", xlabel="z", ylabel="detuning")
    plot!(z_values,δ₀, label="δ₀(z)", xlabel="z", ylabel="detuning")
    plot!(z_values, sort(Δ), label="Δ(z)", xlabel="z", ylabel="Δ")
    display(plt)
    #Amplitude
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), abs2.(A), ylabel="δ", xlabel="z", title="Reflection |A|^2")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\optimization_heatmap_over_z_and_δ_for_reflection_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), abs2.(B), ylabel="δ", xlabel="z", title="Transmission |B|^2")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\optimization_heatmap_over_z_and_δ_for_transmisson_amplitude_$timestamp.png")
    display(plt)
    #Phase
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), angle.(A), ylabel="δ", xlabel="z", title="Reflection Φ_A")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\optimization_heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), angle.(B), ylabel="δ", xlabel="z", title="Transmission Φ_B")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\optimization_heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)
end


# The optimization variable(s)
xκ = 0.5*ones(npts)
xΛ = zeros(npts) # should be \Delta here
xΛ[1:20] .= -1.0
xΛ[21:end] .= -1.0
x0 = vcat(xκ, xΛ)

# Problem parameters (i.e. constant, the algo does not touch these values)
p = δ₀

# Coupling definition: look it up. between 0 and inf
# Define bounds
lb = Array{Float64}(undef, 1, length(xκ) + length(xΛ))
ub = Array{Float64}(undef, 1, length(xκ) + length(xΛ))
lb[1:length(xκ)] .= 0.0
ub[1:length(xκ)] .= 2.0
lb[length(xκ)+1:end] .= -2
ub[length(xκ)+1:end] .= 2

# Sovle optimization problem
prob_optim = OptimizationProblem(objective_reflection, x0, p, lb=lb, ub=ub)
# prob = OptimizationProblem(objective_transmission, x0, p, lb=lb, ub=ub)
sol_optim = solve(prob_optim, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxtime=20.0)


# Extracting the optimized κ and Λ
κ = scale(interpolate(sol_optim.u[1:npts], BSpline(Linear())), range(0, L, length=npts))
Δ = scale(interpolate(sol_optim.u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))

# Reflection spectrum
h = plot(collect(-3:0.05:3), target, label="Target", xlabel="δ", ylabel="Amplitude", marker=:circle, linestyle=:dash)
plot!(collect(-3:0.05:3), abs2.(eval(x0, p)[1]), label="Initial guess")
plot!(collect(-3:0.05:3), abs2.(eval(sol_optim.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)
display(h)

# # Transmission spectrum
# h = plot(collect(-3:0.05:3), target, label="Target", xlabel="δ", ylabel="Amplitude", marker=:circle, linestyle=:dash)
# plot!(collect(-3:0.05:3), abs2.(eval(x0, p)[2]), label="Initial guess")
# plot!(collect(-3:0.05:3), abs2.(eval(sol_optim.u, p)[2]), label="Optimized", marker=:diamond, linestyle=:dot)
# display(h)

# Plot actual points we are optimizing on into the results to avoid interpolation errors
# Plotting κ - Coupling coefficient as function of the position  
h = plot(0:0.05:L, κ(0:0.05:L), xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, label="Optimized coupling coefficient κ(z)")
display(h)

# Plotting Δ 
h = plot(0:0.05:L, Δ(0:0.05:L), xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, label="Optimized Δ(z)")
display(h)

# Plotting heatmap over z and δ for phase and amplitude of mode A and B (reflection and transmission)
# params = κ(0:0.05:L), Δ(0:0.05:L), δ₀
# z = collect(LinRange(0, L, 121))
δ₀_heatmap = collect(LinRange(-3,3,1000))
params = (κ, Δ, δ₀_heatmap)
plot_heatmap_over_z_and_δ_for_transmission_and_reflection(params)
