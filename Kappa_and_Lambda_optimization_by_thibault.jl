using Dates, DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW, Interpolations
using Optimization, OptimizationBBO

# Define the path to the folder where all plots will be saved
plots_folder_path = "D:/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/Two_Bandgaps_BBO_17.06.24_800s_kappa_const_1point4_delta_const_zero_v1/"
# Function to ensure the plots folder exists, creates it if it doesn't
function ensure_plots_folder_exists(path)
    if !isdir(path)
        mkpath(path)
    end
end

# Ensure the plots folder exists
ensure_plots_folder_exists(plots_folder_path)

# Get the current date and time
now = Dates.now()
timestamp = Dates.format(now, "yyyy-mm-dd_HH-MM-SS")

# Define the maximum time for the optimization
max_time_optim = 10 # seconds
# Define the number of points in the optimization grid
npts = 50

# Range of detunings to cover
δ₀ = collect(-3:0.05:3) # Detuning (normalized units) 

# Length of the waveguide
L = 20.0

global objective_function_values = []

function coupled_mode_equations!(du::Array{ComplexF64,2}, u::Array{ComplexF64,2}, params, z)
    # Unpack parameters
    κ, Δ, δ₀ = params
    κ = κ(z)        # Evaluate the coupling coefficient for the current position
    δ = δ₀ .- Δ(z)   # Compute detuning 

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


# Inintial conditions
u0 = Array{ComplexF64,2}(undef, (size(collect(-3:0.05:3), 1), 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0

# Target reflection coefficient (intensity reflection coefficient)
# target = abs.(collect(-3:0.05:3)) .< 1.0
target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) # two bandgaps # try to make a own guess. # make connection to Haus 2 kappa guess for inf grating
# target = abs.(δ).^2 # Aplitude cant be > 1 as it is normalized...

function eval_reflection(u, p)
    δ₀ = p

    # Defining interpolation functions for κ and Λ
    κ = scale(interpolate(u[1:npts], BSpline(Linear())), range(0, L, length=npts))
    Δ = scale(interpolate(u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))
    
    # z_values = collect(LinRange(0, npts, npts))
    z_intermediate = collect(LinRange(0, L, npts))
    κ_intermediate = κ(z_intermediate)
    Δ_intermediate = Δ(z_intermediate)
    # δ₀_intermediate = collect(LinRange(-3,3,npts))
    # δ_intermediate = δ₀_intermediate .- Δ_intermediate
    
    # Create the ODE problem
    params = (κ, Δ, δ₀)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    # t = sol_coupled_modes.u[1][:, 2] ./ sol_coupled_modes.u[end][:, 2]
    r = sol_coupled_modes.u[end][:, 1] ./ sol_coupled_modes.u[end][:, 2]

    # return r, t, κ_intermediate, Δ_intermediate, δ_intermediate, δ₀_intermediate, z_intermediate
    return r, κ_intermediate, Δ_intermediate
end

function eval_transmission(u, p)
    δ₀ = p

    # Defining interpolation functions for κ and Λ
    κ = scale(interpolate(u[1:npts], BSpline(Linear())), range(0, L, length=npts))
    Δ = scale(interpolate(u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))
    
    # z_values = collect(LinRange(0, npts, npts))
    z_intermediate = collect(LinRange(0, L, npts))
    κ_intermediate = κ(z_intermediate)
    Δ_intermediate = Δ(z_intermediate)
    # δ₀_intermediate = collect(LinRange(-3,3,npts))
    # δ_intermediate = δ₀_intermediate .- Δ_intermediate
    
    # Create the ODE problem
    params = (κ, Δ, δ₀)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    t = sol_coupled_modes.u[1][:, 2] ./ sol_coupled_modes.u[end][:, 2]
    # r = sol_coupled_modes.u[end][:, 1] ./ sol_coupled_modes.u[end][:, 2]

    # return r, t, κ_intermediate, Δ_intermediate, δ_intermediate, δ₀_intermediate, z_intermediate
    return t, κ_intermediate, Δ_intermediate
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

    u = sol_coupled_modes_all_z.u
    println("print size of u")
    print(size(u))
    u = cat(u..., dims=3)
    A = u[:,1,:]./u[:,2,end]
    B = u[:,2,:]./u[:,2,end]
    println()
    println("size A inside get_r_of_mode_")
    print(size(A))

    return A, B
end

i = 0

function objective_reflection(u, p)
    """
    Objective function for the optimization problem for the reflection

    u: Array - Optimization variables
    p: Array - Problem parameters
    """
    r, κ_intermediate, Δ_intermediate  = eval_reflection(u, p)
    global i += 1
    
    objective_function_value = sum(abs2.(abs2.(r) .- target))
    push!(objective_function_values, objective_function_value)
    
    # Plot intermediate steps of the optimization
    if i % 100 == 0
        # print individual plots
        p1 = plot(collect(-3:0.05:3), abs2.(r) .- target, label="Difference", legend=:bottom, title="CorruWaveOptim (BBO)  - Iter $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.05:3), abs2.(r), label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), target, label="target reflection", marker=:circle, linestyle=:dash)
        p2 = plot(LinRange(0,L,50), κ_intermediate, xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:bottom, label="Optimized coupling coefficient κ(z)")
        p3 = plot(LinRange(0,L,50), Δ_intermediate, xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:bottom, label="Optimized Δ(z)")
        p4 = plot(objective_function_values, xlabel="Iteration", ylabel="cost", title="Objective function values: difference to target amplitude", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        
        # Combine the plots into one figure with a 3x1 layout
        triple_intermediat_plot = plot(p1, p2, p3, p4, layout=(4, 1),  size=(600, 800))
        savefig(plots_folder_path * "optimization_triple_intermediat_step_reflection_$i.png")
        display(triple_intermediat_plot)
    end
    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return objective_function_value # only two abs2 here for well behaved cost function --> smooth optim function 
end

function objective_transmission(u, p)
    """
    Objective function for the optimization problem for the transmission

    u: Array - Optimization variables
    p: Array - Problem parameters
    """
    t, κ_intermediate, Δ_intermediate = eval_transmission(u, p)
    global i += 1

    # Plot intermediate steps of the optimization
    if i % 100 == 0
        # print individual plots
        p1 = plot(collect(-3:0.05:3), abs2.(t) .- target, label="Difference", legend=:bottom, title="CorruWaveOptim (BBO) transmission - Iter $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.05:3), abs2.(t), label="current transmission", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), target, label="target transmission", marker=:circle, linestyle=:dash)
        p2 = plot(LinRange(0,L,50), κ_intermediate, xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:bottom, label="Optimized coupling coefficient κ(z)")
        p3 = plot(LinRange(0,L,50), Δ_intermediate, xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:bottom, label="Optimized Δ(z)")
        
        
        # Combine the plots into one figure with a 3x1 layout
        triple_intermediat_plot = plot(p1, p2, p3, layout=(3, 1),  size=(600, 800))
        savefig(plots_folder_path * "optimization_triple_intermediat_step_transmission_$i.png")
        display(triple_intermediat_plot)
    end

    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return sum(abs2.(abs2.(t) .- target)) # only two abs2 here for well behaved cost function --> smooth optim function 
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

    #Amplitude
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), abs2.(A), ylabel="δ", xlabel="z", title="Reflection |A|^2")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), abs2.(B), ylabel="δ", xlabel="z", title="Transmission |B|^2")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_amplitude_$timestamp.png")
    display(plt)
    #Phase
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), angle.(A), ylabel="δ", xlabel="z", title="Reflection Φ_A")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), angle.(B), ylabel="δ", xlabel="z", title="Transmission Φ_B")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)
end


# The optimization variable(s)
# Initial guess for corrugation profile
xκ = 1.4*ones(npts)
xΔ = zeros(npts) 
npts_half = Int(npts*0.5)
# xΔ[1:npts_half-5] .= 1.0
# xΔ[npts_half-5+1:npts_half+1+5-1] .= 1.0
# xΔ[npts_half+1+5:end] .= -1.0
# xΔ[1:npts_half] .= 1.0
# xΔ[npts_half+1:end] .= -1.0
x0 = vcat(xκ, xΔ)

# Problem parameters (i.e. constant, the algo does not touch these values)
p = δ₀

# Coupling definition: look it up. between 0 and inf
# Define bounds
lb = Array{Float64}(undef, 1, length(xκ) + length(xΔ))
ub = Array{Float64}(undef, 1, length(xκ) + length(xΔ))
lb[1:length(xκ)] .= 0.0
ub[1:length(xκ)] .= 2.0
lb[length(xκ)+1:end] .= -2
ub[length(xκ)+1:end] .= 2

# Sovle optimization problem
prob_optim = OptimizationProblem(objective_reflection, x0, p, lb=lb, ub=ub)
# prob = OptimizationProblem(objective_transmission, x0, p, lb=lb, ub=ub)
sol_optim = solve(prob_optim, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxtime=max_time_optim)


# Extracting the optimized κ and Λ
κ = scale(interpolate(sol_optim.u[1:npts], BSpline(Linear())), range(0, L, length=npts))
Δ = scale(interpolate(sol_optim.u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))

# Reflection spectrum
h = plot(collect(-3:0.05:3), target, label="Target", xlabel="δ", ylabel="Amplitude", marker=:circle, linestyle=:dash)
plot!(collect(-3:0.05:3), abs2.(eval_reflection(x0, p)[1]), label="Initial guess")
plot!(collect(-3:0.05:3), abs2.(eval_reflection(sol_optim.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_target_initial_guess_$timestamp.png")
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
