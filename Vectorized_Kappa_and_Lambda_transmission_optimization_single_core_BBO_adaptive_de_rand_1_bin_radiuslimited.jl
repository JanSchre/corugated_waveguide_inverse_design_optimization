using Dates, DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW, Interpolations,CSV ,DataFrames
using Optimization, OptimizationBBO, LsqFit

# Define the path to the folder where all plots will be saved
# local path
plots_folder_path = "D:/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/130824_test/" #Bragg_mirror_reflection_optim_second_run_2000s_Laptop #130824_V2_transmission_quadratic_phase_perfect_transmission
# remote path
# plots_folder_path = "/home/schreibj/Documents/corugated_waveguide_simulation/D/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/unwrapping_error_test"
# quadratic_phase_optim_flat_amp_target_6000s_close_initial_conditions_26.07.24

# Function to ensure the plots folder exists, creates it if it doesn't
function ensure_plots_folder_exists(path)
    if !isdir(path)
        mkpath(path)
    end
end

# Ensure the plots folder existsF
ensure_plots_folder_exists(plots_folder_path)

# Get the current date and time
now = Dates.now()
const timestamp = Dates.format(now, "yyyy-mm-dd_HH-MM-SS")

# Define the maximum time for the optimization
const max_time_optim = 20 # seconds
# Define the number of points in the optimization grid
const npts = 20
# Load the optimization parameters
load_optimization_parameters = false
csv_file_path_optimized_corrugation_parameters = raw"D:\Documents\CFEL\Masterthesis\Local Code\Plots\optimization intermediat steps\130824_transmission_quadratic_phase_perfect_transmission\results_optimized_parameters.csv"
 

# Range of detunings to covers
const δ₀ = collect(-3:0.05:3) # Detuning (normalized units) 

# Length of the waveguide
const L = 20.0

# Define a global arrays for the objective function values 
global objective_function_values_diff_to_amplitude_target = []
global objective_function_values_diff_to_phase_target = []
global objective_function_values_smoothness_condition = []
# Define global arrays for amplitude and phase values for reflection and transmission for extraction
global reflection_amplitude_and_phase_array = [[], []]
global transmission_amplitude_and_phase_array = [[], []]
global reflection_amplitude_and_phase_array = [[], []]
global optimized_parameters_array = [[], []]


# Inintial conditions
u0 = Array{ComplexF64,2}(undef, (size(collect(-3:0.05:3), 1), 2))
# For benchmarking:
# u0 = Array{ComplexF64,2}(undef, (size(collect(LinRange(-3,3,2000)), 1), 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0

## Amplitude_target
## Flat band
amplitude_target = abs.(collect(-3:0.05:3)) .< 3.1
## One bandgap
# amplitude_target = abs.(collect(-3:0.05:3)) .< 1.0
## Two bandgaps
# amplitude_target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) # two bandgaps # try to make a own guess. # make connection to Haus 2 kappa guess for inf grating
## Three bandgaps
# amplitude_target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) .| (abs.(δ₀ .+ 2.5) .< 0.5) .| (abs.(δ₀ .- 2.5) .< 0.5) # four bandgaps
# amplitude_target = abs.(δ).^2 # Aplitude cant be > 1 as it is normalized...

## Phase_target
## quadratic phase
phase_target = 5*δ₀.^2


function coupled_mode_equations!(du::Array{ComplexF64,2}, u::Array{ComplexF64,2}, params, z)
    # Unpack parameters
    κ, Δ, δ₀ = params
    κ = κ(z)        # Evaluate the coupling coefficient for the current position
    δ = δ₀ .- Δ(z)   # Compute detuning 

    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]

    # Compute RHS of the coupled mode equations
    @. dA = -1im * δ * A + κ * B
    @. dB = 1im * δ * B + conj(κ) * A
end

function eliminate_jumps(data::Vector{Float64}, threshold::Float64)
    n = length(data)
    corrected_data = copy(data)  # Create a copy of the data to modify
    jump_adjustments = Float64[]  # Array to store the size of adjustments

    # Calculate differences and identify jumps
    for i in 2:n
        delta = corrected_data[i] - corrected_data[i-1]
        if abs(delta) > threshold
            push!(jump_adjustments, delta)  # Store the delta that exceeds the threshold
        else
            push!(jump_adjustments, 0.0)  # No adjustment needed
        end
    end

    # Apply adjustments for detected jumps
    for i in 2:n
        if jump_adjustments[i-1] != 0  # Check if there was a jump
            adjustment = jump_adjustments[i-1]
            # Decide direction of the adjustment
            if adjustment > threshold
                corrected_data[i:end] .-= adjustment
            elseif adjustment < -threshold
                corrected_data[i:end] .+= -adjustment
            end
        end
    end

    return corrected_data
end

function eliminate_jumps_2d(data::Array{Float64, 2}, threshold::Float64 = 2.5, dim::Int = 2)
    n1, n2 = size(data)
    corrected_data = copy(data)  # Create a copy of the data to modify

    if dim == 1  # Eliminate jumps along rows
        for j in 1:n2
            corrected_data[:, j] = eliminate_jumps(collect(data[:, j]), threshold)
        end
    elseif dim == 2  # Eliminate jumps along columns
        for i in 1:n1
            corrected_data[i, :] = eliminate_jumps(collect(data[i, :]), threshold)
        end
    else
        error("Dimension must be 1 (rows) or 2 (columns)")
    end

    return corrected_data
end

function max_consecutive_difference(arr::AbstractVector)
    # Ensure the array has at least two elements
    if length(arr) < 2
        throw(ArgumentError("Array must have at least two elements"))
    end

    # Calculate the differences between consecutive elements
    differences = diff(arr)

    # Find and return the maximum difference
    return maximum(abs.(differences))
end

function extract_Δ_and_κ(path::String)
    # Read the CSV file into a DataFrame
    df = CSV.read(path, DataFrame)
    
    # Extract the two columns
    optimized_coupling_coefficient_vec = [[], []]
    optimized_detuning_vec = [[], []]
    optimized_coupling_coefficient_vec[1] = df.optimized_coupling_coefficient_x
    optimized_coupling_coefficient_vec[2] = df.optimized_coupling_coefficient_y
    optimized_detuning_vec[1] = df.optimized_detuning_x
    optimized_detuning_vec[2] = df.optimized_detuning_y
    
    return optimized_coupling_coefficient_vec, optimized_detuning_vec
end

function eval_reflection(u, p)
    δ₀ = p
    # npts = 192
    # Defining interpolation functions for κ and Λ
    κ = scale(interpolate(u[1:npts], BSpline(Linear())), range(0, L, length=npts))
    Δ = scale(interpolate(u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))
    
    z_intermediate = collect(LinRange(0, L, npts))
    κ_intermediate = κ(z_intermediate)
    Δ_intermediate = Δ(z_intermediate)
    # δ_intermediate = δ₀_intermediate .- Δ_intermediate
    
    # Create the ODE problem
    params = (κ, Δ, δ₀)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    r = sol_coupled_modes.u[end][:, 1] ./ sol_coupled_modes.u[end][:, 2]

    # return r, t, κ_intermediate, Δ_intermediate, δ_intermediate, δ₀_intermediate, z_intermediate
    return r, κ_intermediate, Δ_intermediate
end

function eval_transmission(u, p)
    δ₀ = p

    # Defining interpolation functions for κ and Λ
    κ = scale(interpolate(u[1:npts], BSpline(Linear())), range(0, L, length=npts))
    Δ = scale(interpolate(u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))
    
    z_intermediate = collect(LinRange(0, L, npts))
    κ_intermediate = κ(z_intermediate)
    Δ_intermediate = Δ(z_intermediate)
    
    # Create the ODE problem
    params = (κ, Δ, δ₀)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    t = sol_coupled_modes.u[1][:, 2] ./ sol_coupled_modes.u[end][:, 2] # In case of doubt test sol_coupled_modes.u[1][:, 1] ./ sol_coupled_modes.u[end][:, 2] but maybe already correct. Test it! 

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
    u = cat(u..., dims=3)
    A = u[:,1,:]./u[:,2,end]
    B = u[:,2,:]./u[:,2,end]

    return A, B
end

# Define the objective functions enforcing smoothness in the optimization problem  
function derivative_smoothness(x::Vector)
    dx = diff(x)  # Calculate the discrete derivative
    return mean(abs.(dx))  # Return the mean absolute derivative as a smoothness measure
end

# function curvature_smoothness(x::Vector)
#     first_derivative = diff(x)  # First discrete derivative
#     second_derivative = diff(first_derivative)  # Second discrete derivative by applying diff again
#     return mean((second_derivative).^2)  # Return the mean absolute second derivative
# end


function curvature_smoothness(x::Vector)
    first_derivative = diff(x, dims=1)  # First discrete derivative
    # extrapolate linearly to keep the same length - needed? Or can we just ignore the last value?
    # push!(first_derivative, (1*(first_derivative[end] - first_derivative[end-1]) + first_derivative[end]))
    second_derivative = diff(first_derivative, dims=1)  # Second discrete derivative by applying diff again
    return mean((second_derivative).^2)  # Return the mean absolute second derivative
end

function variation_coefficient(x::Vector)
    dx = diff(x)
    return std(dx) / mean(dx)
end

using FFTW  # Fast Fourier Transform library

function spectral_smoothness(x::Vector)
    X = fft(x)  # Compute the FFT
    spectrum = abs.(X)  # Get the magnitude spectrum
    return sum(spectrum) / length(spectrum)  # Return the average magnitude as a measure of smoothness
end

using Polynomials

function fitting_error_smoothness(x::Vector)
    p = fit(1:length(x), x, 3)  # Fit a 3rd degree polynomial
    x_fit = map(val -> polyval(p, val), 1:length(x))  # Evaluate the polynomial
    return mean(abs.(x - x_fit))  # Return the mean absolute error
end

# Function to approximate the second derivative
function approximate_second_derivative(spline, x::Vector, h=0.01)
    return [(spline(xi + h) - 2 * spline(xi) + spline(xi - h)) / h^2 for xi in x[2:end-1]]
end

# Cost function to penalize negative values and large changes in the slope
function combined_cost_function(spline, x::Vector, penalize_negative_values::Bool)
    # Calculate second derivatives
    second_derivatives = approximate_second_derivative(spline, x::Vector)

    # Smoothness cost (sum of squares of second derivatives)
    smoothness_cost = sum(second_derivatives .^ 2)
    negative_penalty = 0.0

    if penalize_negative_values
        # Penalty for negative values
        negative_penalty = sum([max(0, -spline(xi)) ^ 2 for xi in x])  # Squaring the negative part
    end

    # Combine costs with weighting factors as needed
    return smoothness_cost + negative_penalty
end

i = 0

# function objective_reflection(u, p)

#     """
#     Objective function for the optimization problem for the reflection
        
#         u: Array - Optimization variables
#         p: Array - Problem parameters
#         """
#     r, κ_intermediate, Δ_intermediate = eval_reflection(u, p)
#     global i += 1
    
#     #Define weights for the cost functions
#     w_kappa = 1
#     w_amp_diff = 1
#     w_phase_diff = 0.1
#     w_smooth = 10 #8 #10 #0.25

#     sampled_x = collect(-3:0.05:3)  #tilted_x[sample_indices]
#     sampled_y = unwrap(angle.(r)) #tilted_y[sample_indices]
   
#     # Initial parameter guesses
#     p0 = [3, 0.0, 0.0, 0.0]

#     lower_p_bounds = [3, 0, -Inf, -1]
#     upper_p_bounds = [3, 0, Inf, 1]

#     # Perform the fit
#     fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0, lower = lower_p_bounds, upper = upper_p_bounds)
#     fitted_params = coef(fit)

#     # Sample the fitted fitted parabola at the same x-values as the original unwrapped phase values
#     x = collect(-3:0.05:3)

#     # Define the fitted tilted parabola using the fitted parameters
#     fitted_phase_target = tilted_parabola_model(x, fitted_params)

#     # Objective function difference to target amplitude
#     objective_function_value_diff_to_amplitude_target = sum(abs2.(abs2.(r) .- amplitude_target))
    
#     # Calculate the difference between the current unwrapped phase without tilt (removed via fitting) and offset and the target phase
#     objective_function_value_diff_to_phase_target = sum(abs2.(unwrap(angle.(r)) .- fitted_phase_target))
    
#     # Objective function smoothness condition
#     # smoothness condition V1 w2 ~ 0.25
#     # objective_function_value_smoothness_condition = sum(abs2.(diff(κ_intermediate))) + sum(abs2.(diff(Δ_intermediate)))
#     # smoothness condition V2 w2 ~ 10
#     # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
#     # # smoothness condition V3 w2 ~ 8
#     objective_function_value_smoothness_condition = w_kappa * curvature_smoothness(κ_intermediate) + curvature_smoothness(Δ_intermediate)
#     # # smoothness condition V4 
#     # objective_function_value_smoothness_condition = variation_coefficient(κ_intermediate) + variation_coefficient(Δ_intermediate)
#     # # smoothness condition V5
#     # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
#     # # smoothness condition V6 
#     # κ_spline = scale(interpolate(κ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts)) 
#     # Δ_spline = scale(interpolate(Δ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts))
#     # objective_function_value_smoothness_condition = 1*combined_cost_function(κ_spline, collect(LinRange(0, L, npts)), true) + combined_cost_function(Δ_spline, collect(LinRange(0, L, npts)), false)
    
#     push!(objective_function_values_diff_to_amplitude_target, objective_function_value_diff_to_amplitude_target)
#     push!(objective_function_values_diff_to_phase_target, objective_function_value_diff_to_phase_target)
#     push!(objective_function_values_smoothness_condition, objective_function_value_smoothness_condition)
    
    
#     # Plot intermediate steps of the optimization
#     if i % 1000 == 0

#         # println("Maximum consecutive difference angle.(r): ", max_consecutive_difference(angle.(r)))  
#         # println("Maximum consecutive difference unwrap(angle.(r)): ", max_consecutive_difference(unwrap(angle.(r))))
#         # println("Maximum consecutive difference eliminate_jumps(angle.(r)): ", max_consecutive_difference(eliminate_jumps(angle.(r))))    

#         # Plot the original phase
#         # plt6 = plot(collect(-3:0.05:3), angle.(t), title="Original Phase", xlabel="Index", ylabel="Phase")
#         # # Plot the unwrapped phase
#         # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(t)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
#         # display(plt6)

#         # eliminated_jumps_phase_reflection = eliminate_jumps(angle.(r))
#         unwrapped_phase_reflection = unwrap(angle.(r))

#         # print individual plots
#         p1 = plot(collect(-3:0.05:3), abs2.(r) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i", xlabel="δ", ylabel="Amplitude")
#         plot!(collect(-3:0.05:3), abs2.(r), label="current reflection", marker=:diamond, linestyle=:dot)
#         plot!(collect(-3:0.05:3), amplitude_target, label="amp target reflection", marker=:circle, linestyle=:dash)
#         p2 = plot(collect(-3:0.05:3), unwrapped_phase_reflection .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="δ", ylabel="Phase")
#         plot!(collect(-3:0.05:3), unwrapped_phase_reflection, label="current reflection", marker=:diamond, linestyle=:dot)
#         plot!(collect(-3:0.05:3), fitted_phase_target, label="phase target reflection", marker=:circle, linestyle=:dash)
#         p3 = plot(LinRange(0,L,npts), κ_intermediate, xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized coupling coefficient κ(z)")
#         p4 = plot(LinRange(0,L,npts), Δ_intermediate, xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized Δ(z)")
#         p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
#         p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
#         p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
#         # p8 = plot(collect(-3:0.05:3), angle.(r), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
#         # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(r)), label="Eliminated Jumps")
#         # plot!(collect(-3:0.05:3), unwrapped_phase_reflection, label="Built in Julia Unwrap")

#         # print parabola fit params 
#         println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")

#         # save amplitude and phase values for reflection
#         reflection_amplitude_and_phase_array[1] = abs2.(r)
#         reflection_amplitude_and_phase_array[2] = unwrap(angle.(r))

#         # Combine the plots into one figure with a 3x1 layout
#         intermediate_plot_combined = plot(p1, p2, p3, p4, p5, p6, p7, layout=(4, 2),  size=(2000, 2000)) #2000
#         savefig(plots_folder_path * "optimization_intermediat_step_reflection_$i.png")
#         display(intermediate_plot_combined)

#         # Print current cost function values
#         println("objective_function_value_diff_to_amplitude_target: ", objective_function_value_diff_to_amplitude_target, "w_amp_diff: ", w_amp_diff)
#         println("objective_function_value_diff_to_phase_target: ", objective_function_value_diff_to_phase_target, "w_phase_diff: ", w_phase_diff)
#         println("objective_function_value_smoothness_condition: ", objective_function_value_smoothness_condition, "w_smooth: ", w_smooth)
#     end


#     # Cost function maybe pearson correlation instead of abs2 eucledian distance
#     return w_amp_diff*objective_function_value_diff_to_amplitude_target + w_smooth*objective_function_value_smoothness_condition + w_phase_diff*objective_function_value_diff_to_phase_target  
# end

function objective_reflection(u, p)

    """
    Objective function for the optimization problem for the reflection
        
        u: Array - Optimization variables
        p: Array - Problem parameters
        """
    t, κ_intermediate, Δ_intermediate = eval_reflection(u, p) # κ_intermediate, Δ_intermediate are vertically concatenated. containing first their x coordinates and then their y coordinates 
    global i += 1
    
    #Define weights for the cost functions
    w_kappa = 1
    w_amp_diff = 1
    w_phase_diff = 0.1
    w_smooth = 10 #8 #10 #0.25

    sampled_x = collect(-3:0.05:3)  #tilted_x[sample_indices]
    sampled_y = unwrap(angle.(t)) #tilted_y[sample_indices]
   
    # Initial parameter guesses
    p0 = [3, 0.0, 0.0, 0.0]

    lower_p_bounds = [3, 0, -Inf, -1]
    upper_p_bounds = [3, 0, Inf, 1]

    # Perform the fit
    fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0, lower = lower_p_bounds, upper = upper_p_bounds)
    fitted_params = coef(fit)

    # Sample the fitted fitted parabola at the same x-values as the original unwrapped phase values
    x = collect(-3:0.05:3)

    # Define the fitted tilted parabola using the fitted parameters
    fitted_phase_target = tilted_parabola_model(x, fitted_params)

    # Objective function difference to target amplitude
    objective_function_value_diff_to_amplitude_target = sum(abs2.(abs2.(t) .- amplitude_target))
    
    # Calculate the difference between the current unwrapped phase without tilt (removed via fitting) and offset and the target phase
    objective_function_value_diff_to_phase_target = sum(abs2.(unwrap(angle.(t)) .- fitted_phase_target))
    
    # Objective function smoothness condition
    # smoothness condition V1 w2 ~ 0.25
    # objective_function_value_smoothness_condition = sum(abs2.(diff(κ_intermediate))) + sum(abs2.(diff(Δ_intermediate)))
    # smoothness condition V2 w2 ~ 10
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V3 w2 ~ 8
    objective_function_value_smoothness_condition = w_kappa * curvature_smoothness(κ_intermediate) + curvature_smoothness(Δ_intermediate)
    # # smoothness condition V4 
    # objective_function_value_smoothness_condition = variation_coefficient(κ_intermediate) + variation_coefficient(Δ_intermediate)
    # # smoothness condition V5
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V6 
    # κ_spline = scale(interpolate(κ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts)) 
    # Δ_spline = scale(interpolate(Δ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts))
    # objective_function_value_smoothness_condition = 1*combined_cost_function(κ_spline, collect(LinRange(0, L, npts)), true) + combined_cost_function(Δ_spline, collect(LinRange(0, L, npts)), false)
    
    push!(objective_function_values_diff_to_amplitude_target, objective_function_value_diff_to_amplitude_target)
    push!(objective_function_values_diff_to_phase_target, objective_function_value_diff_to_phase_target)
    push!(objective_function_values_smoothness_condition, objective_function_value_smoothness_condition)
    
    
    # Plot intermediate steps of the optimization
    if i % 1000 == 0

        # println("Maximum consecutive difference angle.(t): ", max_consecutive_difference(angle.(t)))  
        # println("Maximum consecutive difference unwrap(angle.(t)): ", max_consecutive_difference(unwrap(angle.(t))))
        # println("Maximum consecutive difference eliminate_jumps(angle.(t)): ", max_consecutive_difference(eliminate_jumps(angle.(t))))    

        # Plot the original phase
        # plt6 = plot(collect(-3:0.05:3), angle.(t), title="Original Phase", xlabel="Index", ylabel="Phase")
        # # Plot the unwrapped phase
        # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(t)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
        # display(plt6)

        # eliminated_jumps_phase_reflection = eliminate_jumps(angle.(r))
        unwrapped_phase_reflection = unwrap(angle.(t))

        # print individual plots
        p1 = plot(collect(-3:0.05:3), abs2.(t) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.05:3), abs2.(t), label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), amplitude_target, label="amp target reflection", marker=:circle, linestyle=:dash)
        p2 = plot(collect(-3:0.05:3), unwrapped_phase_reflection .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="δ", ylabel="Phase")
        plot!(collect(-3:0.05:3), unwrapped_phase_reflection, label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), fitted_phase_target, label="phase target reflection", marker=:circle, linestyle=:dash)
        p3 = plot(κ_intermediate[1], κ_intermediate[2], xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized coupling coefficient κ(z)")
        p4 = plot(Δ_intermediate[1], Δ_intermediate[2], xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized Δ(z)")
        p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p8 = plot(collect(-3:0.05:3), angle.(t), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
        # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(t)), label="Eliminated Jumps")
        # plot!(collect(-3:0.05:3), unwrapped_phase_reflection, label="Built in Julia Unwrap")

        # print parabola fit params 
        # println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")

        # save amplitude and phase values for reflection
        reflection_amplitude_and_phase_array[1] = abs2.(t)
        reflection_amplitude_and_phase_array[2] = unwrap(angle.(t))
        optimized_parameters_array[1] = κ_intermediate
        optimized_parameters_array[2] = Δ_intermediate

        df1 = DataFrame(
            optimized_coupling_coefficient_x = optimized_parameters_array[1][1],
            optimized_coupling_coefficient_y = optimized_parameters_array[1][2],
            optimized_detuning_x = optimized_parameters_array[2][1],
            optimized_detuning_y = optimized_parameters_array[2][2]
        )

        file_path_optimized_parameters = joinpath(plots_folder_path, "results_optimized_parameters.csv")
        CSV.write(file_path_optimized_parameters, df1)

        # Combine the plots into one figure with a 3x1 layout
        intermediate_plot_combined = plot(p1, p2, p3, p4, p5, p6, p7, layout=(4, 2),  size=(2000, 2000)) #2000
        savefig(plots_folder_path * "optimization_intermediat_step_reflection_$i.png")
        display(intermediate_plot_combined)

        # Print current cost function values
        println("objective_function_value_diff_to_amplitude_target: ", objective_function_value_diff_to_amplitude_target, " w_amp_diff: ", w_amp_diff, " total: ", w_amp_diff*objective_function_value_diff_to_amplitude_target)
        println("objective_function_value_diff_to_phase_target: ", objective_function_value_diff_to_phase_target, " w_phase_diff: ", w_phase_diff, " total: ", w_phase_diff*objective_function_value_diff_to_phase_target)
        println("objective_function_value_smoothness_condition: ", objective_function_value_smoothness_condition, " w_smooth: ", w_smooth, " total: ", w_smooth*objective_function_value_smoothness_condition)
    end


    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return w_amp_diff*objective_function_value_diff_to_amplitude_target + w_smooth*objective_function_value_smoothness_condition + w_phase_diff*objective_function_value_diff_to_phase_target  
end

# Define a type for the tilted_parabola_model
# struct TiltedParabolaModel
# end


# function TiltedParabolaModel()
#     return TiltedParabolaModel()
# end

function tilted_parabola_model(x, p)
    a, b, c, theta = p
    offset = 3
    y = a * (x .- offset).^2 .+ b * x .+ c
    rotation_matrix = [cos(theta) -sin(theta); sin(theta) cos(theta)]
    coords = [x y]'
    tilted_coords = rotation_matrix * coords
    return tilted_coords[2, :]  # Return the y-coordinates after rotation
end

function objective_transmission(u, p)

    """
    Objective function for the optimization problem for the transmission
        
        u: Array - Optimization variables
        p: Array - Problem parameters
        """
    t, κ_intermediate, Δ_intermediate = eval_transmission(u, p) # κ_intermediate, Δ_intermediate are vertically concatenated. containing first their x coordinates and then their y coordinates 

    global i += 1
    
    #Define weights for the cost functions
    w_kappa = 1
    w_amp_diff = 1
    w_phase_diff = 0.1
    w_smooth = 10 #8 #10 #0.25

    sampled_x = collect(-3:0.05:3)  #tilted_x[sample_indices]
    sampled_y = unwrap(angle.(t)) #tilted_y[sample_indices]
   
    # Initial parameter guesses
    p0 = [3, 0.0, 0.0, 0.0]

    lower_p_bounds = [3, 0, -Inf, -1]
    upper_p_bounds = [3, 0, Inf, 1]

    # Perform the fit
    fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0, lower = lower_p_bounds, upper = upper_p_bounds)
    fitted_params = coef(fit)

    # Sample the fitted fitted parabola at the same x-values as the original unwrapped phase values
    x = collect(-3:0.05:3)

    # Define the fitted tilted parabola using the fitted parameters
    fitted_phase_target = tilted_parabola_model(x, fitted_params)

    # Objective function difference to target amplitude
    objective_function_value_diff_to_amplitude_target = sum(abs2.(abs2.(t) .- amplitude_target))
    
    # Calculate the difference between the current unwrapped phase without tilt (removed via fitting) and offset and the target phase
    objective_function_value_diff_to_phase_target = sum(abs2.(unwrap(angle.(t)) .- fitted_phase_target))
    
    # Objective function smoothness condition
    # smoothness condition V1 w2 ~ 0.25
    # objective_function_value_smoothness_condition = sum(abs2.(diff(κ_intermediate))) + sum(abs2.(diff(Δ_intermediate)))
    # smoothness condition V2 w2 ~ 10
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V3 w2 ~ 8
    objective_function_value_smoothness_condition = w_kappa * curvature_smoothness(κ_intermediate) + curvature_smoothness(Δ_intermediate)
    # # smoothness condition V4 
    # objective_function_value_smoothness_condition = variation_coefficient(κ_intermediate) + variation_coefficient(Δ_intermediate)
    # # smoothness condition V5
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V6 
    # κ_spline = scale(interpolate(κ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts)) 
    # Δ_spline = scale(interpolate(Δ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts))
    # objective_function_value_smoothness_condition = 1*combined_cost_function(κ_spline, collect(LinRange(0, L, npts)), true) + combined_cost_function(Δ_spline, collect(LinRange(0, L, npts)), false)
    
    push!(objective_function_values_diff_to_amplitude_target, objective_function_value_diff_to_amplitude_target)
    push!(objective_function_values_diff_to_phase_target, objective_function_value_diff_to_phase_target)
    push!(objective_function_values_smoothness_condition, objective_function_value_smoothness_condition)
    
    
    # Plot intermediate steps of the optimization
    if i % 1000 == 0

        # println("Maximum consecutive difference angle.(t): ", max_consecutive_difference(angle.(t)))  
        # println("Maximum consecutive difference unwrap(angle.(t)): ", max_consecutive_difference(unwrap(angle.(t))))
        # println("Maximum consecutive difference eliminate_jumps(angle.(t)): ", max_consecutive_difference(eliminate_jumps(angle.(t))))    

        # Plot the original phase
        # plt6 = plot(collect(-3:0.05:3), angle.(t), title="Original Phase", xlabel="Index", ylabel="Phase")
        # # Plot the unwrapped phase
        # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(t)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
        # display(plt6)

        # eliminated_jumps_phase_reflection = eliminate_jumps(angle.(r))
        unwrapped_phase_transmission = unwrap(angle.(t))

        # print individual plots
        p1 = plot(collect(-3:0.05:3), abs2.(t) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.05:3), abs2.(t), label="current transmission", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), amplitude_target, label="amp target transmission", marker=:circle, linestyle=:dash)
        p2 = plot(collect(-3:0.05:3), unwrapped_phase_transmission .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="δ", ylabel="Phase")
        plot!(collect(-3:0.05:3), unwrapped_phase_transmission, label="current transmission", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), fitted_phase_target, label="phase target transmission", marker=:circle, linestyle=:dash)
        p3 = plot(κ_intermediate[1], κ_intermediate[2], xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized coupling coefficient κ(z)")
        p4 = plot(Δ_intermediate[1], Δ_intermediate[2], xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized Δ(z)")
        p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p8 = plot(collect(-3:0.05:3), angle.(t), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
        # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(t)), label="Eliminated Jumps")
        # plot!(collect(-3:0.05:3), unwrapped_phase_transmission, label="Built in Julia Unwrap")

        # print parabola fit params 
        # println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")

        # save amplitude and phase values for transmission
        transmission_amplitude_and_phase_array[1] = abs2.(t)
        transmission_amplitude_and_phase_array[2] = unwrap(angle.(t))
        optimized_parameters_array[1] = κ_intermediate
        optimized_parameters_array[2] = Δ_intermediate

        df1 = DataFrame(
            optimized_coupling_coefficient = optimized_parameters_array[1],
            optimized_detuning = optimized_parameters_array[2]
        )

        file_path_optimized_parameters = joinpath(plots_folder_path, "results_optimized_parameters.csv")
        CSV.write(file_path_optimized_parameters, df1)

        # Combine the plots into one figure with a 3x1 layout
        intermediate_plot_combined = plot(p1, p2, p3, p4, p5, p6, p7, layout=(4, 2),  size=(2000, 2000)) #2000
        savefig(plots_folder_path * "optimization_intermediat_step_reflection_$i.png")
        display(intermediate_plot_combined)

        # Print current cost function values
        println("objective_function_value_diff_to_amplitude_target: ", objective_function_value_diff_to_amplitude_target, " w_amp_diff: ", w_amp_diff, " total: ", w_amp_diff*objective_function_value_diff_to_amplitude_target)
        println("objective_function_value_diff_to_phase_target: ", objective_function_value_diff_to_phase_target, " w_phase_diff: ", w_phase_diff, " total: ", w_phase_diff*objective_function_value_diff_to_phase_target)
        println("objective_function_value_smoothness_condition: ", objective_function_value_smoothness_condition, " w_smooth: ", w_smooth, " total: ", w_smooth*objective_function_value_smoothness_condition)
    end


    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return w_amp_diff*objective_function_value_diff_to_amplitude_target + w_smooth*objective_function_value_smoothness_condition + w_phase_diff*objective_function_value_diff_to_phase_target  
end


function plot_heatmap_over_z_and_δ_for_transmission_and_reflection(p) # B is the transmitted mode A the reflected mode
    A, B = get_A_and_B(p)

    number_of_gridpoints_in_z_for_heatmap = 1000
    z_values = collect(LinRange(0, L, number_of_gridpoints_in_z_for_heatmap))
    
    # Unpack parameters
    κ, Δ, δ₀ = p
    κ = κ(z_values)        # Evaluate the coupling coefficient for the current position
    Δ = Δ(z_values)        # Compute detuning

    δ = δ₀ .- Δ   # Compute detuning

    #Amplitude
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), abs2.(A), ylabel="δ", xlabel="z", title="Reflection |A|^2")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), log.(abs2.(A)), ylabel="δ", xlabel="z", title="Reflection Log(|A|^2)")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_log_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), abs2.(B), ylabel="δ", xlabel="z", title="Transmission |B|^2")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), log.(abs2.(B)), ylabel="δ", xlabel="z", title="Transmission Log(|B|^2)")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_log_amplitude_$timestamp.png")
    display(plt)

    #Phase
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), angle.(A), ylabel="δ", xlabel="z", title="Reflection Φ_A")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), angle.(B), ylabel="δ", xlabel="z", title="Transmission Φ_B")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), unwrap(angle.(A), dims=2), ylabel="δ", xlabel="z", title="Unwrapped Reflection Φ_A")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), unwrap(angle.(B), dims=2), ylabel="δ", xlabel="z", title="Unwrapped Transmission Φ_B")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)
end

# Initial guess for corrugation profile for κ and Δ 
if load_optimization_parameters
    # Call the function to get the data
    vec_κ, vec_Δ = extract_Δ_and_κ(csv_file_path_optimized_corrugation_parameters)
    println("Loaded optimized coupling coefficient and detuning from path:")
    println(csv_file_path_optimized_corrugation_parameters)
    plt = plot(vec_κ[1], vec_κ[2], label="optimized_coupling_coefficient", xlabel="z", ylabel="Values", title="Plot preloaded seed of κ and Δ", seriestype=:scatter, linestyle=:dot, marker=:circle)
    plot!(vec_Δ[1], vec_Δ[2], label="optimized_detuning", seriestype=:scatter, linestyle=:dot, marker=:circle)
    display(plt)
    vec_0 = vcat(vec_κ, vec_Δ)

    optimized_coupling_coefficient = vec_κ
    optimized_detuning = vec_Δ
    
else
    # The optimization variable(s)
    # Initial guess for corrugation profile
    # xκ = 0.5 * ones(npts)
    vec_κ = vcat(LinRange(0,L,npts), 0.5 * ones(npts))
    # xκ = zeros(npts)
    vec_Δ = vcat(LinRange(0,L,npts), zeros(npts))
    # npts_half = Int(npts * 0.5)
    # xΔ[1:npts_half-5] .= 1.0
    # xΔ[npts_half-5+1:npts_half+1+5-1] .= 1.0
    # xΔ[npts_half+1+5:end] .= -1.0
    # xΔ[1:npts_half] .= 1.0
    # xΔ[npts_half+1:end] .= -1.0
    vec_0 = vcat(vec_κ, vec_Δ)
    
    optimized_coupling_coefficient = vec_κ
    optimized_detuning = vec_Δ
end



# Problem parameters (i.e. constant, the algo does not touch these values)
p = δ₀

# Coupling definition: look it up. between 0 and inf
# Define bounds
lb = Array{Float64}(undef, 1, length(xκ) + length(xΔ))
ub = Array{Float64}(undef, 1, length(xκ) + length(xΔ))
# Bounds for xκ
lb[1:length(xκ)] .= 0.0
ub[1:length(xκ)] .= 2.0
# Bounds for xΔ
lb[length(xκ)+1:end] .= -3
ub[length(xκ)+1:end] .= 3

# Sovle optimization problem
# println("Solving optimization problem on REFLECTION")
# prob_optim = OptimizationProblem(objective_reflection, x0, p, lb=lb, ub=ub)
println("Solving optimization problem on TRANSMISSION")
prob_optim = OptimizationProblem(objective_transmission, x0, p, lb=lb, ub=ub)
sol_optim = solve(prob_optim, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxtime=max_time_optim)


# Extracting the optimized κ and Λ
κ = scale(interpolate(sol_optim.u[1:npts], BSpline(Linear())), range(0, L, length=npts))
Δ = scale(interpolate(sol_optim.u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))

# End evaluation plots for the optimized solution in amplitude and phase
# Reflection spectrum - amplitude
h = plot(collect(-3:0.05:3), amplitude_target, label="Amp target", xlabel="δ", ylabel="Amplitude", marker=:circle, title="Optimized amplitude reflection spectrum", linestyle=:dash)
plot!(collect(-3:0.05:3), abs2.(eval_reflection(x0, p)[1]), label="Initial guess")
plot!(collect(-3:0.05:3), abs2.(eval_reflection(sol_optim.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_amplitude_target_reflection_$timestamp.png")
display(h)

# Reflection spectrum - phase
h = plot(collect(-3:0.05:3), phase_target, label="Phase target", xlabel="δ", ylabel="Phase", marker=:circle, title="Optimized phase reflection spectrum", linestyle=:dash)
plot!(collect(-3:0.05:3), unwrap(angle.(eval_reflection(x0, p)[1])), label="Initial guess")
plot!(collect(-3:0.05:3), unwrap(angle.(eval_reflection(sol_optim.u, p)[1])), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_phase_target_reflection_$timestamp.png")
display(h)

# Transmission spectrum - amplitude
h = plot(collect(-3:0.05:3), amplitude_target, label="Amp target", xlabel="δ", ylabel="Amplitude", marker=:circle, title="Optimized amplitude transmission spectrum",  linestyle=:dash)
plot!(collect(-3:0.05:3), abs2.(eval_transmission(x0, p)[1]), label="Initial guess")
plot!(collect(-3:0.05:3), abs2.(eval_transmission(sol_optim.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_amplitude_target_transmission_$timestamp.png")
display(h)


# Transmission spectrum - phase
h = plot(collect(-3:0.05:3), phase_target, label="Phase target", xlabel="δ", ylabel="Phase", marker=:circle, title="Optimized phase transmission spectrum",  linestyle=:dash)
plot!(collect(-3:0.05:3), unwrap(angle.(eval_transmission(x0, p)[1])), label="Initial guess")
plot!(collect(-3:0.05:3), unwrap(angle.(eval_transmission(sol_optim.u, p)[1])), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_phase_target_transmission_$timestamp.png")
display(h)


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
const δ₀_heatmap = collect(LinRange(-3,3,1000))
params = (κ, Δ, δ₀_heatmap)
plot_heatmap_over_z_and_δ_for_transmission_and_reflection(params)

# Save and extract amplitude and phase arrays
# Final save of amplitude and phase values for reflection and transmission
transmission_amplitude_and_phase_array[1] = abs2.(eval_transmission(sol_optim.u, p)[1])
transmission_amplitude_and_phase_array[2] = unwrap(angle.(eval_transmission(sol_optim.u, p)[1]))
reflection_amplitude_and_phase_array[1] = abs2.(eval_reflection(sol_optim.u, p)[1])
reflection_amplitude_and_phase_array[2] = unwrap(angle.(eval_reflection(sol_optim.u, p)[1]))
optimized_parameters_array[1] = sol_optim.u[1:npts]
optimized_parameters_array[2] = sol_optim.u[npts+1:end]

# Create a DataFrames from the arrays
df1 = DataFrame(
    amplitude_reflection = reflection_amplitude_and_phase_array[1],
    phase_reflection = reflection_amplitude_and_phase_array[2],
    amplitude_transmission = transmission_amplitude_and_phase_array[1],
    phase_transmission = transmission_amplitude_and_phase_array[2]
)
df2 = DataFrame(
    objective_function_values_diff_to_amplitude_target = objective_function_values_diff_to_amplitude_target,
    objective_function_values_diff_to_phase_target = objective_function_values_diff_to_phase_target,
    objective_function_values_smoothness_condition = objective_function_values_smoothness_condition,
)
df3 = DataFrame(
    optimized_coupling_coefficient = optimized_parameters_array[1],
    optimized_detuning = optimized_parameters_array[2]
)

# Define the file path
file_path_amp_and_phase_results = joinpath(plots_folder_path, "results_reflection_and_transmission_amplitude_and_phase.csv")
file_path_objective_function_values = joinpath(plots_folder_path, "results_objective_function_values.csv")
file_path_optimized_parameters = joinpath(plots_folder_path, "results_optimized_parameters.csv")
CSV.write(file_path_amp_and_phase_results, df1)
CSV.write(file_path_objective_function_values, df2)
CSV.write(file_path_optimized_parameters, df3)

# Save the script and the last values of the arrays to a .txt file
# Step 1: Read the entire script file
script_filename = "Kappa_and_Lambda_transmission_optimization_single_core_BBO_adaptive_de_rand_1_bin_radiuslimited.jl"
script_content = read(script_filename, String)

# Step 2: Access the last elements of the arrays
last_value_diff_to_amplitude_target = objective_function_values_diff_to_amplitude_target[end]
last_value_diff_to_phase_target = objective_function_values_diff_to_phase_target[end]
last_value_smoothness_condition = objective_function_values_smoothness_condition[end]
println()
println("Last value of objective_function_values_diff_to_amplitude_target: $last_value_diff_to_amplitude_target\n")
println("Last value of objective_function_values_diff_to_phase_target: $last_value_diff_to_phase_target\n")
println("Last value of objective_function_values_smoothness_condition: $last_value_smoothness_condition\n")

# Step 3: Write to a .txt file
output_filename = joinpath(plots_folder_path, "script_and_last_values.txt")

open(output_filename, "w") do file
    # Write the script content
    write(file, script_content)
    
    # Append the last values of the arrays
    write(file, "\n\n# Last values of the arrays\n")
    write(file, "Last value of objective_function_values_diff_to_amplitude_target: $last_value_diff_to_amplitude_target\n")
    write(file, "Last value of objective_function_values_smoothness_condition: $last_value_smoothness_condition\n")
end

println("Script and last values saved to $output_filename")










## Test stuff: ------------------------------------------------------------------------------------------------------------------
# a = [0 0; 0.25 0.0625; 0.5 0.25; 1.0 1.0; 2.0 4.0; 3.0 9.0; 4.0 16.0; 5.0 25.0]
# a = [0 0; 1.0 1.0; 2.0 4.0; 3.0 9.0; 4.0 16.0; 5.0 25.0]
# a = [0 0; 1.0 1.0; 2.0 2.0; 3.0 3.0; 4.0 4.0; 5.0 5.0]
# a = [(0.0, 0.5), (1.0, 0.5), (2.0, 0.5), (3.0, 0.5), (4.0, 0.5)]

function trapezoidal_rule(x::Vector{Float64}, y::Vector{Float64})
    n = length(x)
    area = 0.0
    for i in 1:(n-1)
        area += 0.5 * (x[i+1] - x[i]) * (y[i+1] + y[i])
    end
    return area
end

# function simpsons_rule(x::Vector{Float64}, y::Vector{Float64})
#     n = length(x)
#     if n % 2 == 0
#         error("Simpson's rule requires an odd number of points")
#     end
#     h = (x[end] - x[1]) / (n - 1)
#     area = y[1] + y[end]
#     for i in 2:2:(n-1)
#         area += 4 * y[i]
#     end
#     for i in 3:2:(n-2)
#         area += 2 * y[i]
#     end
#     return (h / 3) * area
# end


x = [0.0, 1.0, 2.0, 4.0, 7.0]
y = [0.0, 1.0, 4.0, 16.0, 49.0]

@time area_trapezoidal = trapezoidal_rule(x, y)
println("Area using trapezoidal rule: ", area_trapezoidal)

# @time area_simpsons = simpsons_rule(x, y)
# println("Area using Simpson's rule: ", area_simpsons)


npts = 20 
a = zeros(2*npts)
a[1:npts] = vec_κ[1:npts]
a[npts+1:end] = [0.0011865529392002753, 0.12827853321088487, 0.6371800684267647, 1.0420727877409188, 0.9624448856850145, 0.9598093777939408, 1.1844092002497038, 1.139555759114193, 1.0858990123748946, 1.1122695369508553, 1.5283484199381128, 1.7676576346439918, 1.720457941054694, 1.3414057573278735, 0.8858130889613549, 0.5843926382743072, 0.2928991265975356, 0.10101453141777615, 0.3227546541257597, 1.0014889689843527]
println("a: ", a)



plt = plot(a[1:npts],a[npts+1:end])

println("a: ", a)
first_derivative = diff(a, dims=1)
# extrapolate linearly to keep the same length
push!(first_derivative, (1*(first_derivative[end] - first_derivative[end-1]) + first_derivative[end]))
println("first_derivative: ", first_derivative)

# plot!(first_derivative[1:npts],first_derivative[npts+1:end])
plot!(a[1:npts],first_derivative[npts+1:end])

println("area und second derivative: ", trapezoidal_rule(a[1:npts], first_derivative[npts+1:end]))
# display(plt)

## -------------------------------------------------------------------------------------------------------------------------------- 

function curvature_smoothness(x::Vector{Tuple{Float64, Float64}})
    n = length(x)
    if n < 3
        return 0.0  # Not enough points to calculate curvature
    end
    plt = plot(x)
    # Calculate first derivatives
    # first_derivative = [(x[i+1][2] - x[i][2]) / (x[i+1][1] - x[i][1]) for i in 1:n-1]
    first_derivative = diff(x; dims=2)

    plot!(first_derivative)
    # Calculate second derivatives
    # second_derivative = [(first_derivative[i+1] - first_derivative[i]) / (x[i+2][1] - x[i][1]) for i in 1:n-2]
    second_derivative = diff(first_derivative; dims=2)

    plot!(second_derivative)
    display(plt)
    # Return the mean of the squared second derivatives
    return mean(second_derivative.^2)
end

# Example usage
# points = [(0.0, 0.5), (1.0, 0.5), (2.0, 0.5), (3.0, 0.5), (4.0, 0.5)]
points = [(0.0, 0.0), (0.25, 0.0625), (0.5, 0.25), (1.0, 1.0), (2.0, 4.0), (3.0, 9.0), (4.0, 16.0), (5.0, 25.0)]
plot(points)
smoothness_cost = curvature_smoothness(points)
println("Smoothness cost: ", smoothness_cost)


## -------------------------------------------------------------------------------------------------------------------------------- 
# Define the range and number of sample points
# equidistant_range = range(1, 20, length=20)

# Apply a non-linear transformation to make it non-equidistant
# x_range = exp.(equidistant_range)
x_range = [1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0, 64.0, 81.0, 100.0, 121.0, 144.0, 169.0, 196.0, 225.0, 256.0, 289.0, 324.0, 361.0, 400.0]
# x_range = range(1, 20, length=20)
# Calculate the corresponding y values for the function x^2
# y_values = x_range .^ 4 .* 70000.5 .* randn(length(x_range)) .+ 10000 .* randn(length(x_range))
# y_values = x_range .^ 9
y_values = x_range .^ 7
println(361^7)

# Combine x and y values into a single vector
points = vcat(x_range, y_values)

# Print the points
println(points)
println()
# Plot the points
plt = plot(points[1:npts], points[npts+1:end], label="points[1:npts], points[npts+1:end]", marker=:circle)
plot!(LinRange(1,L,npts), points[npts+1:end], label="LinRange(1,L,npts), points[npts+1:end]", marker=:circle)
display(plt)

println("Smoothness cost mean((second_derivative[npts+1:end]).^2): ", curvature_smoothness(points[npts+1:end]))

println("approx area under second derivative by trapezoidal_rule: ", trapezoidal_rule(points[1:npts], points[npts+1:end]))



# npts = 20 
# a = zeros(2*npts)
# a[1:npts] = vec_κ[1:npts]
# a[npts+1:end] = [0.0011865529392002753, 0.12827853321088487, 0.6371800684267647, 1.0420727877409188, 0.9624448856850145, 0.9598093777939408, 1.1844092002497038, 1.139555759114193, 1.0858990123748946, 1.1122695369508553, 1.5283484199381128, 1.7676576346439918, 1.720457941054694, 1.3414057573278735, 0.8858130889613549, 0.5843926382743072, 0.2928991265975356, 0.10101453141777615, 0.3227546541257597, 1.0014889689843527]
# a = ones(2*npts)
# println("a: ", a)

function curvature_smoothness(x::Vector)
    first_derivative = diff(x, dims=1)  # First discrete derivative
    # extrapolate linearly to keep the same length - needed? Or can we just ignore the last value?
    # push!(first_derivative, (1*(first_derivative[end] - first_derivative[end-1]) + first_derivative[end]))
    second_derivative = diff(first_derivative, dims=1)  # Second discrete derivative by applying diff again
    return mean((second_derivative).^2)  # Return the mean elementwise squared second derivative over the y coordinates of the second_derivative
end

function trapezoidal_rule(x::Base.Float64, y::Base.Float64)
    n = length(x)
    area = 0.0
    for i in 1:(n-1)
        area += 0.5 * (x[i+1] - x[i]) * (y[i+1] + y[i])
    end
    return area
end

# smoothness_cost = curvature_smoothness(a)
# println("Smoothness cost: ", smoothness_cost)