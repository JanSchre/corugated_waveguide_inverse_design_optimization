using Dates, DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW, Interpolations,CSV ,DataFrames
using Optimization, OptimizationBBO, LsqFit
using SpecialFunctions
using Statistics: mean
using ImageFiltering
# using PhysicalConstants.CODATA2018

# Define the path to the folder where all plots will be saved

# Define sweep parameters
filename = "V64_01K_L3500um_+-Delta0.2"
const yκ_upperbound = 0.1 # Limit on the yκ of the coupling coefficient
const yΔ_tolerance_to_linear = 0.2 # Tolerance for the yΔ to be linear  
const L = 3500 # [um] # Length of the waveguide
const max_time_optim = 18000 # seconds

# local path
plots_folder_path = "D:/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/161024_optim_flat_input_to_filter_caracteristics_sweep_kappas_and_cavity_length" #Vtest_validate_influence of_loaded_knots_now_optimize_on_kappa_and_delta_with_symmetric_Delta_around_0_and_correct_amp_target_longer
plots_folder_path = joinpath(plots_folder_path, filename)
# Define the folder path
# remote path
# plots_folder_path = "/home/schreibj/Documents/maxwell_output/optimization intermediat steps/171024_maxwell_optim_flat_input_to_filter_caracteristics_sweep_kappas_and_cavity_length"
# plots_folder_path = joinpath(plots_folder_path, filename)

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
const timestamp = Dates.format(now, "yyyy-mm-dd_HH-MM-SS")

# Define optimization parameters
const yκ_upperbound = 0.1 # Limit on the yκ of the coupling coefficient
const yΔ_tolerance_to_linear = 0.025 # Tolerance for the yΔ to be linear  
const L = 750.0 # [um] # Length of the waveguide
const max_time_optim = 3000 # seconds

# Define the number of points in the optimization grid
const npts = 10

# Load the optimization parameters
load_optimization_parameters = false
csv_file_path_optimized_corrugation_parameters = raw"\\?\D:\Documents\CFEL\Masterthesis\Local Code\Plots\optimization intermediat steps\141024_2000s_optim_flat_input_to_filter_caracteristics_with_clamped_kappa_start_and_end_value\V6_with_symmetric_Delta_around_0_and_correct_amp_target_longer\results_optimized_parameters.csv"

# Conversion to SI units
c_m_s = 2.99792458e8 # Speed of light in vacuum [m/s]
c_microns_s = c_m_s * 1e6 # Speed of light in vacuum [microns/s]
println("The speed of light is approximately $c_microns_s microns/s")
n_g = 2.0 # approx Group index
v_group = c_microns_s / n_g # Group velocity [microns/s]
conversion_factor_ω_to_β = 2 * pi * (1 / v_group) # Conversion factor from optical frequency ω/2π to wavenumber β
println("The group velocity is approximately $v_group microns/s -> the conversion factor from optical freq. ω/2π to wavenumber β is 2π * 1/v_group = $(2*pi*(1/v_group)) if we assume the group_index n_g as $n_g")

input_soliton_center_freq = 1.90419764e+14 # ω/2π (optical freq.) [Hz]
input_soliton_fwhm = 4.30812004e+12 # ω/2π (optical freq.) [Hz]
input_soliton_amp = 2.27482868e-02 # Power [dBm]

# # Range of experimental freqs to covers - Wie bei Basti
# const ω_start = input_soliton_center_freq - 0.2e+14 # ω/2π (optical freq.) [Hz]
# const ω_end = input_soliton_center_freq + 0.3e+14 # ω/2π (optical freq.) [Hz]
# const ω_in = collect(range(ω_start, stop=ω_end, length=121)) # Frequency range for the input pulse

# Range of experimental freqs to covers
const ω_start = input_soliton_center_freq - 0.15e+14 # ω/2π (optical freq.) [Hz]
const ω_end = input_soliton_center_freq + 0.15e+14 # ω/2π (optical freq.) [Hz]
const ω_in = collect(range(ω_start, stop=ω_end, length=121)) # Frequency range for the input pulse

# Range of detunings to covers in arbitrary units
const δ₀ = collect(-3:0.05:3) # Detuningparameter [rad/um] (wave number units) 

# Range of detunings to covers in wave number units
const δ_rad_over_um = (ω_in .- input_soliton_center_freq) .* conversion_factor_ω_to_β

# Define a global arrays for the objective function values 
global objective_function_values_diff_to_amplitude_target = []
global objective_function_values_diff_to_phase_target = []
global objective_function_values_smoothness_condition = []
global fitted_phase_target_transmission = []
# Define global arrays for amplitude and phase values for reflection and transmission for extraction
global reflection_amplitude_and_phase_array = [[], []]
global transmission_amplitude_and_phase_array = [[], []]
global reflection_amplitude_and_phase_array = [[], []]
global optimized_parameters_array = [[], [], [], []]


################################################################################################################

function sech2(x, x0, fwhm, amplitude)
    return amplitude ./ cosh.(1.76 .* (x .- x0) ./ fwhm).^2
end

function sech2_dB(x, x0, fwhm, amplitude)
    return 10 .* log10.(sech2(x, x0, fwhm, amplitude))
end

# Calculate the soliton pulse for these x values
y_sech2 = sech2(ω_in, 1.90419764e14, 4.30812004e12, 2.27482868e-02) #.+ abs(minimum(sech2_dB(ω_in, 1.90419764e14, 4.30812004e12, 2.27482868e-02)))
y_sech2_dB = sech2_dB(ω_in, 1.90419764e14, 4.30812004e12, 2.27482868e-02)
y_cropped_manually_dB = copy(y_sech2_dB)

# Define the threshold
max_dB_reduction = 10
threshold = maximum(y_sech2_dB) - max_dB_reduction

# Use boolean indexing to set all values above the threshold
y_cropped_manually_dB[y_cropped_manually_dB .> threshold] .= threshold

# Apply Gaussian filtering
sigma = 3.0
# sigma = 0

window = Kernel.gaussian((sigma,))
y_cropped_manually_dB = imfilter(y_cropped_manually_dB, window)

# Restore the outermost 10% of the values
outermost_part_index = Int(round(length(y_cropped_manually_dB) * 0.1))
y_cropped_manually_dB[1:outermost_part_index] = y_sech2_dB[1:outermost_part_index]
y_cropped_manually_dB[end-outermost_part_index-1:end] = y_sech2_dB[end-outermost_part_index-1:end]

# This is the filter that we will use to attenuate the soliton pulse - linear scale - checked with Thibault
filter_lin_scale = 10.0.^(-(y_sech2_dB .- y_cropped_manually_dB)/10)
plt6 = plot(δ_rad_over_um,  y_sech2, label="Input Soliton", legend_background_color=:transparent, xlabel="detuning param. δ [rad/μm]", ylabel="Power", legend=:topright)
plot!(δ_rad_over_um, filter_lin_scale, label="Filter")
plot!(δ_rad_over_um, y_sech2 .* filter_lin_scale, label="Target output Soliton") 
display(plt6)

# This is the filter that we will use to attenuate the soliton pulse - log10 scale - checked with Thibault
filter_log_scale = 10 .* log.(filter_lin_scale)
plt7 = plot(δ_rad_over_um, y_sech2_dB, label="Input Soliton", legend_background_color=:transparent, xlabel="detuning param. δ [rad/μm]", ylabel="Power [dBm]", legend=:topright)
plot!(δ_rad_over_um, filter_log_scale, label="Filter log10 scale")
plot!(δ_rad_over_um, 10 .* log.(y_sech2 .* filter_lin_scale), label="Target output Soliton") 
display(plt7)
################################################################################################################


# Inintial conditions
u0 = Array{ComplexF64,2}(undef, (size(collect(-3:0.05:3), 1), 2))
# For benchmarking:
# u0 = Array{ComplexF64,2}(undef, (size(collect(LinRange(-3,3,2000)), 1), 2))
# u0[:, 1] .= round.(y_sech2_dB, digits=6)
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0
# u0[:, 2] = round.(y_sech2_dB, digits=6)
# avoit edges to be 0 since this causes somehow NaNs in t... -> problem for fit...
# u0[1, 2] = 0.0001
# u0[end, 2] = 0.0001

## Amplitude_target
## Flat band
# amplitude_target = abs.(collect(-3:0.05:3)) .< 3.1
## One bandgap
# amplitude_target = abs.(collect(range(ω_start, stop=ω_end, length=121))) .< 1.0
## Two bandgaps
# amplitude_target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) # two bandgaps # try to make a own guess. # make connection to Haus 2 kappa guess for inf grating
## Three bandgaps
# amplitude_target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) .| (abs.(δ₀ .+ 2.5) .< 0.5) .| (abs.(δ₀ .- 2.5) .< 0.5) # four bandgaps
# amplitude_target = abs.(δ).^2 # Aplitude cant be > 1 as it is normalized...
## Flattened Soliton
amplitude_target = filter_lin_scale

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

# function extract_Δ_and_κ(path::String)
#     # Read the CSV file into a DataFrame
#     df = CSV.read(path, DataFrame)
    
#     # Extract the two columns
#     optimized_coupling_coefficient_vec = [[], []]
#     optimized_detuning_vec = [[], []]
#     optimized_coupling_coefficient_vec[1] = df.optimized_coupling_coefficient_x
#     optimized_coupling_coefficient_vec[2] = df.optimized_coupling_coefficient_y
#     optimized_detuning_vec[1] = df.optimized_detuning_x
#     optimized_detuning_vec[2] = df.optimized_detuning_y
    
#     return optimized_coupling_coefficient_vec, optimized_detuning_vec
# end

function extract_Δ_and_κ(path::String)
    # Read the CSV file into a DataFrame
    df = CSV.read(path, DataFrame)

    optimized_vec_κ = vcat(df.optimized_coupling_coefficient_x, df.optimized_coupling_coefficient_y)
    optimized_vec_Δ = vcat(df.optimized_detuning_x, df.optimized_detuning_y)

    return optimized_vec_κ, optimized_vec_Δ
end

function eval_reflection(u, p) # u = x0 = vec_0 

    δ₀ = p
    
    # Define the x and y values for the knots
    x_knots_κ = sort(u[1:npts])
    y_knots_κ = u[npts+1:2*npts]
    x_knots_Δ = sort(u[2*npts+1:3*npts])
    y_knots_Δ = u[3*npts+1:end]

    # Create the interpolation objects using Gridded interpolation
    # κ_interp = interpolate((x_knots_κ,), y_knots_κ, Gridded(Linear()))
    κ_interp = scale(interpolate(y_knots_κ, BSpline(Quadratic())), range(0, L, length=size(y_knots_κ, 1)))
    # Δ_interp = interpolate((x_knots_Δ,), y_knots_Δ, Gridded(Linear()))
    Δ_interp = scale(interpolate(y_knots_Δ, BSpline(Quadratic())), range(0, L, length=size(y_knots_Δ, 1)))

    # Define the range for interpolation (100 evenly spaced points within the range of x_knots)
    sample_range = range(0, stop=L, length=100)

    # Sample the interpolation at the defined points
    y_interp_κ = [κ_interp(x) for x in sample_range]
    y_interp_Δ = [Δ_interp(x) for x in sample_range]

    # Define the range for interpolation
    x_range = range(1, stop=L, length=npts)
    # Ensure the range is compatible with the axis of the interpolation object
    if length(x_range) != length(x_knots_κ) || length(x_range) != length(x_knots_Δ)
        error("The range is not compatible with the axis of the interpolation object")
    end

    # Create the ODE problem
    params = (κ_interp, Δ_interp, δ₀)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    # t = sol_coupled_modes.u[1][:, 2] ./ sol_coupled_modes.u[end][:, 2]  
    r = sol_coupled_modes.u[2][:, 1] ./ sol_coupled_modes.u[end][:, 2] # size of r: (121,)
    return r, x_knots_κ, y_knots_κ, x_knots_Δ, y_knots_Δ, y_interp_κ, y_interp_Δ
end

function eval_transmission(u, p) # u = vec_0 # buggs only when running whole script becaus u has a problem and does not look like vec_0 yet....
    δ₀ = p

    # Define the x and y values for the knots
    x_knots_κ = sort(u[1:npts])
    y_knots_κ = u[npts+1:2*npts]
    x_knots_Δ = sort(u[2*npts+1:3*npts])
    y_knots_Δ = u[3*npts+1:end]

    # Create the interpolation objects using Gridded interpolation
    # κ_interp = interpolate((x_knots_κ,), y_knots_κ, Gridded(Linear()))
    κ_interp = scale(interpolate(y_knots_κ, BSpline(Quadratic())), range(0, L, length=size(y_knots_κ, 1)))
    # Δ_interp = interpolate((x_knots_Δ,), y_knots_Δ, Gridded(Linear()))
    Δ_interp = scale(interpolate(y_knots_Δ, BSpline(Quadratic())), range(0, L, length=size(y_knots_Δ, 1)))

    # Define the range for interpolation (100 evenly spaced points within the range of x_knots)
    sample_range = range(0, stop=L, length=100)

    # Sample the interpolation at the defined points
    y_interp_κ = [κ_interp(x) for x in sample_range]
    y_interp_Δ = [Δ_interp(x) for x in sample_range]

    # Create the ODE problem
    params = (κ_interp, Δ_interp, δ₀)
    # plt = plot(δ₀, abs.(u0[:, 2]), label="Initial Amplitude", xlabel="detuning param. δ [rad/μm]", ylabel="Amplitude", title="Initial Amplitude")
    # display(plt)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    t = sol_coupled_modes.u[1][:, 2] ./ sol_coupled_modes.u[end][:, 2] 
    return t, x_knots_κ, y_knots_κ, x_knots_Δ, y_knots_Δ, y_interp_κ, y_interp_Δ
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

function objective_reflection(u, p)
    
    """
    Objective function for the optimization problem for the reflection
        
        u: Array - Optimization variables
        p: Array - Problem parameters
        """
    r, xκ_intermediate, yκ_intermediate, xΔ_intermediate, yΔ_intermediate = eval_reflection(u, p) # κ_intermediate, Δ_intermediate are vertically concatenated. containing first their x coordinates and then their y coordinates 
    
    global i += 1
    
    #Define weights for the cost functions
    w_kappa = 1
    w_amp_diff = 1
    w_phase_diff = 0.1
    w_smooth = 10 #8 #10 #0.25

    sampled_x = collect(-3:0.05:3)  #tilted_x[sample_indices]
    sampled_y = unwrap(angle.(r)) #tilted_y[sample_indices]
   
    # Initial parameter guesses
    # p0 = [3, 0.0, 0.0, 0.0]
    p0 = [3, 0.0, 0.0]

    # lower_p_bounds = [-Inf, 0, -Inf, -1]
    # upper_p_bounds = [Inf, 0, Inf, 1]
    # lower_p_bounds = [-Inf, -Inf, -Inf] # no constrain. parabola can be downward facing
    # upper_p_bounds = [Inf, Inf, Inf]
    lower_p_bounds = [0.5, -Inf, -Inf] # constrain parabola to be upward facing
    upper_p_bounds = [Inf, Inf, Inf]

    # Perform the fit
    fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0, lower = lower_p_bounds, upper = upper_p_bounds)
    fitted_params = coef(fit)

    # Sample the fitted fitted parabola at the same x-values as the original unwrapped phase values
    x = collect(-3:0.05:3)

    # Define the fitted tilted parabola using the fitted parameters
    fitted_phase_target = tilted_parabola_model(x, fitted_params)

    # Objective function difference to target amplitude
    objective_function_value_diff_to_amplitude_target = sum(abs2.(abs2.(r) .- amplitude_target))
    
    # Calculate the difference between the current unwrapped phase without tilt (removed via fitting) and offset and the target phase
    # objective_function_value_diff_to_phase_target = sum(abs2.(unwrap(angle.(r)) .- fitted_phase_target))
    objective_function_value_diff_to_phase_target = 0.0
    
    # Objective function smoothness condition
    # smoothness condition V1 w2 ~ 0.25
    # objective_function_value_smoothness_condition = sum(abs2.(diff(κ_intermediate))) + sum(abs2.(diff(Δ_intermediate)))
    # smoothness condition V2 w2 ~ 10
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V3 w2 ~ 8
    # --> objective_function_value_smoothness_condition = w_kappa * curvature_smoothness(κ_intermediate) + curvature_smoothness(Δ_intermediate)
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
    # push!(objective_function_values_smoothness_condition, objective_function_value_smoothness_condition)
    
    
    # Plot intermediate steps of the optimization
    if i % 1000 == 0

        # println("Maximum consecutive difference angle.(r): ", max_consecutive_difference(angle.(r)))  
        # println("Maximum consecutive difference unwrap(angle.(r)): ", max_consecutive_difference(unwrap(angle.(r))))
        # println("Maximum consecutive difference eliminate_jumps(angle.(r)): ", max_consecutive_difference(eliminate_jumps(angle.(r))))    

        # Plot the original phase
        # plt6 = plot(collect(range(ω_start, stop=ω_end, length=121)), angle.(r), title="Original Phase", xlabel="Index", ylabel="Phase")
        # # Plot the unwrapped phase
        # plot!(collect(range(ω_start, stop=ω_end, length=121)), eliminate_jumps(angle.(r)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
        # display(plt6)

        # eliminated_jumps_phase_reflection = eliminate_jumps(angle.(r))
        unwrapped_phase_reflection = unwrap(angle.(r))

        # # print individual plots
        # p1 = plot(δ_rad_over_um, abs2.(r) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i - Optim on reflection", xlabel="detuning param. δ [rad/μm]", ylabel="Amplitude")
        # plot!(δ_rad_over_um, abs2.(r), label="current reflection", marker=:diamond, linestyle=:dot)
        # plot!(δ_rad_over_um, amplitude_target, label="amp target reflection", marker=:circle, linestyle=:dash)
        # p2 = plot(δ_rad_over_um, unwrapped_phase_reflection .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="detuning param. δ [rad/μm]", ylabel="Phase")
        # plot!(δ_rad_over_um, unwrapped_phase_reflection, label="current reflection", marker=:diamond, linestyle=:dot)
        # plot!(δ_rad_over_um, fitted_phase_target, label="phase target reflection", marker=:circle, linestyle=:dash)
        # p3 = plot(xκ_intermediate, yκ_intermediate, xlabel="z [μm]", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized coupling coefficient κ(z)")
        # p4 = plot(xΔ_intermediate, yΔ_intermediate, xlabel="z [μm]", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized Δ(z)")
        # p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # # p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="NOT INCLUDED ATM!!!! : Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # # p8 = plot(δ_rad_over_um, angle.(r), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
        # # plot!(δ_rad_over_um, eliminate_jumps(angle.(r)), label="Eliminated Jumps")
        # # plot!(δ_rad_over_um, unwrapped_phase_reflection, label="Built in Julia Unwrap")

        # print individual plots
        p1 = plot(δ_rad_over_um, abs2.(t) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i - Optim on reflection", xlabel="detuning param. δ [rad/μm]", ylabel="Amplitude")
        plot!(δ_rad_over_um, abs2.(t), label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(δ_rad_over_um, amplitude_target, label="amp target reflection", marker=:circle, linestyle=:dash)
        plot!(δ_rad_over_um, abs2.(eval_reflection(vec_0, p)[1]), label="Initial reflection", color=:lightblue, alpha=0.5, linewidth=2)
        p2 = plot(δ_rad_over_um, unwrapped_phase_reflection .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="detuning param. δ [rad/μm]", ylabel="Phase")
        plot!(δ_rad_over_um, unwrapped_phase_reflection, label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(δ_rad_over_um, fitted_phase_target, label="phase target reflection", marker=:circle, linestyle=:dash)
        p3 = plot(xκ_intermediate, yκ_intermediate, xlabel="z [μm]", ylabel="κ(z)", seriestype=:scatter, linestyle=:dot, marker=:circle, legend=:outertop, color=:lightblue, label="Optimized coupling coefficient κ(z)")
        plot!(LinRange(0, L, 100), y_interp_κ, label="Interpolated κ(z)", seriestype=:line, linestyle=:solid, color=:lightblue)
        p4 = plot(xΔ_intermediate, yΔ_intermediate, xlabel="z [μm]", ylabel="Δ(z)", seriestype=:scatter, linestyle=:dot, marker=:circle, legend=:outertop, color=:orange, label="Optimized Δ(z)")
        plot!(LinRange(0, L, 100), y_interp_Δ, label="Interpolated Δ(z)", seriestype=:line, linestyle=:solid, color=:orange)
        p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="NOT INCLUDED ATM!!!! : Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p8 = plot(δ_rad_over_um, angle.(t), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
        # plot!(δ_rad_over_um, eliminate_jumps(angle.(t)), label="Eliminated Jumps")
        # plot!(δ_rad_over_um, unwrapped_phase_reflection, label="Built in Julia Unwrap")

        # print parabola fit params 
        # println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")

        # save amplitude and phase values for reflection
        reflection_amplitude_and_phase_array[1] = abs2.(r)
        reflection_amplitude_and_phase_array[2] = unwrap(angle.(r))
        optimized_parameters_array[1] = xκ_intermediate
        optimized_parameters_array[2] = yκ_intermediate
        optimized_parameters_array[3] = xκ_intermediate
        optimized_parameters_array[4] = xΔ_intermediate
        # Extract fitted_phase_target for final plots 
        fitted_phase_target_reflection = fitted_phase_target

        df1 = DataFrame(
            optimized_coupling_coefficient_x = optimized_parameters_array[1],
            optimized_coupling_coefficient_y = optimized_parameters_array[2],
            optimized_detuning_x = optimized_parameters_array[3],
            optimized_detuning_y = optimized_parameters_array[4]
        )

        file_path_optimized_parameters = joinpath(plots_folder_path, "results_optimized_parameters.csv")
        CSV.write(file_path_optimized_parameters, df1)

        # Combine the plots into one figure with a 3x1 layout
        intermediate_plot_combined = plot(p1, p2, p3, p4, p5, p6, layout=(3, 2),  size=(1500, 1500)) #2000
        savefig(joinpath(plots_folder_path, "optimization_intermediat_step_reflection_$i.png"))
        display(intermediate_plot_combined)

        # Print current cost function values
        println("objective_function_value_diff_to_amplitude_target: ", objective_function_value_diff_to_amplitude_target, " w_amp_diff: ", w_amp_diff, " total: ", w_amp_diff*objective_function_value_diff_to_amplitude_target)
        println("NOT INCLUDED ATM!!!! : objective_function_value_diff_to_phase_target: ", objective_function_value_diff_to_phase_target, " w_phase_diff: ", w_phase_diff, " total: ", w_phase_diff*objective_function_value_diff_to_phase_target)
        # println("NOT INCLUDED ATM!!!! : objective_function_value_smoothness_condition: ", objective_function_value_smoothness_condition, " w_smooth: ", w_smooth, " total: ", w_smooth*objective_function_value_smoothness_condition)
    end


    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return w_amp_diff*objective_function_value_diff_to_amplitude_target # + w_phase_diff*objective_function_value_diff_to_phase_target  # + w_smooth*objective_function_value_smoothness_condition 
end



function tilted_parabola_model(x, p)
    # a, b, c, theta = p
    a, b, c = p
    # offset = 3
    # y = a * (x .- offset).^2 .+ b * x .+ c
    y = a * (x).^2 .+ b * x .+ c

    # rotation_matrix = [cos(theta) -sin(theta); sin(theta) cos(theta)]
    coords = [x y]'
    # tilted_coords = rotation_matrix * coords
    tilted_coords = coords

    return tilted_coords[2, :]  # Return the y-coordinates after (rotation)
end

function objective_transmission(u, p) # u = vec_0 befor x0
    
    """
    Objective function for the optimization problem for the transmission
        
        u: Array - Optimization variables
        p: Array - Problem parameters
        """
    t, xκ_intermediate, yκ_intermediate, xΔ_intermediate, yΔ_intermediate, y_interp_κ, y_interp_Δ   = eval_transmission(u, p) # κ_intermediate, Δ_intermediate are vertically concatenated. containing first their x coordinates and then their y coordinates 
    
    global i += 1
    
    #Define weights for the cost functions
    w_kappa = 1
    w_amp_diff = 1
    w_phase_diff = 0.1
    w_smooth = 10 #8 #10 #0.25

    sampled_x = collect(-3:0.05:3)  #tilted_x[sample_indices]
    sampled_y = unwrap(angle.(t)) #tilted_y[sample_indices]
   
    # Initial parameter guesses
    # p0 = [3, 0.0, 0.0, 0.0]
    p0 = [3, 0.0, 0.0]

    # lower_p_bounds = [-Inf, 0, -Inf, -1]
    # upper_p_bounds = [Inf, 0, Inf, 1]
    lower_p_bounds = [1, -Inf, -Inf]
    upper_p_bounds = [Inf, Inf, Inf]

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
    # objective_function_value_diff_to_phase_target = sum(abs2.(unwrap(angle.(t)) .- fitted_phase_target))
    # For Soliton flattening we do not care about the phase for now!
    objective_function_value_diff_to_phase_target = 0.0 # For Soliton flattening we do not care about the phase for now!
    
    # Objective function smoothness condition
    # smoothness condition V1 w2 ~ 0.25
    # objective_function_value_smoothness_condition = sum(abs2.(diff(κ_intermediate))) + sum(abs2.(diff(Δ_intermediate)))
    # smoothness condition V2 w2 ~ 10
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V3 w2 ~ 8

    # objective_function_value_smoothness_condition = w_kappa * curvature_smoothness(κ_intermediate) + curvature_smoothness(Δ_intermediate)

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
    # push!(objective_function_values_smoothness_condition, objective_function_value_smoothness_condition)
    
    
    # Plot intermediate steps of the optimization
    # if i % 1000 == 0
    if i % 1000 == 0 || (1 <= i <= 10)

        # println("Maximum consecutive difference angle.(t): ", max_consecutive_difference(angle.(t)))  
        # println("Maximum consecutive difference unwrap(angle.(t)): ", max_consecutive_difference(unwrap(angle.(t))))
        # println("Maximum consecutive difference eliminate_jumps(angle.(t)): ", max_consecutive_difference(eliminate_jumps(angle.(t))))    

        # Plot the original phase
        # plt6 = plot(δ_rad_over_um, angle.(t), title="Original Phase", xlabel="Index", ylabel="Phase")
        # # Plot the unwrapped phase
        # plot!(δ_rad_over_um, eliminate_jumps(angle.(t)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
        # display(plt6)

        # eliminated_jumps_phase_reflection = eliminate_jumps(angle.(r))
        unwrapped_phase_transmission = unwrap(angle.(t))

        # print individual plots
        p1 = plot(δ_rad_over_um, abs2.(t) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i - Optim on transmission", xlabel="detuning param. δ [rad/μm]", ylabel="Amplitude")
        plot!(δ_rad_over_um, abs2.(t), label="current transmission", marker=:diamond, linestyle=:dot)
        plot!(δ_rad_over_um, amplitude_target, label="amp target transmission", marker=:circle, linestyle=:dash)
        plot!(δ_rad_over_um, abs2.(eval_transmission(vec_0, p)[1]), label="Initial transmission", color=:lightblue, alpha=0.5, linewidth=2)
        p2 = plot(δ_rad_over_um, unwrapped_phase_transmission .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="detuning param. δ [rad/μm]", ylabel="Phase")
        plot!(δ_rad_over_um, unwrapped_phase_transmission, label="current transmission", marker=:diamond, linestyle=:dot)
        plot!(δ_rad_over_um, fitted_phase_target, label="phase target transmission", marker=:circle, linestyle=:dash)
        p3 = plot(xκ_intermediate, yκ_intermediate, xlabel="z [μm]", ylabel="κ(z)", seriestype=:scatter, linestyle=:dot, marker=:circle, legend=:outertop, color=:lightblue, label="Optimized coupling coefficient κ(z)")
        plot!(LinRange(0, L, 100), y_interp_κ, label="Interpolated κ(z)", seriestype=:line, linestyle=:solid, color=:lightblue)
        p4 = plot(xΔ_intermediate, yΔ_intermediate, xlabel="z [μm]", ylabel="Δ(z)", seriestype=:scatter, linestyle=:dot, marker=:circle, legend=:outertop, color=:orange, label="Optimized Δ(z)")
        plot!(LinRange(0, L, 100), y_interp_Δ, label="Interpolated Δ(z)", seriestype=:line, linestyle=:solid, color=:orange)
        p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="NOT INCLUDED ATM!!!! : Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p8 = plot(δ_rad_over_um, angle.(t), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
        # plot!(δ_rad_over_um, eliminate_jumps(angle.(t)), label="Eliminated Jumps")
        # plot!(δ_rad_over_um, unwrapped_phase_transmission, label="Built in Julia Unwrap")

        # print parabola fit params 
        # println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")

        # save amplitude and phase values for transmission
        transmission_amplitude_and_phase_array[1] = abs2.(t)
        transmission_amplitude_and_phase_array[2] = unwrap(angle.(t))
        optimized_parameters_array[1] = xκ_intermediate
        optimized_parameters_array[2] = yκ_intermediate
        optimized_parameters_array[3] = xκ_intermediate
        optimized_parameters_array[4] = xΔ_intermediate
        # Extract fitted_phase_target for final plots 
        # fitted_phase_target_transmission = fitted_phase_target

        df1 = DataFrame(
            optimized_coupling_coefficient_x = optimized_parameters_array[1],
            optimized_coupling_coefficient_y = optimized_parameters_array[2],
            optimized_detuning_x = optimized_parameters_array[3],
            optimized_detuning_y = optimized_parameters_array[4]
        )

        file_path_optimized_parameters = joinpath(plots_folder_path, "results_optimized_parameters.csv")
        CSV.write(file_path_optimized_parameters, df1)

        # Combine the plots into one figure with a 3x1 layout
        intermediate_plot_combined = plot(p1, p2, p3, p4, p5, p6, layout=(3, 2),  size=(1500, 1500)) #2000
        savefig(joinpath(plots_folder_path, "optimization_intermediat_step_transmission_$i.png"))
        display(intermediate_plot_combined)

        # Print current cost function values
        println("objective_function_value_diff_to_amplitude_target: ", objective_function_value_diff_to_amplitude_target, " w_amp_diff: ", w_amp_diff, " total: ", w_amp_diff*objective_function_value_diff_to_amplitude_target)
        println("NOT INCLUDED ATM!!!! : objective_function_value_diff_to_phase_target: ", objective_function_value_diff_to_phase_target, " w_phase_diff: ", w_phase_diff, " total: ", w_phase_diff*objective_function_value_diff_to_phase_target)
        # println("NOT INCLUDED ATM!!!! : objective_function_value_smoothness_condition: ", objective_function_value_smoothness_condition, " w_smooth: ", w_smooth, " total: ", w_smooth*objective_function_value_smoothness_condition)
    end


    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return w_amp_diff*objective_function_value_diff_to_amplitude_target #+ w_phase_diff*objective_function_value_diff_to_phase_target  # + w_smooth*objective_function_value_smoothness_condition 
end


function plot_heatmap_over_z_and_δ_for_transmission_and_reflection(p) # B is the transmitted mode A the reflected mode B[:, end]) -> before transmission B[:, 1] -> after transmission
    A, B = get_A_and_B(p)

    number_of_gridpoints_in_z_for_heatmap = 1000
    z_values = collect(LinRange(0, L, number_of_gridpoints_in_z_for_heatmap))
    ω_in = collect(range(ω_start, stop=ω_end, length=1000))
    δ_rad_over_um = (ω_in .- input_soliton_center_freq) .* conversion_factor_ω_to_β

    # Unpack parameters
    κ, Δ, δ₀ = p
    κ = κ(z_values)        # Evaluate the coupling coefficient for the current position
    Δ = Δ(z_values)        # Compute detuning

    δ = δ₀ .- Δ   # Compute detuning

    println("size of A: ", size(A))
    plt1 = plot(sort!(z_values), round.(abs2.(B[:, end]),digits = 5), label = "pulse before transmission", xlabel="z [μm]", ylabel="Amplitude", title="Amplitude of pulse before and after transmission") 
    plot!(sort!(z_values), round.(abs2.(B[:, 1]),digits = 5), label = "pulse after transmission")
    display(plt1)
    # plt = plot(abs2.(B[:, 1]), label = "debugging_towards_real_freq_units") 
    # display(plt)

    # #Amplitude
    # plt = heatmap(sort!(z_values), δ_rad_over_um, abs2.(A), ylabel="detuning param. δ [rad/μm]", xlabel="z [μm]", title="Reflection |A|^2")
    # savefig(joinpath(plots_folder_path, "optimization_heatmap_over_z_and_δ_for_reflection_amplitude_$timestamp.png"))
    
    # display(plt)

    # plt = heatmap(sort!(z_values), δ_rad_over_um, log.(abs2.(A)), ylabel="detuning param. δ [rad/μm]", xlabel="z [μm]", title="Reflection Log(|A|^2)")
    # savefig(joinpath(plots_folder_path, "optimization_heatmap_over_z_and_δ_for_reflection_log_amplitude_$timestamp.png"))
    # display(plt)

    # plt = heatmap(sort!(z_values), δ_rad_over_um, abs2.(B), ylabel="detuning param. δ [rad/μm]", xlabel="z [μm]", title="Transmission |B|^2")
    # savefig(joinpath(plots_folder_path, "optimization_heatmap_over_z_and_δ_for_transmisson_amplitude_$timestamp.png"))
    # display(plt)

    plt = heatmap(sort!(z_values), δ_rad_over_um, log.(abs2.(B)), ylabel="detuning param. δ [rad/μm]", xlabel="z [μm]", title="Transmission Log(|B|^2)")
    savefig(joinpath(plots_folder_path, "optimization_heatmap_over_z_and_δ_for_transmisson_log_amplitude_$timestamp.png"))
    display(plt)

    # #Phase
    # plt = heatmap(sort!(z_values), δ_rad_over_um, angle.(A), ylabel="detuning param. δ [rad/μm]", xlabel="z [μm]", title="Reflection Φ_A")
    # savefig(joinpath(plots_folder_path, "optimization_heatmap_over_z_and_δ_for_reflection_log_amplitude_$timestamp.png"))
    # display(plt)

    # plt = heatmap(sort!(z_values), δ_rad_over_um, angle.(B), ylabel="detuning param. δ [rad/μm]", xlabel="z [μm]", title="Transmission Φ_B")
    # savefig(joinpath(plots_folder_path, "optimization_heatmap_over_z_and_δ_for_reflection_log_amplitude_$timestamp.png"))
    # display(plt)

    # plt = heatmap(sort!(z_values), δ_rad_over_um, unwrap(angle.(A), dims=2), ylabel="detuning param. δ [rad/μm]", xlabel="z [μm]", title="Unwrapped Reflection Φ_A")
    # savefig(joinpath(plots_folder_path, "optimization_heatmap_over_z_and_δ_for_reflection_log_amplitude_$timestamp.png"))
    # display(plt)

    plt = heatmap(sort!(z_values), δ_rad_over_um, unwrap(angle.(B), dims=2), ylabel="detuning param. δ [rad/μm]", xlabel="z [μm]", title="Unwrapped Transmission Φ_B")
    savefig(joinpath(plots_folder_path, "optimization_heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png"))
    display(plt)
end

# Initial guess for corrugation profile for κ and Δ 
if load_optimization_parameters
     # Call the function to get the data
     vec_κ, vec_Δ = extract_Δ_and_κ(csv_file_path_optimized_corrugation_parameters)
     println("Loaded optimized coupling coefficient and detuning from path:")
     println(csv_file_path_optimized_corrugation_parameters)
     
     # Define the color for the plots
     color_κ = :lightblue
     color_Δ = :orange
     
     # Plot the optimized coupling coefficient
     plt = plot(vec_κ[1:npts], vec_κ[npts+1:2*npts], label="optimized_coupling_coefficient", xlabel="z [μm]", ylabel="Values", title="Plot preloaded seed of κ and Δ", seriestype=:scatter, linestyle=:dot, marker=:circle, color=color_κ)
     plot!(vec_κ[1:npts], vec_κ[npts+1:2*npts], label="", seriestype=:line, linestyle=:solid, color=color_κ)
     
     # Plot the optimized detuning with scatter and line
     plot!(vec_Δ[1:npts], vec_Δ[npts+1:2*npts], label="optimized_detuning", seriestype=:scatter, linestyle=:dot, marker=:circle, color=color_Δ)
     plot!(vec_Δ[1:npts], vec_Δ[npts+1:2*npts], label="", seriestype=:line, linestyle=:solid, color=color_Δ)
     
     display(plt)
     vec_0 = vcat(vec_κ, vec_Δ)
 
     optimized_coupling_coefficient = vec_κ
     optimized_detuning = vec_Δ 
else
    # The optimization variable(s) - Initial values for κ and Δ if not loaded from file
    # xκ = 0.5 * ones(npts)
    # vec_κ = vcat(LinRange(0,L,npts), 0.5 * ones(npts)) # linear initial xκ, and flat yκ
    # xκ = zeros(npts)
    # vec_Δ = vcat(LinRange(0,L,npts), zeros(npts)) # linear initial xΔ, and 0 y

    # Seed for perfect amplitude and quadratic phase upon transmission
    # κ = linear_interpolation([0.0, 0.5, 1.0, 3.5, 4.5, 7.0, 10], [0.0, 0.5, 1.0, 3.5, 4.5, 7.0, 10]) 
    # Λ_initial_interp = linear_interpolation([0.0, 6.0, 10.0, 20.0], 0.40.*[0.0, 6.0, 10.0, 20.0])
    # linear chrip for Λ and flat for κ with fading
    # κ_initial_interp = linear_interpolation([0.0, 0.2, 0.4, 0.6, 1.0, 2.0, 7.0, 9.0, 14.0, 18.0, 19.0, 19.6, 20.0], 4.2.*[0.01, 0.1, 0.2, 0.3, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.3, 0.1, 0.01]) 
    # vec_κ = vcat(LinRange(0,L,npts), [κ_initial_interp(x) for x in LinRange(0,L,npts)]) # linear initial xκ, linear initial yκ
    # vec_Δ = vcat(collect(LinRange(0, L, npts)), collect(LinRange(0, L, npts))) # linear initial xκ, linear initial yκ
    # xκ = zeros(npts)
    # vec_Δ = vcat(LinRange(0,L,npts), [Λ_initial_interp(x) for x in LinRange(0,L,npts)]) # linear initial xκ, and lower slope linear yΔ - corrsponds to linear chirp in the corrugation
    # vec_κ = vcat(collect(LinRange(0, L, npts)), 4.2.*[0.1, 0.2, 0.3, 0.5, 0.5, 0.5, 0.5, 0.3, 0.2, 0.1]) # linear initial xκ, and lower slope linear yΔ - corrsponds to linear chirp in the corrugation
    # Approx no corrugation as initial guess -> observe input pulse
    # vec_Δ = vcat(collect(LinRange(0, L, npts)), collect(LinRange(25, 25, npts))) # approx no corrugation for intial guess
    # vec_κ = vcat(collect(LinRange(0, L, npts)), collect(LinRange(0, 0, npts))) # approx no Kappa for intial guess
    # Fix Δs to a linear function - corresponding to a linear chirp in the corrugation. 
    vec_Δ = vcat(collect(LinRange(0, L, npts)), collect(LinRange(-0.5, 0.5, npts))) # linear chirp in the corrugation
    vec_κ = vcat(collect(LinRange(0, L, npts)), collect(LinRange(0.5 * yκ_upperbound , 0.5 * yκ_upperbound, npts))) # const Kappa = 1 for intial guess
    # Clamping initial first and last values for yκ to 0
    vec_κ[npts+1] = 0.0
    vec_κ[end] = 0.0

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

# Coupling definition: between 0 and inf
# Define bounds
lb = Array{Float64}(undef, 1, length(vec_κ) + length(vec_Δ))
ub = Array{Float64}(undef, 1, length(vec_κ) + length(vec_Δ))
# Bounds for xκ
# lb[1:npts] .= 0.0
# ub[1:npts] .= L
# Bounds for xκ - fixed on equidistant grid
lb[1:npts] .= collect(LinRange(0, L, npts))
ub[1:npts] .= collect(LinRange(0, L, npts))
# Bounds for xκ - leave xκ as initial values
# lb[1:npts] .= vec_κ[1:npts]
# ub[1:npts] .= vec_κ[1:npts]
# Bounds for yκ
lb[npts+1:2*npts] .= 0.0
ub[npts+1:2*npts] .= yκ_upperbound
# Bounds for yκ - leave yκ as initial values
# lb[npts+1:2*npts] .= vec_κ[npts+1:2*npts]
# ub[npts+1:2*npts] .= vec_κ[npts+1:2*npts]
# Bounds for xΔ
# lb[2*npts+1:3*npts] .= 0.0
# ub[2*npts+1:3*npts] .= L
# Fixing bounds for xΔ to be equidistantly spaced in the range of 0 to L
lb[2*npts+1:3*npts] = collect(LinRange(0, L, npts))
ub[2*npts+1:3*npts] = collect(LinRange(0, L, npts))
# Nearly fixing bounds for xΔ to be equidistantly spaced in the range of 0 to L
# lb[2*npts+1:3*npts] = collect(LinRange(0, L, npts)) .- 0.1
# ub[2*npts+1:3*npts] = collect(LinRange(0, L, npts)) .+ 0.1
# Bounds for yΔ
# lb[3*npts+1:end] .= -5.0
# ub[3*npts+1:end] .= 5.0
# Fixing bounds for yΔ follow a linear function - corresponding to a linear chirp in the corrugation - needs to be symmetric around 0 
# lb[3*npts+1:end] = collect(LinRange(-0.5, 0.5, npts))
# ub[3*npts+1:end] = collect(LinRange(-0.5, 0.5, npts))
# Nearly fixing bounds for yΔ follow a linear function - corresponding to a linear chirp in the corrugation - needs to be symmetric around 0 
lb[3*npts+1:end] = collect(LinRange(-0.5, 0.5, npts)) .- yΔ_tolerance_to_linear #.- 0.025
ub[3*npts+1:end] = collect(LinRange(-0.5, 0.5, npts)) .+ yΔ_tolerance_to_linear #.+ 0.025 0.1 0.2
# Clamping the x values for the first and last value in xΔ and xκ to 0 and L 
lb[1] = 0.0
ub[1] = 0.0
lb[npts] = L
ub[npts] = L
lb[2*npts+1] = 0
ub[2*npts+1] = 0
lb[3*npts] = L
ub[3*npts] = L
# Clamping κ to 0 for the first and last value as we are comming from a straight waveguide with no corrugation
lb[npts+1] = 0.0
ub[npts+1] = 0.0
lb[2*npts] = 0.0
ub[2*npts] = 0.0

# Sovle optimization problem
# println("Solving optimization problem on REFLECTION")
# prob_optim = OptimizationProblem(objective_reflection, vec_0, p, lb=lb, ub=ub)
println("Solving optimization problem on TRANSMISSION")
println("Initial guess for transmission: ", vec_0)
prob_optim =OptimizationProblem(objective_transmission, vec_0, p, lb=lb, ub=ub)
sol_optim = solve(prob_optim, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxtime=max_time_optim)


# Extracting the optimized κ and Λ
# κ = scale(interpolate(sol_optim.u[1:npts], BSpline(Linear())), range(0, L, length=npts))
# Δ = scale(interpolate(sol_optim.u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))
κ_interp = interpolate((sort(sol_optim.u[1:npts]),), sol_optim.u[npts+1:2*npts], Gridded(Linear()))
Δ_interp = interpolate((sort(sol_optim.u[2*npts+1:3*npts]),), sol_optim.u[3*npts+1:end], Gridded(Linear()))

# Fitting the unwrapped phase to the target phase to remove offset
sampled_x = collect(-3:0.05:3)  #tilted_x[sample_indices]
sampled_y_transmission = unwrap(angle.(eval_transmission(sol_optim.u, p)[1])) #tilted_y[sample_indices]
sampled_y_reflection = unwrap(angle.(eval_reflection(sol_optim.u, p)[1])) #tilted_y[sample_indices]
# Initial parameter guesses
p0 = [3, 0.0, 0.0, 0.0]
lower_p_bounds = [-Inf, 0, -Inf, -1]
upper_p_bounds = [Inf, 0, Inf, 1]
fit_reflection = curve_fit(tilted_parabola_model, sampled_x, sampled_y_reflection, p0, lower = lower_p_bounds, upper = upper_p_bounds)
fit_transmission = curve_fit(tilted_parabola_model, sampled_x, sampled_y_transmission, p0, lower = lower_p_bounds, upper = upper_p_bounds)
fitted_params_reflection = coef(fit_reflection)
fitted_params_transmission = coef(fit_transmission)
# Sample the fitted fitted parabola at the same x-values as the original unwrapped phase values
x = collect(-3:0.05:3)
# Define the fitted tilted parabola using the fitted parameters
fitted_phase_target_reflection = tilted_parabola_model(x, fitted_params_reflection)
fitted_phase_target_transmission = tilted_parabola_model(x, fitted_params_transmission)
# println("final fitted_phase_target: ", fitted_phase_target)
# println("final size fitted_phase_target: ", size(fitted_phase_target))

# End evaluation plots for the optimized solution in amplitude and phase
# Reflection spectrum - amplitude
h = plot(δ_rad_over_um, amplitude_target, label="Amp target", xlabel="δ", ylabel="Amplitude", marker=:circle, title="Optimized amplitude reflection spectrum", linestyle=:dash)
plot!(δ_rad_over_um, abs2.(eval_reflection(vec_0, p)[1]), label="Initial guess")
plot!(δ_rad_over_um, abs2.(eval_reflection(sol_optim.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(joinpath(plots_folder_path, "optimization_amplitude_target_reflection_$timestamp.png"))
display(h)

# Reflection spectrum - phase
h = plot(δ_rad_over_um, fitted_phase_target_reflection, label="Phase target", xlabel="δ", ylabel="Phase", marker=:circle, title="Optimized phase reflection spectrum", linestyle=:dash)
plot!(δ_rad_over_um, unwrap(angle.(eval_reflection(vec_0, p)[1])), label="Initial guess")
plot!(δ_rad_over_um, unwrap(angle.(eval_reflection(sol_optim.u, p)[1])), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(joinpath(plots_folder_path, "optimization_phase_target_reflection_$timestamp.png"))
display(h)

# Transmission spectrum - amplitude
h = plot(δ_rad_over_um, amplitude_target, label="Amp target", xlabel="δ", ylabel="Amplitude", marker=:circle, title="Optimized amplitude transmission spectrum",  linestyle=:dash)
plot!(δ_rad_over_um, abs2.(eval_transmission(vec_0, p)[1]), label="Initial guess")
plot!(δ_rad_over_um, abs2.(eval_transmission(sol_optim.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(joinpath(plots_folder_path, "optimization_amplitude_target_transmission_$timestamp.png"))
display(h)


# Transmission spectrum - phase
h = plot(δ_rad_over_um, fitted_phase_target_transmission, label="Phase target", xlabel="δ", ylabel="Phase", marker=:circle, title="Optimized phase transmission spectrum",  linestyle=:dash)
plot!(δ_rad_over_um, unwrap(angle.(eval_transmission(vec_0, p)[1])), label="Initial guess")
plot!(δ_rad_over_um, unwrap(angle.(eval_transmission(sol_optim.u, p)[1])), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(joinpath(plots_folder_path, "optimization_phase_target_transmission_$timestamp.png"))
display(h)


# Plot actual points we are optimizing on into the results to avoid interpolation errors
# Plotting κ - Coupling coefficient as function of the position  
h = plot(0:0.05:L, κ_interp(0:0.05:L), xlabel="z [μm]", ylabel="κ(z)", marker=:cross, linestyle=:dot, label="Optimized κ(z)")
plot!(sort(vec_κ[1:npts]), vec_κ[npts+1:end], xlabel="z [μm]", ylabel="κ(z)", marker=:cross, linestyle=:dot, label="Initial guess")
display(h)

# Plotting Δ 
h = plot(0:0.05:L, Δ_interp(0:0.05:L), xlabel="z [μm]", ylabel="Δ(z)", marker=:cross, linestyle=:dot, label="Optimized Δ(z)")
plot!(sort(vec_Δ[1:npts]), vec_Δ[npts+1:end], xlabel="z [μm]", ylabel="κ(z)", marker=:cross, linestyle=:dot, label="Initial guess")
display(h)

# Plotting heatmap over z and δ for phase and amplitude of mode A and B (reflection and transmission)
# params = κ(0:0.05:L), Δ(0:0.05:L), δ₀
# z = collect(LinRange(0, L, 121))
const δ₀_heatmap = collect(LinRange(-3,3,1000))
params = (κ_interp, Δ_interp, δ₀_heatmap)
plot_heatmap_over_z_and_δ_for_transmission_and_reflection(params)

# Save and extract amplitude and phase arrays
# Final save of amplitude and phase values for reflection and transmission
transmission_amplitude_and_phase_array[1] = abs2.(eval_transmission(sol_optim.u, p)[1])
transmission_amplitude_and_phase_array[2] = unwrap(angle.(eval_transmission(sol_optim.u, p)[1]))
reflection_amplitude_and_phase_array[1] = abs2.(eval_reflection(sol_optim.u, p)[1])
reflection_amplitude_and_phase_array[2] = unwrap(angle.(eval_reflection(sol_optim.u, p)[1]))
optimized_parameters_array[1] = sol_optim.u[1:npts]
optimized_parameters_array[2] = sol_optim.u[npts+1:2*npts]
optimized_parameters_array[3] = sol_optim.u[2*npts+1:3*npts]
optimized_parameters_array[4] = sol_optim.u[3*npts+1:end]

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
    # objective_function_values_smoothness_condition = objective_function_values_smoothness_condition,
)
df3 = DataFrame(
            optimized_coupling_coefficient_x = optimized_parameters_array[1],
            optimized_coupling_coefficient_y = optimized_parameters_array[2],
            optimized_detuning_x = optimized_parameters_array[3],
            optimized_detuning_y = optimized_parameters_array[4]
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
# script_filename = "Kappa_and_Lambda_transmission_optimization_single_core_BBO_adaptive_de_rand_1_bin_radiuslimited.jl"        
script_filename = @__FILE__     
script_content = read(script_filename, String)

# Step 2: Access the last elements of the arrays
last_value_diff_to_amplitude_target = objective_function_values_diff_to_amplitude_target[end]
last_value_diff_to_phase_target = objective_function_values_diff_to_phase_target[end]
# last_value_smoothness_condition = objective_function_values_smoothness_condition[end]

println()
println("The sweep parameters: yκ_upperbound: $yκ_upperbound, yΔ_tolerance_to_linear: $yΔ_tolerance_to_linear, L: $L, max_time_optim: $max_time_optim")
println()
println("Last value of objective_function_values_diff_to_amplitude_target: $last_value_diff_to_amplitude_target\n")
println("Last value of objective_function_values_diff_to_phase_target: $last_value_diff_to_phase_target\n")
# println("Last value of objective_function_values_smoothness_condition: $last_value_smoothness_condition\n")

# Step 3: Write to a .txt file
output_filename = joinpath(plots_folder_path, "script_and_last_values.txt")

open(output_filename, "w") do file
    # Write the script content
    write(file, script_content)
    write(file, "\nThe sweep parameters: yκ_upperbound: $yκ_upperbound, yΔ_tolerance_to_linear: $yΔ_tolerance_to_linear, L: $L, max_time_optim: $max_time_optim\n")
    # Append the last values of the arrays
    write(file, "\n\n# Last values of the arrays\n")
    write(file, "\nLast value of objective_function_values_diff_to_amplitude_target: $last_value_diff_to_amplitude_target\n")
    write(file, "\nLast value of objective_function_values_diff_to_phase_target: $last_value_diff_to_phase_target\n")
    # write(file, "Last value of objective_function_values_smoothness_condition: $last_value_smoothness_condition\n")
end

println("Script and last values saved to $output_filename")



