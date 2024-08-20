test_file_optimization.jl 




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
x_range = [1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225, 256, 289, 324, 361, 400]
# x_range = range(1, 20, length=20)
# Calculate the corresponding y values for the function x^2
y_values = x_range .^ 4 .* 70000.5 .* randn(length(x_range)) .+ 10000 .* randn(length(x_range))
y_values = x_range .^ 7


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

function trapezoidal_rule(x, y)
    n = length(x)
    area = 0.0
    for i in 1:(n-1)
        area += 0.5 * (x[i+1] - x[i]) * (y[i+1] + y[i])
    end
    return area
end

# smoothness_cost = curvature_smoothness(a)
# println("Smoothness cost: ", smoothness_cost)
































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


## -------------------------------------------------------------------------------------------------------------------------------- 
using Interpolations
using Plots

# Assuming u is defined and npts is the number of points
# u = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]
u = vec_0

npts = 20

# Create the interpolations
κ_interpolation = interpolate(u[1:npts], BSpline(Linear()))
Δ_interpolation = interpolate(u[2*npts+1:3*npts], BSpline(Linear()))

extrapolate(scale(interpolate(u[1:npts], BSpline(Linear())), u[npts+1:2*npts]))

# Scale the interpolations
κ = scale(κ_interpolation, (range(u[npts+1], stop=u[2*npts], length=npts),))
Δ = scale(Δ_interpolation, (range(u[3*npts+1], stop=u[end], length=npts),))

# Print the results
println("κ: ", κ)
println("Δ: ", Δ)

# Plot the results
x_κ = range(u[npts+1], stop=u[2*npts], length=npts)
y_κ = [κ(x) for x in x_κ]

x_Δ = range(u[3*npts+1], stop=u[end], length=npts)
y_Δ = [Δ(x) for x in x_Δ]

plot(x_κ, y_κ, label="κ Interpolation", xlabel="x", ylabel="κ", title="κ Interpolation Plot")
plot!(x_Δ, y_Δ, label="Δ Interpolation", xlabel="x", ylabel="Δ", title="Δ Interpolation Plot")


## -------------------------------------------------------------------------------------------------------------------------------- 

using Interpolations
using Plots

u = vec_0

# κ = scale(interpolate(u[1:npts], BSpline(Linear())), u[npts+1:2*npts])
# Δ = scale(interpolate(u[2*npts+1:3*npts], BSpline(Linear())), u[3*npts+1:end])

# Define your x and y coordinates
# x_coords = [1.0, 2.0, 30.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]
# y_coords = [2.0, 32.0, 5.0, 709.0, -11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0, 41.0, 43.0, 47.0, 53.0, 59.0, 61.0, 67.0, 71.0]
x_coords = u[1:npts]
y_coords = u[npts+1:2*npts]


# Create the interpolation
interp = interpolate((sort(x_coords),), y_coords, Gridded(Linear()))

# Print the interpolated values at some points
println("Interpolated value at x = 5.5: ", interp(5.5))
println("Interpolated value at x = 10.5: ", interp(10.5))

# Plot the results
x_range = range(minimum(x_coords), stop=maximum(x_coords), length=10000)
y_interp = [interp(x) for x in x_range]

plot(sort(x_coords), y_coords, seriestype=:scatter, label="Original Points", xlabel="x", ylabel="y", title="Linear Interpolation")
plot!(x_range, y_interp, label="Interpolated Curve")














println("fitted_phase_target_transmission: ", fitted_phase_target_transmission)














# function objective_reflection(u, p)

#     """
#     Objective function for the optimization problem for the reflection
        
#         u: Array - Optimization variables
#         p: Array - Problem parameters
#         """
#     r, κ_intermediate, Δ_intermediate = eval_reflection(u, p) # κ_intermediate, Δ_intermediate are vertically concatenated. containing first their x coordinates and then their y coordinates 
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
#     # println("fitted_phase_target: ", fitted_phase_target)
#     # println("size fitted_phase_target: ", size(fitted_phase_target))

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
#     # --> objective_function_value_smoothness_condition = w_kappa * curvature_smoothness(κ_intermediate) + curvature_smoothness(Δ_intermediate)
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
#     # push!(objective_function_values_smoothness_condition, objective_function_value_smoothness_condition)
    
    
#     # Plot intermediate steps of the optimization
#     if i % 100 == 0

#         # println("Maximum consecutive difference angle.(r): ", max_consecutive_difference(angle.(r)))  
#         # println("Maximum consecutive difference unwrap(angle.(r)): ", max_consecutive_difference(unwrap(angle.(r))))
#         # println("Maximum consecutive difference eliminate_jumps(angle.(r)): ", max_consecutive_difference(eliminate_jumps(angle.(r))))    

#         # Plot the original phase
#         # plt6 = plot(collect(-3:0.05:3), angle.(r), title="Original Phase", xlabel="Index", ylabel="Phase")
#         # # Plot the unwrapped phase
#         # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(r)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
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
#         p3 = plot(κ_intermediate[1], κ_intermediate[2], xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized coupling coefficient κ(z)")
#         p4 = plot(Δ_intermediate[1], Δ_intermediate[2], xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized Δ(z)")
#         p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
#         p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
#         p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="NOT INCLUDED ATM!!!! : Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
#         # p8 = plot(collect(-3:0.05:3), angle.(r), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
#         # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(r)), label="Eliminated Jumps")
#         # plot!(collect(-3:0.05:3), unwrapped_phase_reflection, label="Built in Julia Unwrap")

#         # print parabola fit params 
#         # println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")

#         # save amplitude and phase values for reflection
#         reflection_amplitude_and_phase_array[1] = abs2.(r)
#         reflection_amplitude_and_phase_array[2] = unwrap(angle.(r))
#         optimized_parameters_array[1] = κ_intermediate
#         optimized_parameters_array[2] = Δ_intermediate

#         df1 = DataFrame(
#             optimized_coupling_coefficient_x = optimized_parameters_array[1][1],
#             optimized_coupling_coefficient_y = optimized_parameters_array[1][2],
#             optimized_detuning_x = optimized_parameters_array[2][1],
#             optimized_detuning_y = optimized_parameters_array[2][2]
#         )

#         file_path_optimized_parameters = joinpath(plots_folder_path, "results_optimized_parameters.csv")
#         CSV.write(file_path_optimized_parameters, df1)

#         # Combine the plots into one figure with a 3x1 layout
#         intermediate_plot_combined = plot(p1, p2, p3, p4, p5, p6, p7, layout=(3, 2),  size=(1500, 1500)) #2000
#         savefig(plots_folder_path * "optimization_intermediat_step_reflection_$i.png")
#         display(intermediate_plot_combined)

#         # Print current cost function values
#         println("objective_function_value_diff_to_amplitude_target: ", objective_function_value_diff_to_amplitude_target, " w_amp_diff: ", w_amp_diff, " total: ", w_amp_diff*objective_function_value_diff_to_amplitude_target)
#         println("objective_function_value_diff_to_phase_target: ", objective_function_value_diff_to_phase_target, " w_phase_diff: ", w_phase_diff, " total: ", w_phase_diff*objective_function_value_diff_to_phase_target)
#         println("NOT INCLUDED ATM!!!! : objective_function_value_smoothness_condition: ", objective_function_value_smoothness_condition, " w_smooth: ", w_smooth, " total: ", w_smooth*objective_function_value_smoothness_condition)
#     end


#     # Cost function maybe pearson correlation instead of abs2 eucledian distance
#     return w_amp_diff*objective_function_value_diff_to_amplitude_target + w_phase_diff*objective_function_value_diff_to_phase_target   # + w_smooth*objective_function_value_smoothness_condition
# end

















function objective_reflection(u, p) # u = vec_0 befor x0
    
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
    p0 = [3, 0.0, 0.0, 0.0]

    lower_p_bounds = [-Inf, 0, -Inf, -1]
    upper_p_bounds = [Inf, 0, Inf, 1]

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
    objective_function_value_diff_to_phase_target = sum(abs2.(unwrap(angle.(r)) .- fitted_phase_target))
    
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
        # plt6 = plot(collect(-3:0.05:3), angle.(r), title="Original Phase", xlabel="Index", ylabel="Phase")
        # # Plot the unwrapped phase
        # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(r)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
        # display(plt6)

        # eliminated_jumps_phase_reflection = eliminate_jumps(angle.(r))
        unwrapped_phase_reflection = unwrap(angle.(r))

        # print individual plots
        p1 = plot(collect(-3:0.05:3), abs2.(r) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i - Optim on reflection", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.05:3), abs2.(r), label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), amplitude_target, label="amp target reflection", marker=:circle, linestyle=:dash)
        p2 = plot(collect(-3:0.05:3), unwrapped_phase_reflection .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="δ", ylabel="Phase")
        plot!(collect(-3:0.05:3), unwrapped_phase_reflection, label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.05:3), fitted_phase_target, label="phase target reflection", marker=:circle, linestyle=:dash)
        p3 = plot(xκ_intermediate, yκ_intermediate, xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized coupling coefficient κ(z)")
        p4 = plot(xΔ_intermediate, yΔ_intermediate, xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized Δ(z)")
        p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="NOT INCLUDED ATM!!!! : Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        # p8 = plot(collect(-3:0.05:3), angle.(r), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
        # plot!(collect(-3:0.05:3), eliminate_jumps(angle.(r)), label="Eliminated Jumps")
        # plot!(collect(-3:0.05:3), unwrapped_phase_reflection, label="Built in Julia Unwrap")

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
        savefig(plots_folder_path * "optimization_intermediat_step_reflection_$i.png")
        display(intermediate_plot_combined)

        # Print current cost function values
        println("objective_function_value_diff_to_amplitude_target: ", objective_function_value_diff_to_amplitude_target, " w_amp_diff: ", w_amp_diff, " total: ", w_amp_diff*objective_function_value_diff_to_amplitude_target)
        println("objective_function_value_diff_to_phase_target: ", objective_function_value_diff_to_phase_target, " w_phase_diff: ", w_phase_diff, " total: ", w_phase_diff*objective_function_value_diff_to_phase_target)
        # println("NOT INCLUDED ATM!!!! : objective_function_value_smoothness_condition: ", objective_function_value_smoothness_condition, " w_smooth: ", w_smooth, " total: ", w_smooth*objective_function_value_smoothness_condition)
    end


    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return w_amp_diff*objective_function_value_diff_to_amplitude_target + w_phase_diff*objective_function_value_diff_to_phase_target  # + w_smooth*objective_function_value_smoothness_condition 
end

















