# # using Random
# # using Plots
# # using LsqFit

# # # Function to generate random angle for tilting
# # function random_angle()
# #     return -0.5 + (0.5 - (-0.5)) * rand()
# # end

# # # Function to define a tilted parabola
# # function tilted_parabola(x, angle)
# #     a, b, c = 1.0, 5.0, 10.0 # Coefficients for the standard parabola y = ax^2 + bx + c
# #     y = a * x.^2 + b * x .+ c

# #     # Rotation matrix
# #     rotation_matrix = [cos(angle) -sin(angle); sin(angle) cos(angle)]

# #     # Apply the rotation
# #     coords = [x y]'
# #     tilted_coords = rotation_matrix * coords
# #     tilted_x = tilted_coords[1, :]
# #     tilted_y = tilted_coords[2, :]
    
# #     return tilted_x, tilted_y
# # end

# # # Generate random angle
# # theta = random_angle()

# # # Define x range
# # x = -10:0.1:10

# # # Get tilted parabola coordinates
# # tilted_x, tilted_y = tilted_parabola(x, theta)

# # # Sample 20 equidistant points
# # n_samples = 20
# # sample_indices = LinRange(1, length(tilted_x), n_samples)
# # sample_indices = round.(Int, sample_indices)
# # sampled_x = tilted_x[sample_indices]
# # sampled_y = tilted_y[sample_indices]

# # # Apply inverse rotation to the sampled points
# # inverse_rotation_matrix = [cos(-theta) -sin(-theta); sin(-theta) cos(-theta)]
# # sampled_coords = [sampled_x sampled_y]'
# # original_coords = inverse_rotation_matrix * sampled_coords
# # original_x = original_coords[1, :]
# # original_y = original_coords[2, :]

# # # Fit a standard parabola to the original (unrotated) sample points
# # model(x, p) = p[1] * x.^2 .+ p[2] * x .+ p[3]
# # fit = curve_fit(model, original_x, original_y, [1.0, 0.0, 0.0])
# # fitted_params = fit.param

# # # Define the fitted standard parabola
# # fitted_original_y = model(x, fitted_params)

# # # Rotate the fitted parabola back to the original tilt
# # fitted_coords = [x fitted_original_y]'
# # tilted_fitted_coords = inverse_rotation_matrix \ fitted_coords
# # tilted_fitted_x = tilted_fitted_coords[1, :]
# # tilted_fitted_y = tilted_fitted_coords[2, :]

# # # Plotting the tilted parabola and the fitted parabola
# # plt = plot(tilted_x, tilted_y, label="Original Tilted Parabola", xlabel="x", ylabel="y")
# # scatter!(sampled_x, sampled_y, label="Sampled Points")
# # plot!(tilted_fitted_x, tilted_fitted_y, label="Fitted Tilted Parabola", linestyle=:dash)
# # title!("Randomly Tilted Parabola with Fitted Curve")
# # display(plt)

# # println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3])")







# using Random
# using Plots
# using LsqFit

# # Function to generate random angle for tilting
# function random_angle()
#     return -0.05 + (0.05 - (-0.05)) * rand()
# end

# # Function to define a tilted parabola
# function tilted_parabola(x, angle)
#     a, b, c = 1.0, 5.0, 10.0 # Coefficients for the standard parabola y = ax^2 + bx + c
#     y = a * x.^2 + b * x .+ c

#     # Rotation matrix
#     rotation_matrix = [cos(angle) -sin(angle); sin(angle) cos(angle)]

#     # Apply the rotation
#     coords = [x y]'
#     tilted_coords = rotation_matrix * coords
#     tilted_x = tilted_coords[1, :]
#     tilted_y = tilted_coords[2, :]
    
#     return tilted_x, tilted_y
# end

# # Generate random angle
# theta = random_angle()

# # Define x range
# x = -10:0.1:10

# # Get tilted parabola coordinates
# tilted_x, tilted_y = tilted_parabola(x, theta)

# # Sample 20 equidistant points
# n_samples = 20
# sample_indices = LinRange(1, length(tilted_x), n_samples)
# sample_indices = round.(Int, sample_indices)
# sampled_x = tilted_x[sample_indices]
# sampled_y = tilted_y[sample_indices]

# # Define the model for the tilted parabola
# function tilted_parabola_model(x, p)
#     a, b, c, theta = p
#     y = a * x.^2 .+ b * x .+ c
#     rotation_matrix = [cos(theta) -sin(theta); sin(theta) cos(theta)]
#     coords = [x y]'
#     tilted_coords = rotation_matrix * coords
#     return tilted_coords[2, :]  # Return the y-coordinates after rotation
# end

# # Initial parameter guesses
# p0 = [1.0, 0.0, 0.0, 0.0]

# # Perform the fit
# fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0)
# fitted_params = fit.param

# # Define the fitted tilted parabola using the fitted parameters
# fitted_y = tilted_parabola_model(x, fitted_params)

# # Plotting the tilted parabola and the fitted parabola
# plt = plot(tilted_x, tilted_y, label="Original Tilted Parabola", xlabel="x", ylabel="y")
# scatter!(sampled_x, sampled_y, label="Sampled Points")
# plot!(x, fitted_y, label="Fitted Tilted Parabola", linestyle=:dash)
# title!("Randomly Tilted Parabola with Fitted Curve")
# display(plt)

# println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")





using Random
using Plots
using LsqFit

# Function to generate random angle for tilting - between -0.05 and 0.05
function random_angle()
    return -0.05 + (0.05 - (-0.05)) * rand()
end

# Function to define a tilted parabola
function tilted_parabola(x, angle)
    a, b, c = 1.0, 4.0, 7.0 # Coefficients for the standard parabola y = ax^2 + bx + c
    y = a * x.^2 + b * x .+ c

    # Rotation matrix
    rotation_matrix = [cos(angle) -sin(angle); sin(angle) cos(angle)]

    # Apply the rotation
    coords = [x y]'
    tilted_coords = rotation_matrix * coords
    tilted_x = tilted_coords[1, :]
    tilted_y = tilted_coords[2, :]
    
    return tilted_x, tilted_y, a, b, c
end

# Generate random angle
theta = random_angle()

# Define x range
x = -10:0.1:10

# Get tilted parabola coordinates
tilted_x, tilted_y, a, b, c = tilted_parabola(x, theta)

# Sample 20 equidistant points
n_samples = 20
sample_indices = LinRange(1, length(tilted_x), n_samples)
sample_indices = round.(Int, sample_indices)
sampled_x = tilted_x[sample_indices]
sampled_y = tilted_y[sample_indices]

# Define the model for the tilted parabola
function tilted_parabola_model(x, p)
    a, b, c, theta = p
    y = a * x.^2 .+ b * x .+ c
    rotation_matrix = [cos(theta) -sin(theta); sin(theta) cos(theta)]
    coords = [x y]'
    tilted_coords = rotation_matrix * coords
    return tilted_coords[2, :]  # Return the y-coordinates after rotation
end

# Initial parameter guesses
p0 = [1.0, 0.0, 0.0, 0.0]

# Perform the fit
fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0)
fitted_params = fit.param

# Define the fitted tilted parabola using the fitted parameters
fitted_y = tilted_parabola_model(x, fitted_params)

# Plotting the tilted parabola and the fitted parabola
plt = plot(tilted_x, tilted_y, label="Original Tilted Parabola", xlabel="x", ylabel="y")
scatter!(sampled_x, sampled_y, label="Sampled Points")
plot!(x, fitted_y, label="Fitted Tilted Parabola", linestyle=:dash)
title!("Randomly Tilted Parabola with Fitted Curve")
display(plt)

# Print real and fitted theta values
println("Real parameters: a=$a, b=$b, c=$c, theta=$theta")
println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")
