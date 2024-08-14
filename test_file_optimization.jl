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