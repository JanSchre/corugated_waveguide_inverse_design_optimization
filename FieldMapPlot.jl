using .CoupledMode
using Plots

# Load optimized parameters (replace with actual best solution from optimization)
# This can be passed as a function argument or loaded from file.
const L = 1000.0
const δ₀ = collect(LinRange(-3.0, 3.0, 1000))

# Define interpolated κ and Δ from optimized variables
function build_interpolants(u::Vector{Float64}, npts::Int)
    xκ = sort(u[1:npts])
    yκ = u[npts+1:2npts]
    xΔ = sort(u[2npts+1:3npts])
    yΔ = u[3npts+1:end]
    κ = interpolate((xκ,), yκ, Gridded(Linear()))
    Δ = interpolate((xΔ,), yΔ, Gridded(Linear()))
    return (x -> κ(x), x -> Δ(x))
end

function plot_field_map(u::Vector{Float64}; npts::Int=21)
    κ, Δ = build_interpolants(u, npts)
    p = (κ, Δ, δ₀)
    A, B = get_A_and_B(p)
    z_vals = collect(LinRange(0, L, size(A, 3)))

    heatmap(z_vals, δ₀, log.(abs2.(B)), xlabel="z [μm]", ylabel="δ [rad/μm]", title="Transmission |B|² [log scale]", colorbar=true)
    savefig("field_map_transmission.png")
end

# Example usage (replace `best_u` with actual optimized solution):
# plot_field_map(best_u)