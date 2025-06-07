module CoupledMode

using DifferentialEquations, Interpolations, LinearAlgebra

export sech2, sech2_dB, coupled_mode_equations!, eval_reflection, eval_transmission, get_A_and_B

"""
    sech2(x, x0, fwhm, amplitude)
Returns a squared hyperbolic secant function.
"""
function sech2(x, x0, fwhm, amplitude)
    return amplitude ./ cosh.(1.76 .* (x .- x0) ./ fwhm).^2
end

"""
    sech2_dB(x, x0, fwhm, amplitude)
Same as `sech2`, but returns the result in dB.
"""
function sech2_dB(x, x0, fwhm, amplitude)
    return 10 .* log10.(sech2(x, x0, fwhm, amplitude))
end

"""
    coupled_mode_equations!(du, u, params, z)
RHS of the coupled-mode equations.
"""
function coupled_mode_equations!(du::Array{ComplexF64,2}, u::Array{ComplexF64,2}, params, z)
    κ, Δ, δ₀ = params
    κ = κ(z)
    δ = δ₀ .- Δ(z)

    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]

    @. dA = -1im * δ * A + κ * B
    @. dB =  1im * δ * B + conj(κ) * A
end

"""
    eval_reflection(u, δ₀)
Solves the coupled-mode equations and returns the reflection coefficient.
"""
function eval_reflection(u, δ₀)
    # npts = length(δ₀)
    L = 1000.0  # waveguide length [μm]
    x_knots_κ = sort(u[1:npts])
    y_knots_κ = u[npts+1:2npts]
    x_knots_Δ = sort(u[2npts+1:3npts])
    y_knots_Δ = u[3npts+1:end]

    κ_interp = scale(interpolate(y_knots_κ, BSpline(Quadratic())), range(0, L, length=npts))
    Δ_interp = scale(interpolate(y_knots_Δ, BSpline(Quadratic())), range(0, L, length=npts))

    u0 = Array{ComplexF64, 2}(undef, (npts, 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    params = (κ_interp, Δ_interp, δ₀)
    prob = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=prob.tspan)

    r = sol.u[2][:, 1] ./ sol.u[end][:, 2]
    return r, x_knots_κ, y_knots_κ, x_knots_Δ, y_knots_Δ, κ_interp.(range(0,L,length=100)), Δ_interp.(range(0,L,length=100))
end

"""
    eval_transmission(u, δ₀)
Solves the coupled-mode equations and returns the transmission coefficient.
"""
function eval_transmission(u, δ₀)
    npts = length(u) ÷ 4  # Ensure npts is an integer
    if length(u) != 4 * npts
        error("Size mismatch: Expected u to have size $(4 * npts), but got $(length(u)). Check npts and δ₀ consistency.")
    end

    L = 1000.0
    x_knots_κ = sort(u[1:npts])
    y_knots_κ = u[npts+1:2npts]
    x_knots_Δ = sort(u[2npts+1:3npts])
    y_knots_Δ = u[3npts+1:end]

    # Ensure x_knots_κ and x_knots_Δ are integers if used for indexing
    if any(x -> x isa Float64 && x != floor(x), x_knots_κ) || any(x -> x isa Float64 && x != floor(x), x_knots_Δ)
        error("x_knots_κ or x_knots_Δ contains non-integer values.")
    end

    κ_interp = interpolate((x_knots_κ,), y_knots_κ, Gridded(Linear()))
    Δ_interp = interpolate((x_knots_Δ,), y_knots_Δ, Gridded(Linear()))

    u0 = Array{ComplexF64, 2}(undef, (length(δ₀), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    params = (κ_interp, Δ_interp, δ₀)
    prob = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=prob.tspan)

    t = sol.u[1][:, 2] ./ sol.u[end][:, 2]
    return t, x_knots_κ, y_knots_κ, x_knots_Δ, y_knots_Δ, κ_interp.(range(0, L, length=100)), Δ_interp.(range(0, L, length=100))
end

"""
    get_A_and_B(p::Tuple)
Returns fields A and B over propagation and detuning axes.
"""
function get_A_and_B(p)
    number_of_z = 999
    δ₀ = collect(LinRange(-1000, 1000, 1000))
    u0 = Array{ComplexF64, 2}(undef, (length(δ₀), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    L = 1000.0
    prob = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), p)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=L/number_of_z)

    u = cat(sol.u..., dims=3)
    A = u[:, 1, :] ./ u[:, 2, end]
    B = u[:, 2, :] ./ u[:, 2, end]
    return A, B
end

end # module
