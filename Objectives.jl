module Objectives

using ..CoupledMode
using LsqFit, Statistics
using DSP

export tilted_parabola_model, objective_reflection, objective_transmission

function tilted_parabola_model(x, p)
    a, b, c = p
    return a .* x.^2 .+ b .* x .+ c
end

function detrend(data::Vector)
    n = length(data)
    x = collect(1:n)
    X = [ones(n) x]
    β = X \ data
    trend = X * β
    return data - trend
end

function objective_reflection(u, δ₀; amplitude_target, w_amp=1.0, w_phase=0.0)
    r, _, _, _, _, _, _ = eval_reflection(u, δ₀)
    sampled_x = collect(-3:0.05:3)
    sampled_y = unwrap(angle.(r))
    p0 = [3, 0.0, 0.0]
    bounds = (lower=[0.5, -Inf, -Inf], upper=[Inf, Inf, Inf])
    fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0; bounds...)
    fitted = tilted_parabola_model(sampled_x, coef(fit))

    cost_amp = sum(abs2, abs2.(r) .- amplitude_target)
    cost_phase = sum(abs2, sampled_y .- fitted)

    return w_amp * cost_amp + w_phase * cost_phase
end

function objective_transmission(u, δ₀; amplitude_target, w_amp=1.0, w_phase=1.0)
    t, _, _, _, _, _, _ = eval_transmission(u, δ₀)
    sampled_x = collect(-3:0.05:3)
    sampled_y = detrend(unwrap(angle.(t)))
    p0 = [3, 0.0, 0.0]
    bounds = (lower=[1.0, -Inf, -Inf], upper=[Inf, Inf, Inf])
    fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0; bounds...)
    fitted = tilted_parabola_model(sampled_x, coef(fit))

    cost_amp = sum(abs2, abs2.(t) .- amplitude_target)
    cost_phase = sum(abs2, sampled_y .- fitted)

    return w_amp * cost_amp + w_phase * cost_phase
end

end # module