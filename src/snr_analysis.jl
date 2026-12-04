"""
SNR and SAR analysis over the neonatal brain model.
"""

import BiotSavartRF: make_grid_3d, Grid3D

struct CoilAnalysisResult
    brain        :: NeonatalBrain
    coil         :: RFCoil
    f0           :: Float64
    grid         :: Grid3D
    tissue_mask  :: Array{TissueType, 3}
    b1_map       :: Array{Float64, 3}
    efield_map   :: Array{Float64, 3}
    sar_map      :: Array{Float64, 3}
    snr_map      :: Array{Float64, 3}   # absolute SNR — comparable across coils
    snr_map_norm :: Array{Float64, 3}   # normalized [0,1] — for display only
    circuit      :: CircuitParams
    R_sample     :: Float64             # tissue (sample) noise resistance [Ω]
    noise_ratio  :: Float64             # η = sample share of total noise power
    V_noise      :: Float64             # total noise density [nV/√Hz]
end

"""
    analyze_coil(coil, brain, f0; n_grid=20, include_sample_noise=true,
                 T_coil=290.0, T_sample=310.0, verbose=true) -> CoilAnalysisResult

SNR per voxel = B1[µT/A] / V_noise[nV/√Hz], with

    V_noise = √(4 k_B (T_coil·R_AC + T_sample·R_sample))

- R_AC     : coil resistance incl. skin and proximity effect (`circuit_params`)
- R_sample : tissue loss resistance, Σ σ_t |E|² ΔV over head voxels (per A²),
             with E = ω|A| the free-space induced field. This omits the
             conservative (charge) field and the capacitive field from the
             winding voltage, so it is an estimate, not a full-wave result.

Absolute and comparable across coils. Set `include_sample_noise=false` for the
coil-noise-only model.
"""
function analyze_coil(coil::RFCoil, brain::NeonatalBrain, f0::Float64; n_grid=20,
                      include_sample_noise::Bool=true,
                      T_coil::Float64=290.0, T_sample::Float64=310.0,
                      verbose::Bool=true)
    verbose && println("Analyzing $(typeof(coil)) for $(age_label(brain)) @ $(round(f0/1e6,digits=2)) MHz...")

    lim_x = brain.head_ap_m / 2 * 1.05
    lim_y = brain.head_lr_m / 2 * 1.05
    lim_z = brain.head_si_m / 2 * 1.05
    grid  = make_grid_3d((-lim_x, lim_x), (-lim_y, lim_y), (-lim_z, lim_z), n=n_grid)

    verbose && println("  Building tissue mask...")
    tmask = tissue_mask(brain, grid)

    segs  = coil_segments(coil)
    ω     = 2π * f0

    verbose && println("  Computing B1 and E fields ($(n_grid^3) voxels)...")
    nx, ny, nz = n_grid, n_grid, n_grid
    b1    = Array{Float64}(undef, nx, ny, nz)
    emag  = Array{Float64}(undef, nx, ny, nz)
    sar   = Array{Float64}(undef, nx, ny, nz)
    snr   = zeros(nx, ny, nz)

    # Voxel volume [m³] for the R_sample integral
    dV = (grid.xs[2] - grid.xs[1]) * (grid.ys[2] - grid.ys[1]) * (grid.zs[2] - grid.zs[1])

    tp = tissue_properties(brain, f0)

    R_sample = 0.0
    for k in 1:nz, j in 1:ny, i in 1:nx
        r    = SVector{3,Float64}(grid.xs[i], grid.ys[j], grid.zs[k])
        t    = tmask[i,j,k]

        B    = bfield(segs, r)
        b1[i,j,k] = norm(B) * 1e6     # µT/A

        A    = vector_potential(segs, r)
        e_v  = ω * norm(A)            # V/m per A
        emag[i,j,k] = e_v

        if t == Background
            sar[i,j,k] = 0.0
        else
            σ_t = tp[t].conductivity
            sar[i,j,k] = σ_t * e_v^2 / 1050.0
            R_sample  += σ_t * e_v^2 * dV       # Ω (per A²)
        end
    end

    # Noise: coil (skin + proximity) and, optionally, tissue
    cp      = circuit_params(coil, f0)
    R_coil  = cp.R_ac
    R_samp  = include_sample_noise ? R_sample : 0.0
    k_B     = 1.380649e-23
    P_noise = T_coil * R_coil + T_sample * R_samp           # K·Ω
    V_noise = sqrt(4.0 * k_B * P_noise) * 1e9               # nV/√Hz
    η       = T_sample * R_samp / P_noise

    for I in eachindex(snr)
        tmask[I] == Background && continue
        snr[I] = b1[I] / V_noise      # absolute, comparable across coils
    end

    # Normalized SNR for display only — NOT used in optimization metrics
    snr_max  = maximum(snr)
    snr_norm = snr_max > 0 ? snr ./ snr_max : copy(snr)

    verbose && println("  Done. R_AC=$(round(R_coil*1000,digits=1))mΩ  " *
            "R_sample=$(round(R_sample*1000,digits=1))mΩ  " *
            "η=$(round(100η,digits=0))%  " *
            "V_noise=$(round(V_noise,digits=3))nV/√Hz")
    CoilAnalysisResult(brain, coil, f0, grid, tmask, b1, emag, sar, snr, snr_norm, cp,
                       R_sample, η, V_noise)
end

function mean_snr(r::CoilAnalysisResult; tissue=GrayMatter)
    vals = r.snr_map[r.tissue_mask .== tissue]
    isempty(vals) && return 0.0
    return sum(vals) / length(vals)
end

function peak_sar(r::CoilAnalysisResult; tissue=nothing)
    vals = tissue === nothing ?
        r.sar_map[r.tissue_mask .!= Background] :
        r.sar_map[r.tissue_mask .== tissue]
    isempty(vals) && return 0.0
    return maximum(vals)
end

snr_map(r::CoilAnalysisResult)      = r.snr_map
snr_map_norm(r::CoilAnalysisResult) = r.snr_map_norm

function sar_map_brain(r::CoilAnalysisResult)
    s = copy(r.sar_map)
    s[r.tissue_mask .== Background] .= 0.0
    return s
end

function Base.show(io::IO, r::CoilAnalysisResult)
    cp = r.circuit
    println(io, "─"^56)
    println(io, "  Coil Analysis Result")
    println(io, "─"^56)
    println(io, "  Brain:            $(age_label(r.brain))")
    println(io, "  Coil:             $(typeof(r.coil))")
    println(io, "  f0:               $(round(r.f0/1e6, digits=2)) MHz")
    F_skin = cp.R_ac / cp.R_dc - cp.proximity_factor
    println(io, "  R_AC (coil):      $(round(cp.R_ac*1000, digits=2)) mΩ")
    println(io, "  Proximity loss:   +$(round(100 * cp.proximity_factor / F_skin, digits=1))% over skin-only")
    println(io, "  R_sample (head):  $(round(r.R_sample*1000, digits=2)) mΩ")
    println(io, "  Sample noise η:   $(round(100 * r.noise_ratio, digits=1))% of noise power")
    println(io, "  V_noise:          $(round(r.V_noise, digits=3)) nV/√Hz")
    println(io, "  Q:                $(round(cp.Q0, digits=1))")
    println(io, "  Mean SNR (GM):    $(round(mean_snr(r, tissue=GrayMatter), digits=4))")
    println(io, "  Mean SNR (WM):    $(round(mean_snr(r, tissue=WhiteMatter), digits=4))")
    println(io, "  Peak SAR:         $(round(peak_sar(r)*1e3, digits=3)) mW/kg")
    print(io,   "─"^56)
end

function snr_comparison(coils::Vector, labels::Vector{String},
                         brain::NeonatalBrain, f0::Float64; n_grid=15)
    results = [analyze_coil(c, brain, f0; n_grid=n_grid) for c in coils]
    sep = "─"^80
    println("\n$sep")
    println("  Coil Comparison — $(age_label(brain)) @ $(round(f0/1e6,digits=2)) MHz")
    println(sep)
    println("  " * rpad("Coil",22) * lpad("SNR_GM",10) * lpad("SNR_WM",10) *
            lpad("PeakSAR",10) * lpad("Q",8) * lpad("R_AC[mΩ]",10) * lpad("R_s[mΩ]",10))
    println("  " * "─"^78)
    for (lbl, r) in zip(labels, results)
        println("  " * rpad(lbl, 22) *
                lpad(round(mean_snr(r, tissue=GrayMatter),  digits=4), 10) *
                lpad(round(mean_snr(r, tissue=WhiteMatter), digits=4), 10) *
                lpad(round(peak_sar(r)*1e3, digits=2), 10) *
                lpad(round(r.circuit.Q0, digits=1), 8) *
                lpad(round(r.circuit.R_ac*1000, digits=1), 10) *
                lpad(round(r.R_sample*1000, digits=1), 10))
    end
    println(sep * "\n")
    return results
end

export CoilAnalysisResult, analyze_coil
export mean_snr, peak_sar, snr_map, snr_map_norm, sar_map_brain, snr_comparison
