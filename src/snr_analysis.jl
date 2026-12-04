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
end

"""
    analyze_coil(coil, brain, f0; n_grid=20) -> CoilAnalysisResult

SNR per voxel = B1[µT/A] / V_noise[nV/√Hz]
  V_noise = sqrt(4 k_B T R_AC) where R_AC includes skin effect + proximity effect.
  Absolute and comparable across coils — a coil with lower R_AC will have
  higher SNR for the same B1 field.
"""
function analyze_coil(coil::RFCoil, brain::NeonatalBrain, f0::Float64; n_grid=20)
    println("Analyzing $(typeof(coil)) for $(age_label(brain)) @ $(round(f0/1e6,digits=2)) MHz...")

    lim_x = brain.head_ap_m / 2 * 1.05
    lim_y = brain.head_lr_m / 2 * 1.05
    lim_z = brain.head_si_m / 2 * 1.05
    grid  = make_grid_3d((-lim_x, lim_x), (-lim_y, lim_y), (-lim_z, lim_z), n=n_grid)

    println("  Building tissue mask...")
    tmask = tissue_mask(brain, grid)

    segs  = coil_segments(coil)
    ω     = 2π * f0

    println("  Computing B1 and E fields ($(n_grid^3) voxels)...")
    nx, ny, nz = n_grid, n_grid, n_grid
    b1    = Array{Float64}(undef, nx, ny, nz)
    emag  = Array{Float64}(undef, nx, ny, nz)
    sar   = Array{Float64}(undef, nx, ny, nz)
    snr   = Array{Float64}(undef, nx, ny, nz)

    # Circuit params — R_AC includes skin effect + proximity effect
    cp      = circuit_params(coil, f0)
    R_coil  = cp.R_ac
    # Johnson noise spectral density [nV/√Hz] at 290 K
    V_noise = sqrt(4.0 * 1.380649e-23 * 290.0 * R_coil) * 1e9

    tp = tissue_properties(brain, f0)

    for k in 1:nz, j in 1:ny, i in 1:nx
        r    = SVector{3,Float64}(grid.xs[i], grid.ys[j], grid.zs[k])
        t    = tmask[i,j,k]

        B    = bfield(segs, r)
        b1_v = norm(B) * 1e6          # µT/A
        b1[i,j,k] = b1_v

        A    = vector_potential(segs, r)
        e_v  = ω * norm(A)            # V/m
        emag[i,j,k] = e_v

        if t == Background
            sar[i,j,k] = 0.0
            snr[i,j,k] = 0.0
        else
            σ_t = tp[t].conductivity
            sar[i,j,k] = σ_t * e_v^2 / 1050.0
            snr[i,j,k] = b1_v / V_noise   # absolute, comparable across coils
        end
    end

    # Normalized SNR for display only — NOT used in optimization metrics
    snr_max  = maximum(snr)
    snr_norm = snr_max > 0 ? snr ./ snr_max : copy(snr)

    println("  Done. R_AC=$(round(R_coil*1000,digits=2))mΩ  " *
            "F_prox=$(round(cp.proximity_factor,digits=2))x  " *
            "V_noise=$(round(V_noise,digits=3))nV/√Hz")
    CoilAnalysisResult(brain, coil, f0, grid, tmask, b1, emag, sar, snr, snr_norm, cp)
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
    println(io, "  R_AC:             $(round(cp.R_ac*1000, digits=2)) mΩ")
    println(io, "  Proximity factor: $(round(cp.proximity_factor, digits=2))×")
    println(io, "  Q:                $(round(cp.Q0, digits=1))")
    println(io, "  Mean SNR (GM):    $(round(mean_snr(r, tissue=GrayMatter), digits=4))")
    println(io, "  Mean SNR (WM):    $(round(mean_snr(r, tissue=WhiteMatter), digits=4))")
    println(io, "  Peak SAR:         $(round(peak_sar(r)*1e3, digits=3)) mW/kg")
    print(io,   "─"^56)
end

function snr_comparison(coils::Vector, labels::Vector{String},
                         brain::NeonatalBrain, f0::Float64; n_grid=15)
    results = [analyze_coil(c, brain, f0; n_grid=n_grid) for c in coils]
    sep = "─"^70
    println("\n$sep")
    println("  Coil Comparison — $(age_label(brain)) @ $(round(f0/1e6,digits=2)) MHz")
    println(sep)
    println("  " * rpad("Coil",22) * lpad("SNR_GM",10) * lpad("SNR_WM",10) *
            lpad("PeakSAR",10) * lpad("Q",8) * lpad("R_AC[mΩ]",10))
    println("  " * "─"^68)
    for (lbl, r) in zip(labels, results)
        println("  " * rpad(lbl, 22) *
                lpad(round(mean_snr(r, tissue=GrayMatter),  digits=4), 10) *
                lpad(round(mean_snr(r, tissue=WhiteMatter), digits=4), 10) *
                lpad(round(peak_sar(r)*1e3, digits=2), 10) *
                lpad(round(r.circuit.Q0, digits=1), 8) *
                lpad(round(r.circuit.R_ac*1000, digits=1), 10))
    end
    println(sep * "\n")
    return results
end

export CoilAnalysisResult, analyze_coil
export mean_snr, peak_sar, snr_map, snr_map_norm, sar_map_brain, snr_comparison
