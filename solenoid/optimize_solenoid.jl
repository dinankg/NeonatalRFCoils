# Solenoid optimization for 36-week GA neonate receive coil
# Optimize: coil radius (clearance), n_turns, turn spacing
# Wire: 16 AWG copper (diameter = 1.291 mm)
#
# SNR model (reciprocity principle):
#   SNR ∝ B1[µT/A] / V_noise[nV/√Hz]
#   V_noise = sqrt(4 k_B T R_AC)
#   R_AC = R_DC × F_skin × F_prox  (skin effect + proximity effect)
#
# Two optimization targets:
#   1. Max FOM = sqrt(SNR × Uniformity)  — balanced
#   2. Max SNR only                      — maximum signal
#
# Plus a pure Biot-Savart run (no R_AC weighting) to separate field
# geometry effects from electrical effects.

using NeonatalRFCoils
using LowFieldRFCoils
using BiotSavartRF
using LinearAlgebra
using GLMakie

const f0              = 5.8e6    # 136 mT Larmor
const brain           = NeonatalBrain(gestational_age_weeks=36)
const max_coil_length = 0.10     # [m] user-set maximum coil length (10 cm)
const WIRE_D          = 1.291e-3 # 16 AWG wire diameter [m]

println(brain)
println()

# ── Evaluate one solenoid design ───────────────────────────────────────────────
function evaluate_solenoid(radius::Float64, n_turns::Int, insulation::Float64;
                            n_grid=12)
    # Gate 1: coil must physically fit over head
    radius < brain.head_lr_m / 2 + 0.008 &&
        return (snr=0.0, snr_bs=0.0, uniformity=0.0, fom=0.0, fom_bs=0.0,
                Q=0.0, R_ac=0.0, F_prox=0.0, feasible=false)

    coil = Solenoid(radius=radius, n_turns=n_turns,
                    wire_diameter=WIRE_D, insulation=insulation, n_seg_turn=36)

    # Gate 2: coil length must cover brain SI extent within user limit
    L = coil_length(coil)
    (L < brain.brain_si_m * 0.9 || L > max_coil_length) &&
        return (snr=0.0, snr_bs=0.0, uniformity=0.0, fom=0.0, fom_bs=0.0,
                Q=0.0, R_ac=0.0, F_prox=0.0, feasible=false)

    # Gate 3: winding must be feasible
    winding_check(coil).feasible ||
        return (snr=0.0, snr_bs=0.0, uniformity=0.0, fom=0.0, fom_bs=0.0,
                Q=0.0, R_ac=0.0, F_prox=0.0, feasible=false)

    # Gate 4: SRF > 2×f0
    cp = circuit_params(coil, f0)
    cp.srf > 2 * f0 ||
        return (snr=0.0, snr_bs=0.0, uniformity=0.0, fom=0.0, fom_bs=0.0,
                Q=cp.Q0, R_ac=cp.R_ac, F_prox=cp.proximity_factor, feasible=false)

    # Full 3D analysis (absolute SNR, R_AC included)
    res = analyze_coil(coil, brain, f0; n_grid=n_grid)

    # ── SNR metric (absolute, R_AC included) ──────────────────────────────────
    gm_mask = res.tissue_mask .== GrayMatter
    wm_mask = res.tissue_mask .== WhiteMatter
    brain_mask_vox = gm_mask .| wm_mask

    gm_snr_vals = res.snr_map[gm_mask]
    isempty(gm_snr_vals) && return (snr=0.0, snr_bs=0.0, uniformity=0.0,
                                     fom=0.0, fom_bs=0.0, Q=cp.Q0,
                                     R_ac=cp.R_ac, F_prox=cp.proximity_factor,
                                     feasible=true)
    n_gm = length(gm_snr_vals)
    gm_snr = sum(gm_snr_vals) / n_gm   # mean absolute SNR over GM

    # ── Pure Biot-Savart SNR (B1 geometry only, ignore R_AC) ──────────────────
    # Equivalent to asking: if all coils had the same noise, which geometry is best?
    gm_b1_vals = res.b1_map[gm_mask]
    gm_snr_bs  = sum(gm_b1_vals) / length(gm_b1_vals)  # mean B1 over GM [µT/A]

    # ── Uniformity (CV of B1 over GM+WM) ──────────────────────────────────────
    brain_b1 = res.b1_map[brain_mask_vox]
    n_b   = length(brain_b1)
    μ_b1  = sum(brain_b1) / n_b
    σ_b1  = sqrt(sum((v - μ_b1)^2 for v in brain_b1) / max(n_b - 1, 1))
    uniformity = max(0.0, 1.0 - σ_b1 / μ_b1)

    # ── Figures of merit ──────────────────────────────────────────────────────
    fom    = sqrt(gm_snr    * uniformity)   # balanced (R_AC included)
    fom_bs = sqrt(gm_snr_bs * uniformity)   # balanced (pure Biot-Savart)

    return (snr=gm_snr, snr_bs=gm_snr_bs, uniformity=uniformity,
            fom=fom, fom_bs=fom_bs, Q=cp.Q0,
            R_ac=cp.R_ac, F_prox=cp.proximity_factor, feasible=true)
end

# ── Design space ───────────────────────────────────────────────────────────────
println("Starting grid search...")
println("Brain: $(age_label(brain))")
println("f0 = $(f0/1e6) MHz")
println("Head LR: $(round(brain.head_lr_m*100,digits=1)) cm")
println("Brain SI: $(round(brain.brain_si_m*100,digits=1)) cm  →  " *
        "coil length: $(round(brain.brain_si_m*0.9*100,digits=1))–$(round(max_coil_length*100,digits=0)) cm\n")

head_r        = brain.head_lr_m / 2
clearances    = range(0.010, 0.025, length=4)
n_turns_range = 3:1:9
spacings      = range(5e-3, 20e-3, length=16)   # 5–20 mm gap between wire surfaces

total = length(clearances) * length(n_turns_range) * length(spacings)
println("Evaluating $total designs (n_grid=12)...")

results = []
count   = Ref(0)

for cl in clearances, nt in n_turns_range, sp in spacings
    r   = head_r + cl
    ins = sp / 2       # insulation = half the gap
    ev  = evaluate_solenoid(r, nt, ins; n_grid=12)
    count[] += 1
    if ev.feasible && ev.fom > 0
        push!(results, (
            clearance_mm = round(cl*1000, digits=1),
            n_turns      = nt,
            spacing_mm   = round(sp*1000, digits=1),
            radius_cm    = round(r*100,   digits=2),
            snr          = round(ev.snr,          digits=5),
            snr_bs       = round(ev.snr_bs,        digits=4),
            uniformity   = round(ev.uniformity*100, digits=1),
            fom          = round(ev.fom,            digits=5),
            fom_bs       = round(ev.fom_bs,         digits=4),
            Q            = round(ev.Q,              digits=1),
            R_ac_mΩ      = round(ev.R_ac*1000,      digits=2),
            F_prox       = round(ev.F_prox,          digits=2),
        ))
    end
end

println("Evaluated $(count[]) designs, $(length(results)) feasible.\n")

# ── Sort and extract bests ─────────────────────────────────────────────────────
sort!(results, by=x->x.fom, rev=true)
best     = results[1]

sort!(results, by=x->x.snr, rev=true)
best_snr = deepcopy(results[1])

sort!(results, by=x->x.fom_bs, rev=true)
best_bs  = deepcopy(results[1])

# Restore FOM sort for display
sort!(results, by=x->x.fom, rev=true)

# ── Print tables ───────────────────────────────────────────────────────────────
hdr = "  " * rpad("Clear",8) * rpad("N",5) * rpad("Spac",7) *
      rpad("R_AC[mΩ]",10) * rpad("F_prox",8) * rpad("Q",7) *
      rpad("SNR",9) * rpad("Unif%",7) * "FOM"
sep = "─"^75

println("── Top 10 by FOM = √(SNR × Uniformity)  [SNR includes R_AC] ──")
println(sep); println(hdr); println("  " * "─"^73)
for r in first(results, 10)
    println("  " * rpad(r.clearance_mm,8) * rpad(r.n_turns,5) * rpad(r.spacing_mm,7) *
            rpad(r.R_ac_mΩ,10) * rpad(r.F_prox,8) * rpad(r.Q,7) *
            rpad(r.snr,9) * rpad(r.uniformity,7) * string(r.fom))
end
println(sep)

sort!(results, by=x->x.snr, rev=true)
println("\n── Top 10 by SNR only  [SNR includes R_AC] ──")
println(sep); println(hdr); println("  " * "─"^73)
for r in first(results, 10)
    println("  " * rpad(r.clearance_mm,8) * rpad(r.n_turns,5) * rpad(r.spacing_mm,7) *
            rpad(r.R_ac_mΩ,10) * rpad(r.F_prox,8) * rpad(r.Q,7) *
            rpad(r.snr,9) * rpad(r.uniformity,7) * string(r.fom))
end
println(sep)

sort!(results, by=x->x.fom_bs, rev=true)
println("\n── Top 10 by FOM (pure Biot-Savart, no R_AC effect) ──")
println(sep); println(hdr); println("  " * "─"^73)
for r in first(results, 10)
    println("  " * rpad(r.clearance_mm,8) * rpad(r.n_turns,5) * rpad(r.spacing_mm,7) *
            rpad(r.R_ac_mΩ,10) * rpad(r.F_prox,8) * rpad(r.Q,7) *
            rpad(r.snr_bs,9) * rpad(r.uniformity,7) * string(r.fom_bs))
end
println(sep)

println("\n── Summary: Best by each metric ──")
println("─"^70)
println("  " * rpad("Metric",25) * rpad("N",5) * rpad("Spac",7) *
        rpad("R_AC[mΩ]",10) * rpad("Q",7) * rpad("SNR",9) * "Unif%")
println("  " * "─"^68)
for (label, b) in [("Best FOM (w/ R_AC)", best),
                    ("Best SNR (w/ R_AC)", best_snr),
                    ("Best FOM (Biot-Savart only)", best_bs)]
    println("  " * rpad(label,25) * rpad(b.n_turns,5) * rpad(b.spacing_mm,7) *
            rpad(b.R_ac_mΩ,10) * rpad(b.Q,7) * rpad(b.snr,9) * string(b.uniformity))
end
println("─"^70)

# ── Compute landscape grids ────────────────────────────────────────────────────
# Fix best_cl before computing grids
best_cl = best.clearance_mm / 1000
sp_vals = collect(spacings) * 1000
nt_vals = collect(n_turns_range)

println("\nComputing landscape grids (n_grid=10)...")
fom_grid  = zeros(length(sp_vals), length(nt_vals))
snr_grid  = zeros(length(sp_vals), length(nt_vals))
bs_grid   = zeros(length(sp_vals), length(nt_vals))

for (si, sp) in enumerate(sp_vals), (ni, nt) in enumerate(nt_vals)
    ev = evaluate_solenoid(head_r + best_cl, nt, sp/2/1000; n_grid=10)
    fom_grid[si, ni] = ev.fom
    snr_grid[si, ni] = ev.snr
    bs_grid[si,  ni] = ev.fom_bs
end

# ── Plotting helpers ───────────────────────────────────────────────────────────
function make_landscape(grid, title_str, cmap, best_sp, best_nt, star_color,
                        alt_sp=nothing, alt_nt=nothing)
    valid = filter(x -> x > 0, vec(grid))
    isempty(valid) && return Figure()
    cmin  = minimum(valid) * 0.98
    cmax  = maximum(valid) * 1.02

    fig = Figure(size=(700, 480), fontsize=13)
    ax  = Axis(fig[1,1], xlabel="Turn spacing [mm]", ylabel="N turns",
               title=title_str, titlesize=13,
               xticks=(sp_vals, string.(round.(Int, sp_vals))),
               yticks=nt_vals, xgridvisible=false, ygridvisible=false)
    hm  = heatmap!(ax, sp_vals, Float64.(nt_vals), grid,
                   colormap=cmap, colorrange=(cmin, cmax), lowclip=:black)
    Colorbar(fig[1,2], hm, width=14, ticklabelsize=11)

    # Coil length annotations
    for (si, sp) in enumerate(sp_vals), (ni, nt) in enumerate(nt_vals)
        L_cm = nt * (WIRE_D + sp/1000) * 100
        if 6.4 < L_cm <= 10.0
            val = grid[si, ni]
            tc  = val > cmin + 0.5*(cmax-cmin) ? :black : :white
            text!(ax, "$(round(L_cm,digits=1))cm",
                  position=(sp, Float64(nt)), align=(:center,:center),
                  fontsize=9, color=(tc, 0.85))
        end
    end

    # Primary star
    scatter!(ax, [Float64(best_sp)], [Float64(best_nt)],
             color=star_color, markersize=20, marker=:star5,
             strokecolor=:black, strokewidth=1)

    # Optional secondary marker (for comparison)
    if alt_sp !== nothing
        scatter!(ax, [Float64(alt_sp)], [Float64(alt_nt)],
                 color=:white, markersize=14, marker=:circle,
                 strokecolor=:black, strokewidth=1)
    end

    display(GLMakie.Screen(), fig)
    return fig
end

# ── Plot 1: FOM with R_AC ──────────────────────────────────────────────────────
make_landscape(fom_grid,
    "FOM = √(SNR × Uniformity)   [SNR uses R_AC with skin+proximity effect]",
    :viridis, best.spacing_mm, best.n_turns, :orange,
    best_bs.spacing_mm, best_bs.n_turns)

# ── Plot 2: Mean SNR with R_AC ─────────────────────────────────────────────────
make_landscape(snr_grid,
    "Mean SNR over GM   [R_AC includes skin+proximity effect]",
    :plasma, best_snr.spacing_mm, best_snr.n_turns, :white,
    best.spacing_mm, best.n_turns)

# ── Plot 3: Pure Biot-Savart FOM (no R_AC) ────────────────────────────────────
make_landscape(bs_grid,
    "FOM (pure Biot-Savart: B1 geometry only, no R_AC effect)",
    :inferno, best_bs.spacing_mm, best_bs.n_turns, :cyan,
    best.spacing_mm, best.n_turns)

# ── High-resolution analysis of best design ───────────────────────────────────
println("\nRunning high-resolution analysis of best FOM design (n_grid=20)...")
best_coil = Solenoid(radius=best.radius_cm/100,
                     n_turns=best.n_turns,
                     wire_diameter=WIRE_D,
                     insulation=best.spacing_mm/2/1000)
println(winding_check(best_coil))
println(circuit_params(best_coil, f0))
println(self_resonance_warning(best_coil, f0))

best_result = analyze_coil(best_coil, brain, f0; n_grid=20)
println(best_result)

# ── Cross-section plots ────────────────────────────────────────────────────────
mid = size(best_result.b1_map, 2) ÷ 2
xs  = best_result.grid.xs * 100
zs  = best_result.grid.zs * 100

fig4 = Figure(size=(1050, 400), fontsize=12)
ax_b = Axis(fig4[1,1], xlabel="x [cm]", ylabel="z [cm]",
            title="|B1| [µT/A]", aspect=DataAspect())
hm1 = heatmap!(ax_b, xs, zs, best_result.b1_map[:,mid,:]', colormap=:plasma)
Colorbar(fig4[1,1][1,2], hm1, label="µT/A")

ax_s = Axis(fig4[1,2], xlabel="x [cm]", ylabel="z [cm]",
            title="SAR [mW/kg]", aspect=DataAspect())
hm2 = heatmap!(ax_s, xs, zs, (sar_map_brain(best_result)[:,mid,:]*1e3)',
               colormap=:hot)
Colorbar(fig4[1,2][1,2], hm2, label="mW/kg")

ax_n = Axis(fig4[1,3], xlabel="x [cm]", ylabel="z [cm]",
            title="SNR (normalized for display)", aspect=DataAspect())
hm3 = heatmap!(ax_n, xs, zs, best_result.snr_map_norm[:,mid,:]', colormap=:viridis)
Colorbar(fig4[1,3][1,2], hm3, label="Rel. SNR")
display(GLMakie.Screen(), fig4)

# ── Axial B1 profile ──────────────────────────────────────────────────────────
L_coil = coil_length(best_coil)
zs_ax  = collect(range(-L_coil*0.7, L_coil*0.7, length=200))
segs   = coil_segments(best_coil)
B1_ax  = [norm(bfield(segs, [0.0, 0.0, z])) * 1e6 for z in zs_ax]

fig5 = Figure(size=(650, 350))
ax5  = Axis(fig5[1,1], xlabel="z [cm]", ylabel="B1 [µT/A]",
            title="Axial B1 — N=$(best.n_turns), spacing=$(best.spacing_mm)mm, r=$(best.radius_cm)cm")
lines!(ax5, zs_ax*100, B1_ax, linewidth=2, color=:royalblue)
vlines!(ax5, [-L_coil/2*100, L_coil/2*100], color=:orange,
        linestyle=:dash, label="Coil ends")
vlines!(ax5, [-brain.brain_si_m/2*100, brain.brain_si_m/2*100],
        color=:tomato, linestyle=:dot, label="Brain SI extent")
axislegend(ax5)
display(GLMakie.Screen(), fig5)

# ── 3D visualization ──────────────────────────────────────────────────────────
println("\nRendering 3D visualization...")
include(joinpath(@__DIR__, "viz_3d.jl"))
plot_coil_brain_3d(best_coil, brain)
