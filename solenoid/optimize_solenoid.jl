# Solenoid optimization for 36-week GA neonate receive coil
# Optimize: coil radius (clearance), n_turns, turn spacing
# Wire: 16 AWG copper (diameter = 1.291 mm)
#
# Geometry: solenoid axis = SI (z). The circular winding must clear the head
# along its widest in-plane axis (AP), so radius = head_AP/2 + clearance.
#
# SNR model (reciprocity principle):
#   SNR ∝ B1[µT/A] / V_noise[nV/√Hz]
#   V_noise  = sqrt(4 k_B (T_coil·R_AC + T_sample·R_sample))
#   R_AC     = R_DC × (F_skin + F_prox)       (skin effect + proximity effect)
#   R_sample = Σ σ|E|² ΔV over head tissue    (inductive E-field estimate)
#
# Two optimization targets:
#   1. Max FOM = sqrt(SNR × Uniformity)  — balanced
#   2. Max SNR only                      — maximum signal
#
# Plus a geometry-only baseline: mean GM B1 / √(wire length), i.e. the SNR a
# coil would have with a fixed loss per metre of wire and no sample noise.
# It separates field geometry from the proximity and sample-noise terms.

using NeonatalRFCoils
using LowFieldRFCoils
using BiotSavartRF
using LinearAlgebra
using GLMakie

const f0              = 5.8e6    # 136 mT Larmor
const brain           = NeonatalBrain(gestational_age_weeks=36)
const max_coil_length = 0.10     # [m] user-set maximum coil length (10 cm)
const min_coil_length = brain.brain_si_m * 0.9   # [m] cover 90% of brain SI extent
const WIRE_D          = 1.291e-3 # 16 AWG wire diameter [m]
const N_SEG_TURN      = 36       # segments per turn (L converged to <0.1%)
const MIN_CLEARANCE   = 0.008    # [m] minimum gap at the head's widest (AP) axis
const SRF_MARGIN      = 2.0      # require SRF > SRF_MARGIN × f0
const N_GRID_SEARCH   = 21       # voxels/axis; odd. R_sample is ~25% high at 12, ~5% converged at 21
const head_r          = brain.head_ap_m / 2       # widest in-plane head semi-axis

println(brain)
println()

const INFEASIBLE = (snr=0.0, snr_geo=0.0, uniformity=0.0, fom=0.0, fom_geo=0.0,
                    Q=0.0, R_ac=0.0, R_sample=0.0, eta=0.0, prox_pct=0.0,
                    srf=0.0, feasible=false)

# Proximity loss as % over skin-only loss
prox_pct(cp) = 100 * cp.proximity_factor / (cp.R_ac / cp.R_dc - cp.proximity_factor)

mean_of(v) = sum(v) / length(v)

# ── Evaluate one solenoid design ───────────────────────────────────────────────
function evaluate_solenoid(radius::Float64, n_turns::Int, insulation::Float64;
                            n_grid=N_GRID_SEARCH)
    # Gate 1: coil must physically fit over the head (widest axis = AP)
    radius < head_r + MIN_CLEARANCE && return INFEASIBLE

    coil = Solenoid(radius=radius, n_turns=n_turns, wire_diameter=WIRE_D,
                    insulation=insulation, n_seg_turn=N_SEG_TURN)

    # Gate 2: coil length must cover brain SI extent within user limit
    L = coil_length(coil)
    (L < min_coil_length || L > max_coil_length) && return INFEASIBLE

    # Gate 3: winding must be feasible
    winding_check(coil).feasible || return INFEASIBLE

    # Gate 4: SRF margin
    cp = circuit_params(coil, f0)
    cp.srf > SRF_MARGIN * f0 ||
        return (; INFEASIBLE..., Q=cp.Q0, R_ac=cp.R_ac, prox_pct=prox_pct(cp), srf=cp.srf)

    # Full 3D analysis (absolute SNR: coil + sample noise)
    res = analyze_coil(coil, brain, f0; n_grid=n_grid, verbose=false)

    gm_mask    = res.tissue_mask .== GrayMatter
    brain_mask = gm_mask .| (res.tissue_mask .== WhiteMatter)
    any(gm_mask) || return (; INFEASIBLE..., Q=cp.Q0, R_ac=cp.R_ac,
                              prox_pct=prox_pct(cp), srf=cp.srf, feasible=true)

    # ── SNR metric (absolute, coil + sample noise) ────────────────────────────
    gm_snr = mean_of(res.snr_map[gm_mask])

    # ── Geometry-only baseline: mean GM B1 / √(wire length) ───────────────────
    gm_b1   = mean_of(res.b1_map[gm_mask])                   # µT/A
    snr_geo = gm_b1 / sqrt(wire_length(coil))                # µT/A/√m

    # ── Uniformity (1 − CV of B1 over GM+WM) ──────────────────────────────────
    brain_b1   = res.b1_map[brain_mask]
    n_b        = length(brain_b1)
    μ_b1       = mean_of(brain_b1)
    σ_b1       = sqrt(sum((v - μ_b1)^2 for v in brain_b1) / max(n_b - 1, 1))
    uniformity = max(0.0, 1.0 - σ_b1 / μ_b1)

    return (snr=gm_snr, snr_geo=snr_geo, uniformity=uniformity,
            fom=sqrt(gm_snr * uniformity), fom_geo=sqrt(snr_geo * uniformity),
            Q=cp.Q0, R_ac=cp.R_ac, R_sample=res.R_sample, eta=res.noise_ratio,
            prox_pct=prox_pct(cp), srf=cp.srf, feasible=true)
end

# ── Design space ───────────────────────────────────────────────────────────────
println("Starting grid search...")
println("Brain: $(age_label(brain))")
println("f0 = $(f0/1e6) MHz")
println("Head AP: $(round(brain.head_ap_m*100,digits=1)) cm,  LR: $(round(brain.head_lr_m*100,digits=1)) cm" *
        "  →  radius = AP/2 + clearance")
println("Brain SI: $(round(brain.brain_si_m*100,digits=1)) cm  →  " *
        "coil length: $(round(min_coil_length*100,digits=1))–$(round(max_coil_length*100,digits=1)) cm\n")

clearances    = range(0.010, 0.025, length=4)
spacings      = range(5e-3, 20e-3, length=16)   # 5–20 mm gap between wire surfaces
# Upper turn count: as many turns as fit in max_coil_length at the minimum gap
const N_TURNS_MAX = floor(Int, max_coil_length / (WIRE_D + first(spacings)))
n_turns_range = 3:1:N_TURNS_MAX
println("Turns: $(first(n_turns_range))–$N_TURNS_MAX " *
        "(max that fits in $(round(max_coil_length*100, digits=1)) cm at a $(round(first(spacings)*1e3, digits=1)) mm gap)")

total = length(clearances) * length(n_turns_range) * length(spacings)
println("Evaluating $total designs (n_grid=$N_GRID_SEARCH)...")

results = NamedTuple[]
for (ci, cl) in enumerate(clearances), nt in n_turns_range, (si, sp) in enumerate(spacings)
    r   = head_r + cl
    ins = sp / 2       # insulation = half the gap (only sets the pitch)
    ev  = evaluate_solenoid(r, nt, ins)
    if ev.feasible && ev.fom > 0
        push!(results, (; ci, si, clearance=cl, n_turns=nt, spacing=sp,
                          radius=r, insulation=ins, ev...))
    end
end

println("Evaluated $total designs, $(length(results)) feasible.\n")
isempty(results) && error("No feasible designs — relax the length, clearance or SRF constraints.")

# ── Bests by each metric ───────────────────────────────────────────────────────
best_by(metric) = results[argmax(map(metric, results))]
best     = best_by(r -> r.fom)
best_snr = best_by(r -> r.snr)
best_geo = best_by(r -> r.fom_geo)

# ── Print tables ───────────────────────────────────────────────────────────────
fmt(x, d) = string(round(x, digits=d))

function print_table(title, rows; sortkey, snr=r -> r.snr, fom=r -> r.fom,
                     snr_label="SNR", nrows=10)
    hdr = "  " * rpad("Clr mm",8) * rpad("N",4) * rpad("Gap mm",8) *
          rpad("Rcoil mΩ",10) * rpad("Rsamp mΩ",10) * rpad("η%",6) *
          rpad("Prox%",7) * rpad("Q",7) * rpad(snr_label,11) * rpad("Unif%",7) * "FOM"
    sep = "─"^(length(hdr) + 4)
    println("\n── $title ──")
    println(sep); println(hdr); println(sep)
    for r in first(sort(rows, by=sortkey, rev=true), nrows)
        println("  " * rpad(fmt(r.clearance*1e3,1),8) * rpad(r.n_turns,4) *
                rpad(fmt(r.spacing*1e3,1),8) * rpad(fmt(r.R_ac*1e3,1),10) *
                rpad(fmt(r.R_sample*1e3,1),10) * rpad(fmt(100r.eta,0),6) *
                rpad(fmt(r.prox_pct,1),7) * rpad(fmt(r.Q,0),7) *
                rpad(fmt(snr(r),4),11) * rpad(fmt(100r.uniformity,1),7) * fmt(fom(r),4))
    end
    println(sep)
end

print_table("Top 10 by FOM = √(SNR × Uniformity)  [coil + sample noise]", results;
            sortkey=r -> r.fom)
print_table("Top 10 by SNR only  [coil + sample noise]", results;
            sortkey=r -> r.snr)
print_table("Top 10 by geometry-only FOM  [B1/√(wire length), no proximity/sample noise]",
            results; sortkey=r -> r.fom_geo, snr=r -> r.snr_geo, fom=r -> r.fom_geo,
            snr_label="B1/√ℓ")

println("\n── Summary: Best by each metric ──")
println("─"^84)
println("  " * rpad("Metric",28) * rpad("Clr mm",8) * rpad("N",4) * rpad("Gap mm",8) *
        rpad("Rcoil mΩ",10) * rpad("Rsamp mΩ",10) * rpad("Q",6) * "Unif%")
println("  " * "─"^82)
for (label, b) in [("Best FOM", best), ("Best SNR", best_snr),
                   ("Best geometry-only FOM", best_geo)]
    println("  " * rpad(label,28) * rpad(fmt(b.clearance*1e3,1),8) * rpad(b.n_turns,4) *
            rpad(fmt(b.spacing*1e3,1),8) * rpad(fmt(b.R_ac*1e3,1),10) *
            rpad(fmt(b.R_sample*1e3,1),10) * rpad(fmt(b.Q,0),6) * fmt(100b.uniformity,1))
end
println("─"^84)

# ── Landscapes (from the grid-search results — no re-evaluation) ──────────────
sp_vals = collect(spacings) .* 1000      # mm
nt_vals = collect(n_turns_range)

# Metric over (spacing, n_turns) at one clearance; 0 = infeasible
function landscape_grid(metric, ci)
    g = zeros(length(sp_vals), length(nt_vals))
    for r in results
        r.ci == ci || continue
        g[r.si, findfirst(==(r.n_turns), nt_vals)] = metric(r)
    end
    return g
end

# ── Plotting helpers ───────────────────────────────────────────────────────────
# Each landscape is a slice at the clearance of its starred design. The
# secondary marker is drawn only if that design lies in the same slice.
function make_landscape(metric, title_str, cmap, star, star_color; alt=nothing)
    grid  = landscape_grid(metric, star.ci)
    valid = filter(>(0), vec(grid))
    isempty(valid) && return Figure()
    cmin  = minimum(valid) * 0.98
    cmax  = maximum(valid) * 1.02

    fig = Figure(size=(700, 480), fontsize=13)
    ax  = Axis(fig[1,1], xlabel="Turn spacing (gap) [mm]", ylabel="N turns",
               title="$title_str\nclearance = $(fmt(star.clearance*1e3,1)) mm " *
                     "(radius $(fmt(star.radius*100,2)) cm)", titlesize=13,
               xticks=(sp_vals, string.(round.(Int, sp_vals))),
               yticks=nt_vals, xgridvisible=false, ygridvisible=false)
    hm  = heatmap!(ax, sp_vals, Float64.(nt_vals), grid,
                   colormap=cmap, colorrange=(cmin, cmax), lowclip=:black)
    Colorbar(fig[1,2], hm, width=14, ticklabelsize=11)

    # Coil length annotations on feasible cells
    for (si, sp) in enumerate(sp_vals), (ni, nt) in enumerate(nt_vals)
        val = grid[si, ni]
        val > 0 || continue
        L_cm = nt * (WIRE_D + sp/1000) * 100
        tc   = val > cmin + 0.5*(cmax-cmin) ? :black : :white
        text!(ax, "$(round(L_cm,digits=1))cm",
              position=(sp, Float64(nt)), align=(:center,:center),
              fontsize=9, color=(tc, 0.85))
    end

    # Primary star
    scatter!(ax, [star.spacing*1000], [Float64(star.n_turns)],
             color=star_color, markersize=20, marker=:star5,
             strokecolor=:black, strokewidth=1)

    # Optional secondary marker (for comparison), only if it is a different
    # design in the same slice
    if alt !== nothing && alt.ci == star.ci && alt != star
        scatter!(ax, [alt.spacing*1000], [Float64(alt.n_turns)],
                 color=:white, markersize=14, marker=:circle,
                 strokecolor=:black, strokewidth=1)
    end

    display(GLMakie.Screen(), fig)
    return fig
end

# ── Plot 1: FOM ────────────────────────────────────────────────────────────────
make_landscape(r -> r.fom,
    "FOM = √(SNR × Uniformity)   [coil (skin+proximity) + sample noise]",
    :viridis, best, :orange; alt=best_geo)

# ── Plot 2: Mean SNR ───────────────────────────────────────────────────────────
make_landscape(r -> r.snr,
    "Mean SNR over GM   [coil (skin+proximity) + sample noise]",
    :plasma, best_snr, :white; alt=best)

# ── Plot 3: Geometry-only FOM ──────────────────────────────────────────────────
make_landscape(r -> r.fom_geo,
    "Geometry-only FOM   [B1/√(wire length): no proximity or sample noise]",
    :inferno, best_geo, :cyan; alt=best)

# ── SNR vs number of turns at fixed length (where head noise flattens it) ─────
# Coil length is fixed at max_coil_length and the radius at the best design's;
# the gap shrinks as turns are added. The "head-noise limit" is the SNR with
# zero coil noise: signal and head-noise voltage both scale with N, so it does
# not depend on N, and SNR / limit = √(head share of noise power).
const K_B           = 1.380649e-23
const T_COIL        = 290.0   # [K] matches analyze_coil defaults
const T_SAMPLE      = 310.0   # [K]
const GAP_MIN_SWEEP = 1e-3    # [m] sweep down to a 1 mm gap

noise_density(R_coil, R_samp) = sqrt(4K_B * (T_COIL*R_coil + T_SAMPLE*R_samp)) * 1e9  # nV/√Hz

function turns_sweep(radius; L=max_coil_length)
    Ns = ceil(Int, L / (WIRE_D + last(spacings))):floor(Int, L / (WIRE_D + GAP_MIN_SWEEP))
    map(Ns) do N
        gap  = L / N - WIRE_D
        coil = Solenoid(radius=radius, n_turns=N, wire_diameter=WIRE_D,
                        insulation=gap/2, n_seg_turn=N_SEG_TURN)
        res  = analyze_coil(coil, brain, f0; n_grid=N_GRID_SEARCH, verbose=false)
        cp   = res.circuit
        gm   = res.tissue_mask .== GrayMatter
        b1   = mean_of(res.b1_map[gm])
        R_skin = cp.R_ac - cp.R_dc * cp.proximity_factor
        (N=N, gap=gap,
         snr        = b1 / noise_density(cp.R_ac,  res.R_sample),
         snr_noprox = b1 / noise_density(R_skin,   res.R_sample),
         limit      = b1 / noise_density(0.0,      res.R_sample),
         R_skin=R_skin, R_ac=cp.R_ac, R_sample=res.R_sample)
    end
end

println("\nSweeping turn count at L = $(round(max_coil_length*100,digits=1)) cm, " *
        "radius = $(fmt(best.radius*100,2)) cm...")
sweep  = turns_sweep(best.radius)
Ns     = [s.N for s in sweep]
frac   = [100 * s.snr / s.limit for s in sweep]
frac0  = [100 * s.snr_noprox / s.limit for s in sweep]
gain   = 100 .* ([s.snr for s in sweep[2:end]] ./ [s.snr for s in sweep[1:end-1]] .- 1)
# Head noise = coil noise (skin only): first N where T_s·R_s ≥ T_c·R_skin
i0     = something(findfirst(s -> T_SAMPLE*s.R_sample >= T_COIL*s.R_skin, sweep), length(sweep))
N0     = Ns[i0]
# Proximity model needs pitch ≳ 2d; beyond this N it is optimistic
N_valid = floor(Int, max_coil_length / (2WIRE_D))

println("  " * rpad("N",4) * rpad("Gap mm",8) * rpad("% of limit",12) * rpad("no-prox %",11) * "gain/turn %")
for (i, s) in enumerate(sweep)
    (i == 1 || s.N % 3 == 0 || s.N == N0) || continue
    println("  " * rpad(s.N,4) * rpad(fmt(s.gap*1e3,1),8) * rpad(fmt(frac[i],1),12) *
            rpad(fmt(frac0[i],1),11) * (i > 1 ? fmt(gain[i-1],2) : "—"))
end
println("  Head noise = coil noise at N ≈ $N0 (gap $(fmt(sweep[i0].gap*1e3,1)) mm)")

tickN  = filter(n -> n % 3 == 0, Ns)
ticklb = ["$(n)\n$(fmt(max_coil_length/n*1e3 - WIRE_D*1e3, 1))" for n in tickN]

fig6 = Figure(size=(820, 640), fontsize=13)
ax_f = Axis(fig6[1,1], ylabel="Mean GM SNR\n[% of head-noise limit]",
            title="SNR vs turns at fixed length $(round(max_coil_length*100,digits=1)) cm, " *
                  "r = $(fmt(best.radius*100,2)) cm, wire $(fmt(WIRE_D*1e3,3)) mm",
            xticks=(tickN, ticklb))
vspan!(ax_f, N_valid + 0.5, last(Ns) + 0.5, color=(:gray, 0.15),
       label="pitch < 2d: proximity model optimistic")
lines!(ax_f, Ns, frac0, color=:gray40, linestyle=:dash, linewidth=2,
       label="Head noise only (no proximity loss)")
lines!(ax_f, Ns, frac, color=:royalblue, linewidth=2.5,
       label="Full model (skin + proximity + head noise)")
vlines!(ax_f, [N0], color=:tomato, linestyle=:dot, linewidth=2,
        label="Head noise = coil noise (N = $N0)")
axislegend(ax_f, position=:rb, framevisible=false, labelsize=11)

ax_g = Axis(fig6[2,1], xlabel="Turns N  /  gap [mm]",
            ylabel="SNR gain per\nadded turn [%]", xticks=(tickN, ticklb))
vspan!(ax_g, N_valid + 0.5, last(Ns) + 0.5, color=(:gray, 0.15))
barplot!(ax_g, Ns[2:end], gain, color=:royalblue)
vlines!(ax_g, [N0], color=:tomato, linestyle=:dot, linewidth=2)
linkxaxes!(ax_f, ax_g)
rowsize!(fig6.layout, 1, Relative(0.62))
display(GLMakie.Screen(), fig6)

# ── High-resolution analysis of best design ───────────────────────────────────
const N_GRID_HR = 21   # odd, so a voxel plane lies exactly on y = 0
println("\nRunning high-resolution analysis of best FOM design (n_grid=$N_GRID_HR)...")
best_coil = Solenoid(radius=best.radius,
                     n_turns=best.n_turns,
                     wire_diameter=WIRE_D,
                     insulation=best.insulation,
                     n_seg_turn=N_SEG_TURN)
println(winding_check(best_coil))
println(circuit_params(best_coil, f0))
println(self_resonance_warning(best_coil, f0))

best_result = analyze_coil(best_coil, brain, f0; n_grid=N_GRID_HR)
println(best_result)

# ── Cross-section plots (mid-sagittal plane: x = AP, z = SI, y = 0) ───────────
# Makie's heatmap(x, y, M) expects size(M) == (length(x), length(y)), so the
# (x, z) slice is passed as-is — no transpose.
mid = argmin(abs.(best_result.grid.ys))
xs  = best_result.grid.xs * 100
zs  = best_result.grid.zs * 100

fig4 = Figure(size=(1050, 400), fontsize=12)
ax_b = Axis(fig4[1,1], xlabel="x (AP) [cm]", ylabel="z (SI) [cm]",
            title="|B1| [µT/A]", aspect=DataAspect())
hm1 = heatmap!(ax_b, xs, zs, best_result.b1_map[:,mid,:], colormap=:plasma)
Colorbar(fig4[1,1][1,2], hm1, label="µT/A")

ax_s = Axis(fig4[1,2], xlabel="x (AP) [cm]", ylabel="z (SI) [cm]",
            title="SAR [mW/kg per A²]", aspect=DataAspect())
hm2 = heatmap!(ax_s, xs, zs, sar_map_brain(best_result)[:,mid,:] * 1e3,
               colormap=:hot)
Colorbar(fig4[1,2][1,2], hm2, label="mW/kg/A²")

ax_n = Axis(fig4[1,3], xlabel="x (AP) [cm]", ylabel="z (SI) [cm]",
            title="SNR (normalized for display)", aspect=DataAspect())
hm3 = heatmap!(ax_n, xs, zs, best_result.snr_map_norm[:,mid,:], colormap=:viridis)
Colorbar(fig4[1,3][1,2], hm3, label="Rel. SNR")
display(GLMakie.Screen(), fig4)

# ── Axial B1 profile ──────────────────────────────────────────────────────────
L_coil = coil_length(best_coil)
zs_ax  = collect(range(-L_coil*0.7, L_coil*0.7, length=200))
segs   = coil_segments(best_coil)
B1_ax  = [norm(bfield(segs, [0.0, 0.0, z])) * 1e6 for z in zs_ax]

fig5 = Figure(size=(650, 350))
ax5  = Axis(fig5[1,1], xlabel="z [cm]", ylabel="B1 [µT/A]",
            title="Axial B1 — N=$(best.n_turns), gap=$(fmt(best.spacing*1e3,1))mm, " *
                  "r=$(fmt(best.radius*100,2))cm")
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
