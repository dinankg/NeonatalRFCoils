# Solenoid TRANSMIT coil optimization — 24.4 cm diameter, ≤ 60 cm long,
# 20 cm diameter spherical FOV, 5.8 MHz (136 mT).
#
# Goal: maximise SNR (equivalently transmit efficiency B1+/√P) subject to a
# B1 uniformity spec over the FOV sphere, and show the trade-off between them.
#
# Design variables (fixed diameter):
#   L  winding length (centreline extent; L + wire diameter ≤ 60 cm)
#   N  number of turns
#   α  pitch grading: turns packed closer at the ends (see graded_solenoid.jl);
#      α = 0 is a uniform-pitch solenoid
#   d  conductor diameter (from WIRES)
#
# Uniformity: B1 over the 20 cm sphere, where B1 is the field component
# perpendicular to B0 (B0 along x, the coil axis along z). The sphere's equator
# is only 22 mm from the winding, so the ripple from discrete turns, not the
# end fall-off, usually sets the peak-to-peak spread. Both are reported:
#   p2p = (max − min) / mean      — the spec (flip-angle range over the FOV)
#   CV  = volume-weighted std / mean
#
# SNR model (reciprocity; same units as analyze_coil):
#   SNR      = mean B1 over FOV [µT/A] / √(4k_B (T_coil·R_coil + T_sample·R_sample)) [nV/√Hz]
#   R_coil   = R_AC (skin + proximity) + R_cap
#   R_cap    = ωL / Q_cap              total loss of the distributed capacitors
#   R_sample = Σ σ|ωA|² ΔV over the 36-week neonatal head at the coil centre
# Transmit efficiency η = B1+/√P = B1/√(2·R_total) for a linear coil (B1+ = B1/2,
# P = I²R/2). It ranks designs the same way as SNR.
#
# Distributed capacitors: a coil this size cannot be tuned as one lumped
# inductor: its unbroken winding self-resonates below 2·f0 once N ≳ 12. Each
# design is split into K sections by series capacitors, with K the smallest
# number for which every section (inductance L/K, Medhurst self-capacitance of
# a coil of length L/K) self-resonates above SRF_MARGIN·f0 and holds at most
# λ/20 of wire, with at most one capacitor per turn. This section-SRF test is a
# lumped heuristic, not a full-wave result. K is capped at MAX_CAPS and N at
# MAX_TURNS so the coil stays buildable.
#
# Not modelled: the neonate's body (only the head loads the coil), the
# capacitive E-field from the winding voltage, solder joints, the RF shield.

using NeonatalRFCoils
using LowFieldRFCoils
using BiotSavartRF
using LinearAlgebra
using StaticArrays

# HEADLESS=1 → CairoMakie, figures saved to FIG_DIR instead of opened in windows
const HEADLESS = get(ENV, "HEADLESS", "0") == "1"
if HEADLESS
    using CairoMakie
else
    using GLMakie
end

include(joinpath(@__DIR__, "graded_solenoid.jl"))

# ── Specification ──────────────────────────────────────────────────────────────
const f0          = 5.8e6               # 136 mT Larmor
const COIL_RADIUS = 0.244 / 2           # [m] winding centreline radius (244 mm diameter)
const MAX_LENGTH  = 0.60                # [m] outside length, wire included
const FOV_RADIUS  = 0.10                # [m] 20 cm diameter sphere
const B0_DIR      = SVector(1.0, 0.0, 0.0)  # static field, ⟂ coil axis (z)
const P2P_TARGET  = 0.10                # B1 spec over FOV: (max−min)/mean ≤ 10% (±5%)
const SNR_TOL     = 0.02                # among designs within 2% of the best SNR, pick the
                                        # fewest capacitors, then the most uniformity margin
                                        # (lowest p2p), then the fewest turns
const brain       = NeonatalBrain(gestational_age_weeks=36)   # load at the coil centre

const WIRES = [(name="16 AWG", d=1.291e-3),
               (name="14 AWG", d=1.628e-3)]      # 14 AWG is the largest practical gauge

# ── Practical constraints ──────────────────────────────────────────────────────
const MAX_TURNS   = 30      # buildable turn count
const MAX_CAPS    = 7       # series capacitors in total, the feed-point one included
                            # (K = 1: only the feed capacitor, no breaks in the winding)
const MIN_GAP_D   = 1.0     # gap between wires ≥ 1 wire diameter (proximity model needs pitch ≥ 2d)
const MIN_GAP     = 2e-3    # [m] and ≥ 2 mm
const SRF_MARGIN  = 2.0     # each capacitor section must self-resonate above 2·f0
const MAX_SECTION_WIRE = 299_792_458 / f0 / 20    # [m] λ/20 of wire per section (2.6 m)
const Q_CAP       = 10_000.0    # tuning-capacitor Q (high-Q porcelain); Inf ignores their loss

# ── Model resolution / reference values ───────────────────────────────────────
const N_SEG_TURN  = 36
const N_GRID_LOAD = 21          # head voxels/axis for R_sample (as in optimize_solenoid.jl)
const FOV_STEP_SEARCH = 4e-3    # [m] FOV sampling during the search
const FOV_STEP_FINAL  = 2e-3    # [m] and for the final design
const T_COIL      = 290.0       # [K]
const T_SAMPLE    = 310.0       # [K]
const K_B         = 1.380649e-23
const GAMMA_BAR   = 42.577478e6 # [Hz/T]
const TAU_90      = 1e-3        # [s] reference hard 90° pulse for the power figures
const ω0          = 2π * f0

# ── Search space ───────────────────────────────────────────────────────────────
const D_MAX   = maximum(w.d for w in WIRES)
const LENGTHS = [collect(0.20:0.025:0.575); MAX_LENGTH - D_MAX]
const ALPHAS  = 0.0:0.1:0.8
const N_TURNS = 4:MAX_TURNS     # scan stops early once no wire is feasible

# ── FOV sampling: half-planes through the axis, weighted by ρ (volume) ────────
function fov_points(h; n_az=8)
    pts = SVector{3,Float64}[]
    wts = Float64[]
    for φ in range(0, π, length=n_az + 1)[1:end-1], ρ in 0:h:FOV_RADIUS, z in -FOV_RADIUS:h:FOV_RADIUS
        ρ^2 + z^2 <= FOV_RADIUS^2 + 1e-12 || continue
        push!(pts, SVector(ρ * cos(φ), ρ * sin(φ), z))
        push!(wts, max(ρ, h / 4))       # ρ = 0 column gets a small nonzero weight
    end
    return pts, wts ./ sum(wts)
end

b1_eff(B) = norm(B - dot(B, B0_DIR) * B0_DIR) * 1e6      # µT/A, component ⟂ B0

function fov_stats(segs, pts, wts)
    b  = [b1_eff(bfield(segs, p)) for p in pts]
    μ  = sum(wts .* b)
    cv = sqrt(sum(wts .* (b .- μ) .^ 2)) / μ
    return (mean=μ, cv=cv, p2p=(maximum(b) - minimum(b)) / μ)
end

# ── Head load: voxel positions, σ·ΔV and mass (same grid as analyze_coil) ─────
const LOAD = let
    lim  = (brain.head_ap_m, brain.head_lr_m, brain.head_si_m) ./ 2 .* 1.05
    grid = BiotSavartRF.make_grid_3d((-lim[1], lim[1]), (-lim[2], lim[2]), (-lim[3], lim[3]),
                                     n=N_GRID_LOAD)
    tm   = tissue_mask(brain, grid)
    tp   = tissue_properties(brain, f0)
    dV   = (grid.xs[2] - grid.xs[1]) * (grid.ys[2] - grid.ys[1]) * (grid.zs[2] - grid.zs[1])
    idx  = [I for I in CartesianIndices(tm) if tm[I] != NeonatalRFCoils.Background]
    (pts  = [SVector(grid.xs[I[1]], grid.ys[I[2]], grid.zs[I[3]]) for I in idx],
     σdV  = [tp[tm[I]].conductivity * dV for I in idx],
     mass = 1050.0 * dV * length(idx))
end

# R_sample [Ω] = Σ σ |ωA|² ΔV over the head, per A² (as in analyze_coil)
r_sample(segs) = sum(σdV * (ω0 * norm(vector_potential(segs, p)))^2
                     for (p, σdV) in zip(LOAD.pts, LOAD.σdV))

# ── Distributed capacitors ─────────────────────────────────────────────────────
medhurst(D, ℓ) = D * 100 * (0.1126 * ℓ / D + 0.08 + 0.27 / sqrt(ℓ / D)) * 1e-12   # [F]

# Smallest number of sections K (= series capacitors; 1 = no internal breaks)
# that meets the section-SRF and section-wire-length limits; 0 if none with
# K ≤ min(N, kmax) does.
function sections_needed(c::GradedSolenoid, L_ind; kmax=MAX_CAPS)
    wl = wire_length(c)
    for K in 1:min(c.n_turns, kmax)
        wl / K <= MAX_SECTION_WIRE || continue
        srf_k = 1 / (2π * sqrt(L_ind / K * medhurst(2c.radius, c.length / K)))
        srf_k >= SRF_MARGIN * f0 && return K, srf_k
    end
    return 0, 0.0
end

# ── Evaluate one geometry (L, N, α) for every wire that fits ──────────────────
const FOV_SEARCH = fov_points(FOV_STEP_SEARCH)

function evaluate(L, N, α; fov=FOV_SEARCH, wires=WIRES, kmax=MAX_CAPS)
    cands = []
    for w in wires
        L + w.d <= MAX_LENGTH + 1e-9 || continue
        c = GradedSolenoid(radius=COIL_RADIUS, n_turns=N, length=L, alpha=α,
                           wire_diameter=w.d, n_seg_turn=N_SEG_TURN)
        min_gap(c) >= max(MIN_GAP_D * w.d, MIN_GAP) || continue
        cp = circuit_params(c, f0)
        K, srf_k = sections_needed(c, cp.L; kmax=kmax)
        K == 0 && continue
        push!(cands, (; w, c, cp, K, srf_k))
    end
    isempty(cands) && return NamedTuple[]

    # Field quantities depend only on the centreline, not on the wire
    segs = coil_segments(first(cands).c)
    fs   = fov_stats(segs, fov...)
    R_s  = r_sample(segs)

    map(cands) do (; w, c, cp, K, srf_k)
        R_cap  = ω0 * cp.L / Q_CAP
        R_coil = cp.R_ac + R_cap
        R_tot  = R_coil + R_s
        V_n    = sqrt(4K_B * (T_COIL * R_coil + T_SAMPLE * R_s)) * 1e9     # nV/√Hz
        η_tx   = fs.mean / sqrt(2R_tot)                                    # µT/√W (B1+)
        B1p_90 = 1e6 / (4GAMMA_BAR * TAU_90)                               # µT
        P90    = (B1p_90 / η_tx)^2                                         # W
        I_pk   = sqrt(2P90 / R_tot)                                        # A
        F_skin = cp.R_ac / cp.R_dc - cp.proximity_factor
        (L=L, N=N, alpha=α, wire=w.name, d=w.d, K=K, srf_sec=srf_k, srf=cp.srf,
         L_ind=cp.L, R_ac=cp.R_ac, R_cap=R_cap, R_s=R_s, R_tot=R_tot,
         prox_pct=100cp.proximity_factor / F_skin,
         b1=fs.mean, cv=fs.cv, p2p=fs.p2p,
         snr=fs.mean / V_n, eta=η_tx, sample_share=T_SAMPLE * R_s / (T_COIL * R_coil + T_SAMPLE * R_s),
         Q0=ω0 * cp.L / R_coil, QL=ω0 * cp.L / R_tot,
         P90=P90, I_pk=I_pk, V_coil=ω0 * cp.L * I_pk, V_cap=ω0 * cp.L * I_pk / K,
         C_cap=K * cp.C_tune, sar_pulse=0.5I_pk^2 * R_s / LOAD.mass,
         wire_len=wire_length(c), min_pitch=min_pitch(c), max_pitch=max_pitch(c))
    end
end

# ── Grid search (threaded over (L, α); N scanned upward until infeasible) ─────
println(brain)
println("\nTransmit solenoid: diameter $(COIL_RADIUS*200) cm, length ≤ $(MAX_LENGTH*100) cm, " *
        "FOV sphere Ø$(FOV_RADIUS*200) cm, f0 = $(f0/1e6) MHz, B0 ∥ $(B0_DIR)")
println("Spec: B1 peak-to-peak over FOV ≤ $(round(100P2P_TARGET, digits=1))%")
println("Wires: ", join(["$(w.name) ($(round(w.d*1e3, digits=2)) mm)" for w in WIRES], ", "))
println("Lengths $(round.(100 .* LENGTHS, digits=1)) cm, α ∈ $(collect(ALPHAS)), " *
        "N from $(first(N_TURNS)); $(Threads.nthreads()) thread(s)")

tasks   = [(L, α) for L in LENGTHS for α in ALPHAS]
per_tsk = [NamedTuple[] for _ in tasks]
t_search = @elapsed Threads.@threads for i in eachindex(tasks)
    L, α = tasks[i]
    for N in N_TURNS
        rows = evaluate(L, N, α)
        isempty(rows) && break        # gap and section limits only tighten with N
        append!(per_tsk[i], rows)
    end
end
results = reduce(vcat, per_tsk)
println("Evaluated $(length(results)) feasible (geometry, wire) designs in $(round(t_search, digits=1)) s.")
isempty(results) && error("No feasible designs — relax MIN_GAP_D, SRF_MARGIN or MAX_SECTION_WIRE.")

# ── Selection ──────────────────────────────────────────────────────────────────
meets(r, tgt=P2P_TARGET) = r.p2p <= tgt
best_snr_where(pred) = (rs = filter(pred, results); isempty(rs) ? nothing : rs[argmax([r.snr for r in rs])])

best_max     = best_snr_where(meets)
best_max === nothing && error("No design meets p2p ≤ $(100P2P_TARGET)%. " *
    "Best achieved: $(round(100minimum(r.p2p for r in results), digits=1))%. Relax P2P_TARGET.")
# Recommended: within SNR_TOL of the best, fewest capacitors, then the most margin
# below the spec (lowest p2p; designs at the limit leave nothing for winding errors),
# then the fewest turns
best = first(sort(filter(r -> meets(r) && r.snr >= (1 - SNR_TOL) * best_max.snr, results),
                  by=r -> (r.K, r.p2p, r.N, -r.snr)))
best_uniform = best_snr_where(r -> meets(r) && r.alpha == 0)
best_nocaps  = best_snr_where(r -> meets(r) && r.K == 1)

# Pareto front (lower p2p, higher SNR), optionally per wire
function pareto(rs)
    front = NamedTuple[]
    for r in sort(rs, by=r -> r.p2p)
        (isempty(front) || r.snr > last(front).snr) && push!(front, r)
    end
    front
end

# ── Tables ─────────────────────────────────────────────────────────────────────
fmt(x, d=1) = d == 0 ? string(round(Int, x)) : string(round(x, digits=d))
const HDR = rpad("L cm",7) * rpad("N",4) * rpad("α",5) * rpad("Wire",9) * rpad("K",4) *
            rpad("p2p%",7) * rpad("CV%",7) * rpad("B1 µT/A",9) * rpad("SNR",8) *
            rpad("η µT/√W",9) * rpad("P90 mW",8) * rpad("Rac mΩ",8) * rpad("Rcap mΩ",9) *
            rpad("Rs mΩ",7) * "Q0"
row(r) = rpad(fmt(100r.L),7) * rpad(r.N,4) * rpad(fmt(r.alpha),5) * rpad(r.wire,9) *
         rpad(r.K,4) * rpad(fmt(100r.p2p),7) * rpad(fmt(100r.cv, 2),7) * rpad(fmt(r.b1, 2),9) *
         rpad(fmt(r.snr, 1),8) * rpad(fmt(r.eta, 3),9) * rpad(fmt(1e3r.P90, 0),8) *
         rpad(fmt(1e3r.R_ac, 0),8) * rpad(fmt(1e3r.R_cap, 0),9) * rpad(fmt(1e3r.R_s, 0),7) *
         fmt(r.Q0, 0)

function print_table(title, rows)
    sep = "─"^(length(HDR) + 4)
    println("\n── $title ──"); println(sep); println("  " * HDR); println(sep)
    foreach(r -> println("  " * row(r)), rows)
    println(sep)
end

trade = NamedTuple[]
for tgt in (0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
    b = best_snr_where(r -> meets(r, tgt))
    b === nothing || push!(trade, b)
end
print_table("Best SNR at each uniformity spec (p2p ≤ 3, 5, 7.5, 10, 15, 20, 30%)", trade)
print_table("Top 10 by SNR meeting p2p ≤ $(fmt(100P2P_TARGET))%",
            first(sort(filter(meets, results), by=r -> r.snr, rev=true), 10))

println("\n── Comparison at p2p ≤ $(fmt(100P2P_TARGET))% ──")
for (label, b) in [("Recommended (most margin within $(fmt(100SNR_TOL, 0))%)", best),
                   ("Highest SNR", best_max),
                   ("Best uniform pitch (α = 0)", best_uniform),
                   ("Best without internal capacitors (K = 1)", best_nocaps)]
    println("  " * rpad(label, 44) * (b === nothing ? "none meets the spec" :
        "L=$(fmt(100b.L)) cm  N=$(b.N)  α=$(b.alpha)  $(b.wire)  K=$(b.K)  " *
        "p2p=$(fmt(100b.p2p))%  SNR=$(fmt(b.snr, 1))  ($(fmt(100b.snr/best_max.snr, 1))% of highest)"))
end

# ── Final design: fine FOV check and build sheet ──────────────────────────────
best_coil = GradedSolenoid(radius=COIL_RADIUS, n_turns=best.N, length=best.L, alpha=best.alpha,
                           wire_diameter=best.d, n_seg_turn=N_SEG_TURN)
fine = fov_stats(coil_segments(best_coil), fov_points(FOV_STEP_FINAL; n_az=16)...)
tz   = turn_z(best_coil)
# Equal sections of wire: break k sits k·N/K turns from the start. These are
# generally not whole turns, so the breaks fall at different angles around the
# coil. Rounding them to turn starts would make some sections a whole turn longer,
# over MAX_SECTION_WIRE and with a larger share of the coil voltage.
breaks = [k * best.N / best.K for k in 1:best.K-1]      # turns from the start
break_where(v) = (t = floor(Int, v + 1e-9); a = round(Int, 360 * (v - t));
                  a == 360 ? "turn $(t + 2) at 0°" : "turn $(t + 1) at $(a)°")

println("\n── Recommended design ──")
println("  Winding:        N = $(best.N) turns, L = $(fmt(100best.L)) cm (outside $(fmt(100(best.L+best.d))) cm), " *
        "Ø $(COIL_RADIUS*200) cm, $(best.wire)")
println("  Grading:        α = $(best.alpha): pitch $(fmt(1e3best.min_pitch)) mm at the ends → " *
        "$(fmt(1e3best.max_pitch)) mm at the centre")
println("  Wire length:    $(fmt(best.wire_len, 2)) m")
println("  FOV B1:         mean $(fmt(fine.mean, 2)) µT/A, p2p $(fmt(100fine.p2p, 2))%, CV $(fmt(100fine.cv, 2))%  " *
        "(fine sampling; search grid gave p2p $(fmt(100best.p2p, 2))%)")
println("  Inductance:     $(fmt(1e6best.L_ind, 2)) µH, unbroken-winding SRF $(fmt(best.srf/1e6, 2)) MHz")
println("  Capacitors:     K = $(best.K) in series, $(fmt(best.C_cap, 1)) pF each " *
        "(section SRF $(fmt(best.srf_sec/1e6, 1)) MHz)" *
        (best.K > 1 ? "\n                  breaks every $(fmt(best.N / best.K, 2)) turns " *
                      "($(fmt(best.wire_len / best.K, 2)) m of wire): " *
                      join(break_where.(breaks), ", ") : ""))
println("  Resistance:     R_AC $(fmt(1e3best.R_ac, 0)) mΩ (proximity +$(fmt(best.prox_pct, 0))%), " *
        "R_cap $(fmt(1e3best.R_cap, 0)) mΩ, R_sample $(fmt(1e3best.R_s, 0)) mΩ")
println("  Q:              unloaded $(fmt(best.Q0, 0)), loaded $(fmt(best.QL, 0)); " *
        "sample share of noise $(fmt(100best.sample_share, 0))%")
println("  SNR:            $(fmt(best.snr, 3)) (µT/A per nV/√Hz, mean over FOV)")
println("  Tx efficiency:  $(fmt(best.eta, 3)) µT/√W (B1+, linear drive)")
println("  $(Int(TAU_90*1e3)) ms hard 90°:  B1+ = $(fmt(1e6/(4GAMMA_BAR*TAU_90), 2)) µT → " *
        "$(fmt(1e3best.P90, 0)) mW peak, I = $(fmt(best.I_pk, 2)) A, " *
        "coil voltage $(fmt(best.V_coil, 0)) V, $(fmt(best.V_cap, 0)) V per capacitor")
println("  Head SAR:       $(fmt(1e3best.sar_pulse, 3)) mW/kg during the pulse (× duty cycle for average)")
println("  Turn starts (θ = 0, x = R, y = 0), z from coil centre [mm]:")
for chunk in Iterators.partition(eachindex(tz), 10)
    println("    " * join([lpad(fmt(1e3tz[i]), 8) for i in chunk]))
end

# ── Optional export: winding path and capacitor positions (SAVE_WINDING=1) ─────
# Coordinates in mm, origin at the coil centre, z along the coil axis, x along B0,
# on the wire centreline (radius COIL_RADIUS). The winding starts at θ = 0
# (x = R, y = 0, z = −L/2) and turns counter-clockwise seen from +z. Capacitor
# breaks sit at equal wire length, so at different angles around the coil.
const SAVE_WINDING = get(ENV, "SAVE_WINDING", "0") == "1"
const BUILD_DIR    = get(ENV, "BUILD_DIR", joinpath(@__DIR__, "build"))
const WINDING_PTS_PER_TURN = 360        # 1° steps along the helix

SAVE_WINDING && let
    mkpath(BUILD_DIR)
    tag = "tx_N$(best.N)_L$(fmt(100best.L))cm_a$(best.alpha)_K$(best.K)"
    # v = turns wound from the start (0…N); section k runs between breaks k−1 and k
    section(v) = min(count(b -> b <= v + 1e-9, breaks) + 1, best.K)
    helix(v) = helix_point(best_coil, v)
    mm(p)    = round.(1e3 .* p, digits=3) .+ 0.0     # + 0.0 turns −0.0 into 0.0
    deg(v)   = round(mod(360v, 360), digits=2) + 0.0
    vs   = (0:best.N*WINDING_PTS_PER_TURN) ./ WINDING_PTS_PER_TURN
    pts  = helix.(vs)
    slen = [0.0; cumsum(norm.(diff(pts)))]           # wire length from the start [m]
    # wire length to v: up to the last tabulated point, then the remaining straight bit
    wire_at(v) = (i = floor(Int, v * WINDING_PTS_PER_TURN + 1e-9) + 1;
                  slen[i] + norm(helix(v) - pts[i]))

    f_wind = joinpath(BUILD_DIR, tag * "_winding.csv")
    open(f_wind, "w") do io
        println(io, "point,turn,theta_deg,x_mm,y_mm,z_mm,wire_m,section")
        for (i, (v, p)) in enumerate(zip(vs, pts))
            println(io, join((i - 1, round(v, digits=4), deg(v), mm(p)...,
                              round(slen[i], digits=4),
                              section(v)), ","))
        end
    end

    # Terminals, the breaks inside the winding, and the feed capacitor at the port
    f_caps = joinpath(BUILD_DIR, tag * "_capacitors.csv")
    loc(v) = join((round(v, digits=4), deg(v), mm(helix(v))...,
                   round(wire_at(v), digits=4)), ",")
    open(f_caps, "w") do io
        println(io, "item,kind,turn,theta_deg,x_mm,y_mm,z_mm,wire_m,C_pF,V_1ms90_V")
        println(io, "T1,terminal (winding start),$(loc(0)),,")
        for (k, b) in enumerate(breaks)
            println(io, "C$k,break ($(break_where(b))),$(loc(b)),",
                    "$(fmt(best.C_cap, 2)),$(fmt(best.V_cap, 0))")
        end
        println(io, "T2,terminal (winding end),$(loc(best.N)),,")
        println(io, "C$(best.K),feed (in series at the port between T1 and T2),,,,,,,",
                "$(fmt(best.C_cap, 2)),$(fmt(best.V_cap, 0))")
    end
    println("\n  Saved winding path ($(length(pts)) points, $(fmt(last(slen), 2)) m of wire): $f_wind")
    println("  Saved capacitor positions ($(best.K) capacitors, $(best.K - 1) in the winding): $f_caps")
end

# ── Plotting ───────────────────────────────────────────────────────────────────
const FIG_DIR = get(ENV, "FIG_DIR", joinpath(@__DIR__, "figures"))
function show_fig(fig, name)
    if HEADLESS
        mkpath(FIG_DIR)
        save(joinpath(FIG_DIR, name * ".png"), fig)
        println("Saved $(joinpath(FIG_DIR, name * ".png"))")
    else
        display(GLMakie.Screen(), fig)
    end
end

const INK    = "#191919"
const INK2   = "#666666"
const BLUES  = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
const ORANGES = ["#fde3d2", "#f9b48c", "#f47230", "#c4531b", "#8a3510"]
const DIVERGE = ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#b8282a"]
const CAT     = ["#257de0", "#f47230", "#00b894"]
const ALPHA_CMAP = cgrad(["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"], length(ALPHAS), categorical=true)

# ── Figure 1: SNR vs uniformity trade-off, one panel per wire ────────────────
fig1 = Figure(size=(1200, 460), fontsize=13)
Label(fig1[0, 1:length(WIRES)], "SNR vs B1 uniformity over the Ø$(Int(FOV_RADIUS*200)) cm FOV " *
      "(each dot is one design; colour = pitch grading α)", fontsize=14, color=INK)
axs = Axis[]
for (j, w) in enumerate(WIRES)
    rs = filter(r -> r.wire == w.name, results)
    ax = Axis(fig1[1, j], xscale=log10, title=w.name, titlecolor=INK,
              xlabel="B1 peak-to-peak over FOV [%]", ylabel=j == 1 ? "SNR (mean over FOV)" : "",
              xticks=[1, 2, 5, 10, 20, 50], xgridcolor=(:black, 0.06), ygridcolor=(:black, 0.06))
    push!(axs, ax)
    isempty(rs) && continue
    scatter!(ax, [100r.p2p for r in rs], [r.snr for r in rs], color=[r.alpha for r in rs],
             colormap=ALPHA_CMAP, colorrange=(first(ALPHAS) - 0.05, last(ALPHAS) + 0.05),
             markersize=7, strokewidth=0.5, strokecolor=:white)
    fr = pareto(rs)
    lines!(ax, [100r.p2p for r in fr], [r.snr for r in fr], color=INK, linewidth=2)
    vlines!(ax, [100P2P_TARGET], color=INK2, linestyle=:dash, linewidth=1.5)
    for (b, mk, ms, col) in [(best_max, :circle, 14, :transparent),
                             (best_uniform, :diamond, 16, "#ec4647"),
                             (best, :star5, 24, "#f2a600")]
        (b === nothing || b.wire != w.name) && continue
        scatter!(ax, [100b.p2p], [b.snr], marker=mk, markersize=ms, color=col,
                 strokecolor=INK, strokewidth=1.5)
    end
end
linkyaxes!(axs...)
Legend(fig1[2, 1:length(WIRES)],
       [LineElement(color=INK, linewidth=2),
        LineElement(color=INK2, linestyle=:dash, linewidth=1.5),
        MarkerElement(marker=:star5, markersize=20, color="#f2a600", strokecolor=INK, strokewidth=1),
        MarkerElement(marker=:circle, markersize=12, color=:transparent, strokecolor=INK, strokewidth=1.5),
        MarkerElement(marker=:diamond, markersize=14, color="#ec4647", strokecolor=INK, strokewidth=1.5)],
       ["Pareto front", "spec $(fmt(100P2P_TARGET, 0))%",
        "recommended (fewest capacitors, most margin within $(fmt(100SNR_TOL, 0))% SNR)",
        "highest SNR in spec", "best uniform pitch in spec"],
       orientation=:horizontal, framevisible=false, labelsize=12, tellheight=true)
Colorbar(fig1[1, length(WIRES)+1], colormap=ALPHA_CMAP,
         limits=(first(ALPHAS) - 0.05, last(ALPHAS) + 0.05), ticks=collect(ALPHAS),
         label="grading α  (0 = uniform pitch)", width=14)
show_fig(fig1, "tx_tradeoff")

# ── Figure 2: (L, N) landscapes at the recommended wire and α ─────────────────
sl   = filter(r -> r.wire == best.wire && r.alpha == best.alpha, results)
Ls   = sort(unique(r.L for r in sl))
Nmax = maximum(r.N for r in sl)
Nmin = minimum(r.N for r in sl)
Ns   = Nmin:Nmax
grid_of(f) = (g = fill(NaN, length(Ls), length(Ns));
              foreach(r -> g[findfirst(==(r.L), Ls), r.N - Nmin + 1] = f(r), sl); g)
snr_g, p2p_g = grid_of(r -> r.snr), grid_of(r -> 100r.p2p)

fig2 = Figure(size=(1150, 480), fontsize=13)
Label(fig2[0, 1:4], "Design landscape at $(best.wire), α = $(best.alpha)  " *
      "(blank = gap or capacitor-section limit; dashed contour = $(fmt(100P2P_TARGET, 0))% spec)",
      fontsize=14, color=INK)
for (k, (g, cm, lbl, scale)) in enumerate([(snr_g, cgrad(BLUES), "SNR (mean over FOV)", identity),
                                          (p2p_g, cgrad(ORANGES), "B1 peak-to-peak [%]", log10)])
    ax = Axis(fig2[1, 2k-1], xlabel="Winding length L [cm]", ylabel="Turns N",
              title=lbl, titlecolor=INK)
    hm = heatmap!(ax, 100Ls, collect(Ns), g, colormap=cm, colorscale=scale, nan_color=:transparent)
    contour!(ax, 100Ls, collect(Ns), p2p_g, levels=[100P2P_TARGET], color=INK,
             linestyle=:dash, linewidth=2)
    scatter!(ax, [100best.L], [best.N], marker=:star5, markersize=22, color="#f2a600",
             strokecolor=INK, strokewidth=1)
    Colorbar(fig2[1, 2k], hm, width=14,
             ticks=k == 1 ? Makie.automatic : [1, 2, 5, 10, 20, 50, 100])
end
show_fig(fig2, "tx_landscape")

# ── Figure 3: recommended design — B1 maps, profiles, pitch ──────────────────
segs   = coil_segments(best_coil)
half   = best.L / 2 + 0.04
xs     = range(-COIL_RADIUS + 0.004, COIL_RADIUS - 0.004, length=121)
zs     = range(-half, half, length=round(Int, 2half / 0.003))
dev(p) = 100 * (b1_eff(bfield(segs, p)) / fine.mean - 1)
map_perp = [dev(SVector(0.0, x, z)) for x in xs, z in zs]   # y–z plane (⟂ B0)
map_par  = [dev(SVector(x, 0.0, z)) for x in xs, z in zs]   # x–z plane (∥ B0)
clim     = 100P2P_TARGET

# Wire crossings of each plane: θ = π/2 + πk (y–z plane), θ = πk (x–z plane)
function crossings(c, θ0)
    n = 2c.n_turns
    [(isodd(k) ? -1 : 1) * c.radius => grade_z(c, -1 + (θ0 + π * k) / (π * c.n_turns))
     for k in 0:n-1 if θ0 + π * k <= 2π * c.n_turns]
end

fig3 = Figure(size=(1300, 820), fontsize=13)
Label(fig3[0, 1:3], "Recommended: N = $(best.N), L = $(fmt(100best.L)) cm, α = $(best.alpha), " *
      "$(best.wire), K = $(best.K) capacitors — FOV p2p $(fmt(100fine.p2p, 1))%, " *
      "SNR $(fmt(best.snr, 2)), $(fmt(best.eta, 2)) µT/√W", fontsize=14, color=INK)
θc = range(0, 2π, length=200)
for (j, (m, plane, θ0, xl)) in enumerate([(map_perp, "y–z plane (⟂ B0)", π/2, "y [cm]"),
                                         (map_par,  "x–z plane (∥ B0)", 0.0,  "x [cm]")])
    ax = Axis(fig3[1, j], xlabel="z (coil axis) [cm]", ylabel=xl, aspect=DataAspect(),
              title="B1 deviation from FOV mean, $plane", titlecolor=INK)
    hm = heatmap!(ax, 100zs, 100xs, permutedims(m), colormap=cgrad(DIVERGE),
                  colorrange=(-clim, clim), lowclip=first(DIVERGE), highclip=last(DIVERGE))
    lines!(ax, 100FOV_RADIUS .* cos.(θc), 100FOV_RADIUS .* sin.(θc), color=INK, linewidth=1.5)
    cr = crossings(best_coil, θ0)
    scatter!(ax, [100last(p) for p in cr], [100first(p) for p in cr], color="#b87333",
             markersize=max(7, 2e3best.d * 0.7), strokecolor=INK, strokewidth=0.5)
    j == 2 && Colorbar(fig3[1, 3], hm, label="ΔB1 [%]  (clipped at ±$(fmt(clim, 0))%)", width=14)
end

ax_p = Axis(fig3[2, 1], xlabel="z [cm]", ylabel="ΔB1 from FOV mean [%]",
            title="Axial profiles inside the FOV (y–z plane)", titlecolor=INK,
            xgridcolor=(:black, 0.06), ygridcolor=(:black, 0.06))
for (k, ρ) in enumerate((0.0, 0.05, 0.095))
    zmax = sqrt(FOV_RADIUS^2 - ρ^2)
    zz   = range(-zmax, zmax, length=400)
    lines!(ax_p, 100zz, [dev(SVector(0.0, ρ, z)) for z in zz], color=CAT[k], linewidth=2,
           label="ρ = $(fmt(100ρ)) cm")
end
hlines!(ax_p, [-clim/2, clim/2], color=INK2, linestyle=:dash, linewidth=1)
axislegend(ax_p, position=:cb, framevisible=false, orientation=:horizontal, labelsize=11)

ax_t = Axis(fig3[2, 2], xlabel="Turn", ylabel="Pitch [mm]",
            title="Turn-to-turn pitch (capacitor breaks marked)", titlecolor=INK,
            xgridvisible=false, ygridcolor=(:black, 0.06))
barplot!(ax_t, 1:best.N, 1e3 .* diff(tz), color=BLUES[4], gap=0.25)
best.K > 1 && vlines!(ax_t, breaks .+ 0.5, color="#f47230", linewidth=2)
ylims!(ax_t, 0, nothing)
colgap!(fig3.layout, 18)
show_fig(fig3, "tx_design")

# ── Figures 3b/3c: 3D view and B1+ heatmaps of the recommended coil ──────────
# Plotted as B1+ per √W of input power (linear drive, the model's losses), the
# quantity that sets what a power-limited RFPA can deliver.
include(joinpath(@__DIR__, "viz_tx.jl"))
b1p_per_sqrtW(p) = b1_eff(bfield(segs, p)) / sqrt(2best.R_tot)
η_mean    = fine.mean / sqrt(2best.R_tot)          # FOV-mean B1+ per √W
crange_tx = (0.6η_mean, 1.15η_mean)                 # narrow range: shows the ±5% variation
tx_title  = "Recommended coil: N = $(best.N), L = $(fmt(100best.L)) cm, α = $(best.alpha), " *
            "$(best.wire), $(best.K) capacitors — B1+ per √W input, " *
            "FOV mean $(fmt(best.eta, 1)) µT/√W"
fig3b = plot_tx_3d(best_coil, b1p_per_sqrtW; fov_radius=FOV_RADIUS, b0_dir=B0_DIR,
                   colormap=BLUES, crange=crange_tx, cap_pts=[helix_point(best_coil, b) for b in breaks],
                   label="B1+ [µT/√W]", title=tx_title)
show_fig(fig3b, "tx_3d")
fig3c = plot_tx_heatmaps(best_coil, b1p_per_sqrtW; fov_radius=FOV_RADIUS, colormap=BLUES,
                         crange=crange_tx, levels=[0.95η_mean, 1.05η_mean],
                         label="B1+ [µT/√W]  (clipped)", ink=INK,
                         title=tx_title * "\ndashed: ±5% of the FOV mean")
show_fig(fig3c, "tx_heatmaps")

# ── Figure 4: one-at-a-time sensitivity around the recommended design ────────
# Each column varies one parameter, the others held at the recommended values.
# Capacitors are not capped here (up to one per turn) so the cost of a change
# shows up in the bottom row; designs that need more than MAX_CAPS are hollow.
awg(n) = 0.127e-3 * 92^((36 - n) / 39)                  # AWG gauge → diameter [m]
const SWEEP_GAUGES = [20, 18, 16, 14, 12, 10]
const MAX_GAUGE_OK = 14                                  # thickest gauge allowed
best_wire = (name=best.wire, d=best.d)

sweep_one(L, N, α, w) = (rs = evaluate(L, N, α; wires=[w], kmax=typemax(Int));
                         isempty(rs) ? nothing : only(rs))

println("\nSensitivity sweeps around the recommended design...")
sweeps = [
    (title="Turns N", xlabel="N", xs=collect(4:40), rec=best.N,
     f=x -> sweep_one(best.L, x, best.alpha, best_wire)),
    (title="Winding length L", xlabel="L [cm]", xs=collect(0.20:0.025:MAX_LENGTH - best.d),
     rec=best.L, f=x -> sweep_one(x, best.N, best.alpha, best_wire), xscale=100),
    (title="Pitch grading α", xlabel="α  (0 = uniform pitch)", xs=collect(0.0:0.05:0.85),
     rec=best.alpha, f=x -> sweep_one(best.L, best.N, x, best_wire)),
    (title="Wire gauge", xlabel="AWG (thicker →)", xs=collect(1:length(SWEEP_GAUGES)),
     rec=findfirst(g -> abs(awg(g) - best.d) < 2e-5, SWEEP_GAUGES),
     f=i -> sweep_one(best.L, best.N, best.alpha,
                      (name="$(SWEEP_GAUGES[i]) AWG", d=awg(SWEEP_GAUGES[i])))),
]
sweep_rows = map(sweeps) do sw
    rs = Vector{Any}(undef, length(sw.xs))
    Threads.@threads for i in eachindex(sw.xs)
        rs[i] = sw.f(sw.xs[i])
    end
    rs
end

fig4 = Figure(size=(1400, 860), fontsize=13)
Label(fig4[0, 1:length(sweeps)], "What each design parameter changes — one at a time, " *
      "others held at the recommended design (N = $(best.N), L = $(fmt(100best.L)) cm, " *
      "α = $(best.alpha), $(best.wire))", fontsize=14, color=INK)
metrics = [(r -> r.snr, "SNR (mean over FOV)", nothing),
           (r -> 100r.p2p, "B1 peak-to-peak [%]", 100P2P_TARGET),
           (r -> r.K, "Capacitors needed", MAX_CAPS)]
for (j, (sw, rs)) in enumerate(zip(sweeps, sweep_rows))
    sc   = get(sw, :xscale, 1)
    ok   = findall(!isnothing, rs)
    xv   = sc .* sw.xs[ok]
    ins  = [rs[i].K <= MAX_CAPS && (j != 4 || SWEEP_GAUGES[sw.xs[i]] >= MAX_GAUGE_OK) for i in ok]
    for (k, (f, lbl, limit)) in enumerate(metrics)
        ax = Axis(fig4[k, j], ylabel=j == 1 ? lbl : "", xlabel=k == 3 ? sw.xlabel : "",
                  title=k == 1 ? sw.title : "", titlecolor=INK,
                  xgridcolor=(:black, 0.06), ygridcolor=(:black, 0.06),
                  xticklabelsvisible=k == 3, yscale=k == 2 ? log10 : identity)
        j == 4 && (ax.xticks = (sw.xs, string.(SWEEP_GAUGES)))
        k == 2 && (ax.yticks = [1, 2, 5, 10, 20, 50, 100])
        isempty(ok) && continue
        yv = [f(rs[i]) for i in ok]
        k == 3 && (ax.yticks = 0:max(1, ceil(Int, maximum(yv) / 6)):max(MAX_CAPS + 1, maximum(yv) + 1);
                   ylims!(ax, 0, max(MAX_CAPS + 1, maximum(yv) + 1)))
        lines!(ax, xv, yv, color=BLUES[3], linewidth=2)
        scatter!(ax, xv[ins], yv[ins], color=BLUES[4], markersize=8)
        scatter!(ax, xv[.!ins], yv[.!ins], color=:white, strokecolor=BLUES[4],
                 strokewidth=1.5, markersize=8)
        limit === nothing || hlines!(ax, [limit], color=INK2, linestyle=:dash, linewidth=1.5)
        ir = sw.rec === nothing ? nothing : findfirst(i -> isapprox(sw.xs[i], sw.rec), ok)
        ir === nothing || scatter!(ax, [xv[ir]], [yv[ir]], marker=:star5, markersize=20,
                                   color="#f2a600", strokecolor=INK, strokewidth=1)
    end
end
Legend(fig4[4, 1:length(sweeps)],
       [MarkerElement(marker=:circle, color=BLUES[4], markersize=9),
        MarkerElement(marker=:circle, color=:white, strokecolor=BLUES[4], strokewidth=1.5, markersize=9),
        MarkerElement(marker=:star5, markersize=18, color="#f2a600", strokecolor=INK, strokewidth=1),
        LineElement(color=INK2, linestyle=:dash, linewidth=1.5)],
       ["within limits", "needs > $MAX_CAPS capacitors, or wire thicker than $MAX_GAUGE_OK AWG",
        "recommended design", "spec ($(fmt(100P2P_TARGET, 0))%) / capacitor limit ($MAX_CAPS)"],
       orientation=:horizontal, framevisible=false, labelsize=12, tellheight=true)
Label(fig4[5, 1:length(sweeps)], "Lines end where the winding no longer fits " *
      "(gap < one wire diameter) or the length exceeds $(Int(100MAX_LENGTH)) cm.",
      fontsize=11, color=INK2, tellheight=true)
rowgap!(fig4.layout, 8)
show_fig(fig4, "tx_sensitivity")

# ── Figure 5: best SNR in spec vs the number of capacitors allowed ───────────
# A second search with the recommended wire and looser limits. Set
# CAP_SWEEP = false to skip it (it adds a few minutes).
const CAP_SWEEP       = true
const CAP_SWEEP_MAX   = 12      # capacitors
const CAP_SWEEP_TURNS = 40

if CAP_SWEEP
    println("\nCapacitor-limit sweep: $(best.wire), up to $CAP_SWEEP_MAX capacitors " *
            "and $CAP_SWEEP_TURNS turns...")
    wsel  = [(name=best.wire, d=best.d)]
    per_c = [NamedTuple[] for _ in tasks]
    t_cap = @elapsed Threads.@threads for i in eachindex(tasks)
        L, α = tasks[i]
        for N in first(N_TURNS):CAP_SWEEP_TURNS
            rows = evaluate(L, N, α; wires=wsel, kmax=CAP_SWEEP_MAX)
            isempty(rows) && break
            append!(per_c[i], rows)
        end
    end
    cres    = reduce(vcat, per_c)
    capbest = map(1:CAP_SWEEP_MAX) do k
        rs = filter(r -> r.K <= k && meets(r), cres)
        isempty(rs) ? nothing : rs[argmax([r.snr for r in rs])]
    end
    ks = findall(!isnothing, capbest)
    println("  done in $(round(Int, t_cap)) s. Best SNR with p2p ≤ $(fmt(100P2P_TARGET, 0))%:")
    println("  " * rpad("Caps ≤",8) * rpad("N",4) * rpad("L cm",7) * rpad("α",5) * rpad("SNR",8) *
            rpad("Coil V",8) * "V/cap  (1 ms 90°)")
    for k in ks
        b = capbest[k]
        println("  " * rpad(k,8) * rpad(b.N,4) * rpad(fmt(100b.L),7) * rpad(b.alpha,5) *
                rpad(fmt(b.snr),8) * rpad(fmt(b.V_coil, 0),8) * fmt(b.V_cap, 0))
    end

    if !isempty(ks)
        snrs = [capbest[k].snr for k in ks]
        fig5 = Figure(size=(1100, 460), fontsize=13)
        Label(fig5[0, 1:2], "Best SNR meeting the $(fmt(100P2P_TARGET, 0))% uniformity spec vs " *
              "capacitors allowed ($(best.wire), ≤ $CAP_SWEEP_TURNS turns)", fontsize=14, color=INK)
        ax1 = Axis(fig5[1, 1], xlabel="Series capacitors allowed (feed one included)",
                   ylabel="Best SNR (mean over FOV)", xticks=ks, title="Labels: turns used",
                   titlecolor=INK2, titlesize=12, xgridcolor=(:black, 0.06), ygridcolor=(:black, 0.06))
        vlines!(ax1, [MAX_CAPS], color=INK2, linestyle=:dash, linewidth=1.5)
        lines!(ax1, ks, snrs, color=BLUES[3], linewidth=2)
        scatter!(ax1, ks, snrs, color=BLUES[4], markersize=9)
        text!(ax1, ks, snrs, text=["N=$(capbest[k].N)" for k in ks], align=(:center, :bottom),
              offset=(0, 14), fontsize=10, color=INK2)
        MAX_CAPS in ks && scatter!(ax1, [MAX_CAPS], [capbest[MAX_CAPS].snr], marker=:star5,
                                   markersize=20, color="#f2a600", strokecolor=INK, strokewidth=1)
        ylims!(ax1, 0.9minimum(snrs), 1.08maximum(snrs))

        ax2 = Axis(fig5[1, 2], xlabel="Capacitors allowed", ylabel="SNR gain from one more capacitor [%]",
                   xticks=ks[2:end], xgridvisible=false, ygridcolor=(:black, 0.06),
                   title="Diminishing returns", titlecolor=INK2, titlesize=12)
        length(ks) > 1 && barplot!(ax2, ks[2:end], 100 .* (snrs[2:end] ./ snrs[1:end-1] .- 1),
                                   color=BLUES[4], gap=0.3)
        ylims!(ax2, 0, nothing)
        Legend(fig5[2, 1:2], [MarkerElement(marker=:star5, markersize=18, color="#f2a600",
                                            strokecolor=INK, strokewidth=1),
                              LineElement(color=INK2, linestyle=:dash, linewidth=1.5)],
               ["recommended design", "current limit MAX_CAPS = $MAX_CAPS"],
               orientation=:horizontal, framevisible=false, labelsize=12, tellheight=true)
        show_fig(fig5, "tx_capacitors")
    end
end

println("\nDone.")
