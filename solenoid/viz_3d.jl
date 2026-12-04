# 3D visualization helpers for NeonatalRFCoils
# Extends BiotSavartRF viz_helpers with brain ellipsoid overlay

using StaticArrays

# ── percentile clip helper ────────────────────────────────────────────────────
_pct(arr, p) = (s = sort(vec(arr)); s[clamp(round(Int, p*length(s)), 1, length(s))])

# ── Draw each segment as its own line ─────────────────────────────────────────
function _wire_lines!(ax, segs; color=:orange, linewidth=3)
    for seg in segs
        lines!(ax, [Point3f(seg.p1 .* 100...), Point3f(seg.p2 .* 100...)];
               color=color, linewidth=linewidth)
    end
end

# ── Brain ellipsoid wireframe ─────────────────────────────────────────────────
function _brain_ellipsoid!(ax, brain::NeonatalBrain; color=(:white, 0.15), npts=40)
    # Draw three ellipsoidal rings (XY, XZ, YZ planes)
    a = brain.brain_ap_m/2 * 100  # cm
    b = brain.brain_lr_m/2 * 100
    c = brain.brain_si_m/2 * 100
    θ = range(0, 2π, length=npts+1)

    # XY ring (z=0)
    xy = [Point3f(a*cos(t), b*sin(t), 0f0) for t in θ]
    lines!(ax, xy, color=color, linewidth=1)
    # XZ ring (y=0)
    xz = [Point3f(a*cos(t), 0f0, c*sin(t)) for t in θ]
    lines!(ax, xz, color=color, linewidth=1)
    # YZ ring (x=0)
    yz = [Point3f(0f0, b*cos(t), c*sin(t)) for t in θ]
    lines!(ax, yz, color=color, linewidth=1)
end

# ── Main 3D visualization ──────────────────────────────────────────────────────
"""
    plot_coil_brain_3d(coil, brain; n=50, lim=nothing)

Interactive 3D figure showing:
  - Coil wire (orange)
  - |B1| heatmap on XZ plane (vertical, through axis)
  - |B1| heatmap on XY plane (transverse, at z=0)
  - Brain ellipsoid wireframe (white)
  - Head ellipsoid outline (gray, dashed)

Controls: left-drag=rotate, scroll=zoom, right-drag=pan
"""
function plot_coil_brain_3d(coil::RFCoil, brain::NeonatalBrain; n=50, lim=nothing)
    # Auto-set limits to cover head (not coil — we only show field inside head)
    if lim === nothing
        lim = max(brain.head_ap_m/2, brain.head_si_m/2) * 1.05
    end
    println("Computing 3D field ($(2*n*n) points, inside head only)...")
    segs   = coil_segments(coil)
    coords = range(-lim, lim, length=n)

    # Head semi-axes for masking
    a_h = brain.head_ap_m / 2  # AP
    b_h = brain.head_lr_m / 2  # LR
    c_h = brain.head_si_m / 2  # SI

    # Compute field — NaN outside head ellipsoid (faster + cleaner plot)
    Bmag_xz = [begin
        r = sqrt((x/a_h)^2 + (0/b_h)^2 + (z/c_h)^2)
        r > 1.0 ? NaN : norm(bfield(segs, [x, 0.0, z])) * 1e6
    end for x in coords, z in coords]

    Bmag_xy = [begin
        r = sqrt((x/a_h)^2 + (y/b_h)^2 + (0/c_h)^2)
        r > 1.0 ? NaN : norm(bfield(segs, [x, y, 0.0])) * 1e6
    end for x in coords, y in coords]

    # Clip at 95th percentile (excluding NaN)
    vals_xz = filter(isfinite, vec(Bmag_xz))
    vals_xy = filter(isfinite, vec(Bmag_xy))
    cmax = max(isempty(vals_xz) ? 1.0 : _pct(vals_xz, 0.95),
               isempty(vals_xy) ? 1.0 : _pct(vals_xy, 0.95))

    fig = Figure(size=(1000, 800))
    ax  = Axis3(fig[1,1],
        xlabel="x [cm]", ylabel="y [cm]", zlabel="z [cm]",
        title="Optimized solenoid — $(age_label(brain)) — left-drag: rotate | scroll: zoom",
        titlesize=12, azimuth=-π/4, elevation=π/5)

    # XZ plane (vertical)
    Xm = Float32[x*100 for x in coords, _ in coords]
    Zm = Float32[z*100 for _ in coords, z in coords]
    sf = surface!(ax, Xm, zeros(Float32,n,n), Zm,
        color=Float32.(Bmag_xz), colormap=:plasma,
        colorrange=(0f0, Float32(cmax)), shading=NoShading, alpha=0.9)

    # XY plane (horizontal)
    Ym2 = Float32[y*100 for _ in coords, y in coords]
    surface!(ax, Xm, Ym2, zeros(Float32,n,n),
        color=Float32.(Bmag_xy), colormap=:plasma,
        colorrange=(0f0, Float32(cmax)), shading=NoShading, alpha=0.65)

    Colorbar(fig[1,2], sf, label="|B1| [µT/A]", width=16)

    # Brain ellipsoid (white wireframe)
    _brain_ellipsoid!(ax, brain; color=(:white, 0.6))

    # Head ellipsoid (gray wireframe)
    ah = brain.head_ap_m/2 * 100
    bh = brain.head_lr_m/2 * 100
    ch = brain.head_si_m/2 * 100
    θ  = range(0, 2π, length=41)
    lines!(ax, [Point3f(ah*cos(t), bh*sin(t), 0f0) for t in θ],
           color=(:gray60, 0.4), linewidth=1)
    lines!(ax, [Point3f(ah*cos(t), 0f0, ch*sin(t)) for t in θ],
           color=(:gray60, 0.4), linewidth=1)
    lines!(ax, [Point3f(0f0, bh*cos(t), ch*sin(t)) for t in θ],
           color=(:gray60, 0.4), linewidth=1)

    # Coil wire
    _wire_lines!(ax, segs; color=:orange, linewidth=2)

    # Coil end-ring indicators (dashed lines showing coil axial extent)
    L_half = coil_length(coil) / 2 * 100  # cm
    r_cm   = coil.radius * 100
    θ_ring = range(0, 2π, length=61)
    lines!(ax, [Point3f(r_cm*cos(t), r_cm*sin(t), Float32(L_half)) for t in θ_ring],
           color=(:yellow, 0.6), linewidth=1.5, linestyle=:dash)
    lines!(ax, [Point3f(r_cm*cos(t), r_cm*sin(t), Float32(-L_half)) for t in θ_ring],
           color=(:yellow, 0.6), linewidth=1.5, linestyle=:dash)

    a_h = brain.head_ap_m / 2 * 100

    # Anterior: small dot + subtle label
    scatter!(ax, [Point3f(Float32(a_h), 0f0, 0f0)],
             color=(:tomato, 0.8), markersize=10)
    text!(ax, "A", position=Point3f(Float32(a_h * 1.08), 0f0, 0f0),
          color=(:tomato, 0.8), fontsize=11, align=(:left, :center))

    # Posterior: small dot + label
    scatter!(ax, [Point3f(Float32(-a_h), 0f0, 0f0)],
             color=(:gray70, 0.6), markersize=8)
    text!(ax, "P", position=Point3f(Float32(-a_h * 1.08), 0f0, 0f0),
          color=(:gray70, 0.6), fontsize=11, align=(:right, :center))

    # Insert direction: single small arrow using arrows3d
    arrows3d!(ax,
        [Point3f(0f0, 0f0, Float32(-lim*100*0.75))],
        [Vec3f(0f0, 0f0, Float32(lim*100*0.18))],
        color=(:cyan, 0.6), tipradius=0.15, tiplength=0.35, shaftradius=0.06)
    text!(ax, "↑ SI", position=Point3f(0.3f0, 0.3f0, Float32(-lim*100*0.72)),
          color=(:cyan, 0.6), fontsize=10, align=(:left, :center))

    display(GLMakie.Screen(), fig)
    return fig
end
