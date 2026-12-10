# viz_tx.jl — 3D view and B1 heatmaps for a transmit solenoid.
# Same approach as BiotSavartRF/examples/viz_helpers.jl (plot_coil_field_3d):
# an Axis3 with the winding and two orthogonal field planes drawn as surfaces.
# Include after GLMakie or CairoMakie is loaded. In GLMakie the 3D view is
# interactive: left-drag rotate, scroll zoom, right-drag pan.
#
# `field(p)` returns the plotted quantity at p (an SVector, metres), e.g.
# B1+ per √W of input power.

using StaticArrays

const COPPER = "#b87333"

# The helix is one continuous wire: draw it as a single polyline (cm)
function _wire3d!(ax, segs; color=COPPER, linewidth=2.5)
    pts = [Point3f((100 .* s.p1)...) for s in segs]
    push!(pts, Point3f((100 .* last(segs).p2)...))
    lines!(ax, pts; color=color, linewidth=linewidth)
end

# Points where the wire crosses the plane coordinate[axis] = 0
function _plane_crossings(segs, axis)
    pts = SVector{3,Float64}[]
    for s in segs
        a, b = s.p1[axis], s.p2[axis]
        if (a <= 0 < b) || (b <= 0 < a)
            push!(pts, s.p1 + a / (a - b) * (s.p2 - s.p1))
        end
    end
    pts
end

function _sphere_wire!(ax, r; color=(:black, 0.55), linewidth=1)
    θ = range(0, 2π, length=121)
    rc = 100r
    lines!(ax, [Point3f(rc * cos(t), rc * sin(t), 0) for t in θ]; color=color, linewidth=linewidth)
    for lat in (-60, -30, 30, 60)
        ρ, h = rc * cosd(lat), rc * sind(lat)
        lines!(ax, [Point3f(ρ * cos(t), ρ * sin(t), h) for t in θ];
               color=(color[1], color[2] * 0.6), linewidth=linewidth)
    end
    for φ in (0, π / 2)
        lines!(ax, [Point3f(rc * cos(t) * cos(φ), rc * cos(t) * sin(φ), rc * sin(t)) for t in θ];
               color=color, linewidth=linewidth)
    end
end

"""
    plot_tx_3d(coil, field; fov_radius, b0_dir, colormap, crange, cap_pts=[], n=91, label)

3D view: winding, field on the x–z plane (y = 0) and the transverse x–y plane
(z = 0) inside the coil, FOV sphere, capacitor positions (`cap_pts`, points on
the wire in m) and the winding terminals.
"""
function plot_tx_3d(coil, field; fov_radius, b0_dir, colormap, crange,
                    cap_pts=SVector{3,Float64}[], n=91, label="B1+ [µT/√W]", title="")
    segs = coil_segments(coil)
    R, L = coil.radius, coil.length
    rin  = 0.97R                      # keep the planes off the wire
    xs   = range(-R, R, length=n)
    zs   = range(-L / 2 - 0.02, L / 2 + 0.02, length=max(n, round(Int, n * (L + 0.04) / (2R))))

    Mxz = [abs(x) < rin ? field(SVector(x, 0.0, z)) : NaN for x in xs, z in zs]
    Mxy = [x^2 + y^2 < rin^2 ? field(SVector(x, y, 0.0)) : NaN for x in xs, y in xs]

    fig = Figure(size=(1000, 850))
    ax  = Axis3(fig[1, 1], xlabel="x [cm]", ylabel="y [cm]", zlabel="z (coil axis) [cm]",
                title=title, titlesize=13, aspect=:data, azimuth=-π / 4.2, elevation=π / 9)
    sf = surface!(ax, Float32[100x for x in xs, _ in zs], zeros(Float32, n, length(zs)),
                  Float32[100z for _ in xs, z in zs]; color=Float32.(Mxz), colormap=colormap,
                  colorrange=crange, highclip=last(colormap), lowclip=first(colormap),
                  nan_color=:transparent, shading=NoShading)
    surface!(ax, Float32[100x for x in xs, _ in xs], Float32[100y for _ in xs, y in xs],
             zeros(Float32, n, n); color=Float32.(Mxy), colormap=colormap, colorrange=crange,
             highclip=last(colormap), lowclip=first(colormap), nan_color=:transparent,
             shading=NoShading, alpha=0.9)
    Colorbar(fig[1, 2], sf, label=label, width=16, height=Relative(0.6))

    _sphere_wire!(ax, fov_radius)
    _wire3d!(ax, segs)

    # Capacitors (squares) and the winding terminals (circles), on the wire
    isempty(cap_pts) || scatter!(ax, [Point3f((100 .* p)...) for p in cap_pts], marker=:rect,
                               markersize=16, color="#f47230", strokecolor=:black, strokewidth=1)
    scatter!(ax, [Point3f((100 .* first(segs).p1)...), Point3f((100 .* last(segs).p2)...)],
             markersize=14, color=:white, strokecolor=:black, strokewidth=1.5)

    # B0 direction
    o   = Point3f(-100R * 1.2, -100R * 1.2, 100 * (L / 2 + 0.02))
    tip = o + Point3f((10f0 .* b0_dir)...)
    lines!(ax, [o, tip], color=:gray30, linewidth=4)
    scatter!(ax, [tip], marker=:circle, markersize=10, color=:gray30)
    text!(ax, tip + Point3f(1, 0, 1), text="B0", color=:gray30, fontsize=15)

    Legend(fig[2, 1:2],
           [LineElement(color=COPPER, linewidth=3),
            MarkerElement(marker=:rect, markersize=14, color="#f47230", strokecolor=:black, strokewidth=1),
            MarkerElement(marker=:circle, markersize=12, color=:white, strokecolor=:black, strokewidth=1.5),
            LineElement(color=(:black, 0.55), linewidth=1)],
           ["winding", "capacitor breaks", "winding terminals (feed)", "FOV sphere"],
           orientation=:horizontal, framevisible=false, labelsize=12, tellheight=true)
    return fig
end

"""
    plot_tx_heatmaps(coil, field; fov_radius, colormap, crange, step=2e-3, label, title)

B1 heatmaps in the three orthogonal planes through the coil centre: transverse
x–y (z = 0), x–z (y = 0) and y–z (x = 0), with the FOV outline, the wire
cross-sections and optional contour `levels` (dashed white).
"""
function plot_tx_heatmaps(coil, field; fov_radius, colormap, crange, step=2e-3,
                          levels=Float64[], label="B1+ [µT/√W]", title="", ink="#191919")
    segs = coil_segments(coil)
    R, L = coil.radius, coil.length
    xs = range(-R, R, length=round(Int, 2R / step) + 1)
    zs = range(-L / 2 - 0.04, L / 2 + 0.04, length=round(Int, (L + 0.08) / step) + 1)
    inside(ρ) = ρ < 0.985R

    M_xy = [inside(hypot(x, y)) ? field(SVector(x, y, 0.0)) : NaN for x in xs, y in xs]
    M_xz = [inside(abs(x)) ? field(SVector(x, 0.0, z)) : NaN for x in xs, z in zs]
    M_yz = [inside(abs(y)) ? field(SVector(0.0, y, z)) : NaN for y in xs, z in zs]

    θ   = range(0, 2π, length=200)
    fov = (100fov_radius .* cos.(θ), 100fov_radius .* sin.(θ))

    fig = Figure(size=(1400, 480), fontsize=13)
    Label(fig[0, 1:4], title, fontsize=14, color=ink)
    w_xy = 2R / (L + 0.08)            # keep the panels on a common cm scale
    hm = nothing
    for (j, (M, a, b, ttl, xl, yl, axis)) in enumerate([
            (M_xy, xs, xs, "Transverse, z = 0", "x [cm]", "y [cm]", 0),
            (permutedims(M_xz), zs, xs, "x–z plane, y = 0  (contains B0)", "z [cm]", "x [cm]", 2),
            (permutedims(M_yz), zs, xs, "y–z plane, x = 0  (⟂ B0)", "z [cm]", "y [cm]", 1)])
        ax = Axis(fig[1, j], title=ttl, titlecolor=ink, xlabel=xl, ylabel=yl, aspect=DataAspect())
        hm = heatmap!(ax, 100a, 100b, M, colormap=colormap, colorrange=crange,
                      highclip=last(colormap), lowclip=first(colormap), nan_color=:transparent)
        isempty(levels) || contour!(ax, 100a, 100b, M, levels=levels, color=:white,
                                    linewidth=1.5, linestyle=:dash)
        lines!(ax, fov..., color=ink, linewidth=1.5)
        if axis == 0
            lines!(ax, 100R .* cos.(θ), 100R .* sin.(θ), color=COPPER, linewidth=3)
        else
            cr = _plane_crossings(segs, axis)
            other = axis == 2 ? 1 : 2
            scatter!(ax, [100p[3] for p in cr], [100p[other] for p in cr], color=COPPER,
                     markersize=7, strokecolor=ink, strokewidth=0.5)
        end
    end
    colsize!(fig.layout, 1, Auto(w_xy))
    Colorbar(fig[1, 4], hm, label=label, width=14, height=Relative(0.8))
    resize_to_layout!(fig)
    return fig
end
