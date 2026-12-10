# Graded-pitch solenoid: a single-layer helix whose turns are packed closer at
# the ends than in the middle. Concentrating current at the ends flattens B1
# along the axis, so a shorter (more efficient) coil reaches the same
# uniformity as a longer uniform-pitch one.
#
# Turn placement: the helix parameter u runs from -1 to 1 over the N turns and
#
#     z(u) = (L/2) · [(1 − α)·u + α·sin(πu/2)]
#
# α = 0 is the ordinary uniform-pitch Solenoid (same segments, same length
# convention: L = centreline extent = N × mean pitch). Local pitch is
#
#     p(u) = (L/N) · [(1 − α) + α·(π/2)·cos(πu/2)]
#
# smallest at the ends, (1 − α)·L/N, and largest at the centre,
# (1 − α + απ/2)·L/N. Valid for 0 ≤ α < 1.

using LowFieldRFCoils
using BiotSavartRF
using StaticArrays
using LinearAlgebra
import BiotSavartRF: CoilSegment

struct GradedSolenoid <: RFCoil
    radius        :: Float64   # winding centreline radius [m]
    n_turns       :: Int
    length        :: Float64   # centreline extent along z [m]
    alpha         :: Float64   # grading, 0 = uniform pitch
    wire_diameter :: Float64   # [m]
    current       :: Float64
    center        :: SVector{3,Float64}
    n_seg_turn    :: Int
end

function GradedSolenoid(; radius, n_turns, length, alpha=0.0, wire_diameter,
                          current=1.0, center=(0.0, 0.0, 0.0), n_seg_turn=36)
    0 <= alpha < 1 || throw(ArgumentError("alpha must be in [0, 1), got $alpha"))
    GradedSolenoid(radius, n_turns, length, alpha, wire_diameter, current,
                   SVector{3,Float64}(center), n_seg_turn)
end

_warp(u, α)  = (1 - α) * u + α * sin(π * u / 2)
_dwarp(u, α) = (1 - α) + α * (π / 2) * cos(π * u / 2)

# z of the centreline at helix parameter u ∈ [-1, 1]
grade_z(c::GradedSolenoid, u) = c.center[3] + c.length / 2 * _warp(u, c.alpha)

min_pitch(c::GradedSolenoid) = c.length / c.n_turns * (1 - c.alpha)
max_pitch(c::GradedSolenoid) = c.length / c.n_turns * (1 - c.alpha + c.alpha * π / 2)
min_gap(c::GradedSolenoid)   = min_pitch(c) - c.wire_diameter

# z positions where each turn crosses θ = 0 (start of turn k, k = 0…N)
turn_z(c::GradedSolenoid) = [grade_z(c, -1 + 2k / c.n_turns) for k in 0:c.n_turns]

# Point on the wire centreline after v turns from the start (v = 0…N), same
# parametrisation as coil_segments: θ = 2πv, u = −1 + 2v/N
function helix_point(c::GradedSolenoid, v)
    θ = 2π * v
    c.center + SVector(c.radius * cos(θ), c.radius * sin(θ),
                       grade_z(c, -1 + 2v / c.n_turns) - c.center[3])
end

LowFieldRFCoils.pitch(c::GradedSolenoid)       = min_pitch(c)
LowFieldRFCoils.coil_length(c::GradedSolenoid) = c.length

function BiotSavartRF.coil_segments(c::GradedSolenoid)
    n  = c.n_turns * c.n_seg_turn
    us = range(-1.0, 1.0, length=n + 1)
    θs = range(0.0, 2π * c.n_turns, length=n + 1)
    pts = [c.center + SVector(c.radius * cos(θ), c.radius * sin(θ),
                              grade_z(c, u) - c.center[3]) for (u, θ) in zip(us, θs)]
    [CoilSegment(pts[i], pts[i+1], c.current) for i in 1:n]
end

LowFieldRFCoils.wire_length(c::GradedSolenoid) =
    sum(norm(s.p2 - s.p1) for s in coil_segments(c))

function LowFieldRFCoils.winding_check(c::GradedSolenoid)
    g = min_gap(c)
    (feasible      = g > 0,
     min_pitch_mm  = round(min_pitch(c) * 1e3, digits=2),
     max_pitch_mm  = round(max_pitch(c) * 1e3, digits=2),
     min_gap_mm    = round(g * 1e3, digits=2),
     length_mm     = round(c.length * 1e3, digits=1),
     wire_length_m = round(wire_length(c), digits=3),
     note = g > 0 ? "✓ Winding feasible" : "✗ End turns overlap — reduce N or α")
end

# Proximity loss: same Biot–Savart model as the uniform Solenoid. The external
# field is computed per segment, so the tighter end turns are accounted for;
# the pitch argument only sets the validity warning (pitch < 2d).
function LowFieldRFCoils.proximity_factor(c::GradedSolenoid, f::Real;
                                          ρ=LowFieldRFCoils.ρ_copper)
    c.n_turns <= 1 && return 0.0
    LowFieldRFCoils._proximity_from_segments(coil_segments(c), c.n_seg_turn,
        c.wire_diameter, min_pitch(c), skin_depth(f; ρ=ρ))
end

# Medhurst self-capacitance depends only on diameter and length, not on pitch
function LowFieldRFCoils.self_capacitance(c::GradedSolenoid)
    D  = 2 * c.radius
    lD = max(c.length / D, 1e-3)
    return D * 100 * (0.1126 * lD + 0.08 + 0.27 / sqrt(lD)) * 1e-12
end

LowFieldRFCoils.self_resonant_frequency(c::GradedSolenoid, L=inductance(c)) =
    1 / (2π * sqrt(L * self_capacitance(c)))
