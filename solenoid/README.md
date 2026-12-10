# Solenoid Coil Design

Optimization and analysis of solenoid receive coils for neonatal MRI.

## Target

- **Patient**: 36-week gestational age neonate
- **Frequency**: 5.8 MHz (136 mT B0, proton Larmor)
- **Use**: Receive coil

## Optimization

`optimize_solenoid.jl` performs a grid search over:

| Parameter | Range |
|-----------|-------|
| Clearance (head AP surface to winding) | 10–25 mm |
| Number of turns | 3 to the most that fit in the max length at the min gap (15) |
| Gap between wire surfaces | 5–20 mm |

Wire diameter fixed at 1.291 mm (16 AWG). The solenoid axis is SI; the
radius is `head_AP/2 + clearance`, because AP is the widest in-plane axis
of the head.

**Constraints:**
- Radius ≥ head AP/2 + 8 mm
- Coil length between 0.9 × brain SI extent and 10 cm
- SRF > 2 × f0 (Medhurst self-capacitance estimate)

**SNR model (per voxel):**
```
SNR = B1 / √(4 k_B (T_coil·R_AC + T_sample·R_sample))
R_AC     = R_DC × (F_skin + F_prox)        skin + proximity effect
R_sample = Σ σ|E|² ΔV over head tissue      inductive E-field estimate
```

**Figures of merit:**
```
FOM     = √(SNR_GM × Uniformity)
FOM_geo = √(B1_GM/√(wire length) × Uniformity)   geometry-only baseline
```
where `Uniformity = 1 − CV(B1)` over gray + white matter.

**Turn-count sweep plot:** at the maximum length and the best design's
radius, SNR as a % of the head-noise limit (the SNR with zero coil noise)
and the SNR gain per added turn. It marks where head noise equals coil
noise and where the proximity model becomes optimistic (pitch < 2 × wire
diameter), to help choose how many turns, and therefore breaks, are worth it.

## Run

GLMakie must be available (for example, installed in your default Julia
environment):

```bash
julia --project=. solenoid/optimize_solenoid.jl
```

## Transmit coil (`optimize_solenoid_tx.jl`)

A separate optimizer for a solenoid **transmit** coil: 244 mm diameter,
at most 60 cm long, B1 uniformity over a 20 cm diameter spherical FOV.
`graded_solenoid.jl` adds `GradedSolenoid`, a helix with tighter pitch at the
ends, `z(u) = (L/2)·[(1−α)u + α·sin(πu/2)]`; α = 0 is the uniform-pitch
`Solenoid`.

| Parameter | Range |
|-----------|-------|
| Winding length L | 20 cm to 60 cm minus the wire diameter |
| Turns N | 4–30 (`MAX_TURNS`) |
| Pitch grading α | 0–0.8 |
| Conductor | 16 AWG, 14 AWG (14 AWG is the largest practical gauge) |

**Uniformity:** B1 is the field component perpendicular to B0 (B0 along x).
The spec is peak-to-peak over the sphere, `(max − min)/mean ≤ 10%`.
The volume-weighted CV is reported too. The sphere's equator is 22 mm from
the winding, so the ripple from discrete turns matters as much as the
end fall-off does.

**SNR:** the mean B1 over the FOV divided by the noise of `R_AC + R_cap + R_sample`,
where `R_cap = ωL/Q_cap` is the loss of the tuning capacitors and `R_sample`
is the 36-week head at the coil centre (as in `analyze_coil`). The transmit
efficiency `B1+/√P` ranks designs the same way.

**Constraints:**
- Wire gap ≥ 1 wire diameter (and ≥ 2 mm). The proximity model needs pitch ≥ 2d.
- Distributed capacitors: the coil is split into K sections. K is the smallest
  number for which each section (inductance L/K, Medhurst capacitance of a coil
  of length L/K) self-resonates above 2·f0 and holds ≤ λ/20 of wire. At most
  one capacitor per turn, and at most `MAX_CAPS` = 7 series capacitors in
  total, the feed-point one included. This is a lumped heuristic.

**Selection:** among designs that meet the spec and are within 2% of the
best SNR, it picks the one with the fewest capacitors, then the most margin
below the spec (lowest peak-to-peak), then the fewest turns. The highest-SNR
design always sits right at the limit, which leaves nothing for winding errors.
It prints a build sheet with turn positions, capacitor values and breaks,
and the power, current and voltage for a 1 ms hard 90° pulse.

Capacitor breaks are placed at equal wire length, every N/K turns, so they fall
at different angles around the coil (for example, turn 4 at 103°). Equal
sections match the model's section limits and share the coil voltage equally.

**Winding export (optional):** with `SAVE_WINDING=1` the chosen design is also
written to `solenoid/build/` (or `BUILD_DIR`) as two CSV files:
- `tx_N…_winding.csv`: the wire centreline in 1° steps, with columns
  turn, theta_deg, x_mm, y_mm, z_mm, wire_m (length from the start) and section.
- `tx_N…_capacitors.csv`: the two winding terminals, each break in the winding
  (turn, angle, x/y/z, wire length from the start), and the feed capacitor,
  with capacitance and the voltage across each during a 1 ms 90° pulse.

Coordinates are in mm from the coil centre: z along the coil axis, x along B0.
The winding starts at x = R, y = 0, z = −L/2 and turns counter-clockwise seen
from +z.

**Figures:**
1. SNR vs B1 peak-to-peak for every design, one panel per wire, with the Pareto front.
2. SNR and peak-to-peak over (L, N) at the recommended wire and α.
3. The recommended design: B1 deviation maps, axial profiles, turn pitch.
   Also a 3D view (winding, capacitor breaks, FOV sphere, B1+ on two planes;
   interactive in GLMakie) and B1+ heatmaps in three orthogonal planes with
   ±5% contours. Both are in µT per √W of input power, drawn by `viz_tx.jl`,
   which follows `BiotSavartRF/examples/viz_helpers.jl`.
4. Sensitivity: each parameter (N, L, α, wire gauge) varied alone around the
   recommended design, showing SNR, peak-to-peak and capacitors needed.
5. Best SNR in spec vs the number of capacitors allowed (a second search;
   set `CAP_SWEEP = false` to skip it).

**Not modelled:** the neonate's body (only the head loads the coil), the
capacitive E-field, solder and former losses, and the RF shield.

```bash
julia --project=. -t auto solenoid/optimize_solenoid_tx.jl          # GLMakie windows
HEADLESS=1 julia --project=. -t auto solenoid/optimize_solenoid_tx.jl  # PNGs in solenoid/figures/
SAVE_WINDING=1 julia --project=. -t auto solenoid/optimize_solenoid_tx.jl  # also write the winding CSVs
```
On 4 threads the main search takes about 1 min and the capacitor sweep about 2.5 min.
