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
