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
| Clearance (head-to-coil gap) | 10–30 mm |
| Number of turns | 4–14 |
| Turn-to-turn insulation | 0.05–0.30 mm |

Wire diameter fixed at 1.5 mm (AWG 15).

**Constraints:**
- Radius > head LR/2 + 8 mm minimum clearance
- SRF > 3 × f0 (lumped-element regime)
- Winding physically feasible (turn spacing > wire diameter)

**Figure of Merit:**
```
FOM = √(SNR_GM × Uniformity)
```
where `Uniformity = 1 - CV(B1)` over the brain volume.

## Run

```julia
using NeonatalRFCoils, LowFieldRFCoils, BiotSavartRF, LinearAlgebra, GLMakie
include("solenoid/optimize_solenoid.jl")
```
