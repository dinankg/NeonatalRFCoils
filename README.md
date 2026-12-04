# NeonatalRFCoils.jl

RF coil design and analysis for neonatal MRI — from 24 weeks gestational age
to 12 months postnatal.

## Structure

```
src/
├── brain_model.jl       ← age-parameterized head/brain geometry + tissue masks
├── tissue_properties.jl ← Gabriel 4-Cole-Cole dielectric model (neonatal-corrected)
├── coil_design.jl       ← coil sizing helpers for neonatal head dimensions
└── snr_analysis.jl      ← 3D SNR and SAR maps over brain model
```

## Dependencies

- [BiotSavartRF.jl](../BiotSavartRF) — Biot-Savart field computation
- [LowFieldRFCoils.jl](../LowFieldRFCoils) — coil geometry, circuit params, E-field

## Quick start

```julia
using NeonatalRFCoils, LowFieldRFCoils

f0    = 5.8e6   # 136 mT Larmor
brain = NeonatalBrain(gestational_age_weeks=32)
println(brain)

# Tissue properties
dielectric_properties(brain, f0)

# Design and analyze a solenoid
coil   = solenoid_for_head(brain; n_turns=8, wire_diameter=1.5e-3)
result = analyze_coil(coil, brain, f0; n_grid=20)
println(result)
```

## Brain model

Prolate ellipsoidal geometry parameterized by corrected age (GA + postnatal).
Concentric shell model: Scalp → Skull → CSF → Gray Matter → White Matter.

Tissue properties use the Gabriel et al. (1996) 4-Cole-Cole model with
neonatal corrections for:
- Higher water content in preterm brain (~90% at 24w vs ~72% adult)
- Reduced myelination (WM more conductive in preterm)
- Thinner, more porous skull

## Roadmap

- [ ] dHCP atlas segmentation loader (realistic geometry)
- [ ] Multi-channel coil arrays with decoupling
- [ ] Coil placement optimizer given anatomical mask
- [ ] B0 inhomogeneity estimation
