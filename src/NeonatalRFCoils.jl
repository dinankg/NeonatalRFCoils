"""
    NeonatalRFCoils

RF coil design and analysis for neonatal MRI (premature to 1 year).

# Modules
- `BrainModel`      : age-parameterized neonatal brain geometry (ellipsoidal and atlas-based)
- `TissueProperties`: dielectric properties of neonatal tissues (Gabriel 4-Cole-Cole model)
- `CoilDesign`      : coil geometry helpers specific to neonatal head sizes
- `SNRAnalysis`     : SNR and SAR maps over the neonatal brain model

# Workflow
```julia
using NeonatalRFCoils

# 1. Build a brain model for a 32-week GA premature infant
brain = NeonatalBrain(gestational_age_weeks=32)

# 2. Get tissue properties at 5.8 MHz
tp = tissue_properties(brain, 5.8e6)

# 3. Design a solenoid sized for this head
coil = solenoid_for_head(brain; clearance=0.01, n_turns=8, wire_diameter=1.5e-3)

# 4. Full SNR and SAR analysis
results = analyze_coil(coil, brain, 5.8e6)
```
"""
module NeonatalRFCoils

using LinearAlgebra
using StaticArrays
using BiotSavartRF
using LowFieldRFCoils

include("brain_model.jl")
include("tissue_properties.jl")
include("coil_design.jl")
include("snr_analysis.jl")

export
    # Brain model
    NeonatalBrain, BrainGeometry,
    head_dimensions, brain_volume, head_circumference,
    brain_mask, tissue_mask, age_label,
    # Tissue properties
    TissueProperties, TissueType,
    tissue_properties, cole_cole,
    conductivity, permittivity, dielectric_properties,
    CSF, GrayMatter, WhiteMatter, Skull, ScalpTissue,
    # Coil design helpers
    solenoid_for_head, surface_coil_for_head,
    coil_clearance, recommended_coil,
    # SNR / SAR analysis
    analyze_coil, CoilAnalysisResult,
    snr_map, sar_map_brain, mean_snr, peak_sar,
    snr_comparison

end
