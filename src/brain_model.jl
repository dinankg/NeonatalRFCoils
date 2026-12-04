"""
Neonatal brain geometry model.

Provides age-parameterized head and brain dimensions from published
normative data, from 24 weeks gestational age (GA) to 12 months postnatal.

Primary references:
  - Lindner et al. (2015): neonatal head circumference and brain volume vs GA
  - Makropoulos et al. (2016): dHCP atlas morphometrics
  - Knickmeyer et al. (2008): postnatal brain volume growth (0-2 years)
  - WHO head circumference charts (postnatal 0-12 months)

Geometry: prolate ellipsoid (good first-order approximation for coil sizing)
  - AP (anterior-posterior) axis = longest
  - LR (left-right) axis ~ 0.85 × AP
  - SI (superior-inferior) axis ~ 0.80 × AP
"""

import BiotSavartRF: Grid3D, make_grid_3d

# ── Tissue type enum ──────────────────────────────────────────────────────────
@enum TissueType CSF GrayMatter WhiteMatter Skull ScalpTissue Background

# ── Age handling ──────────────────────────────────────────────────────────────
"""
    NeonatalBrain

Age-parameterized neonatal brain model.

# Fields
- `gestational_age_weeks` : gestational age at birth [weeks, 24–44]
- `postnatal_age_weeks`   : postnatal age [weeks, 0–52]; 0 = at birth
- `corrected_age_weeks`   : gestational + postnatal age (used for sizing)

# Computed geometry (prolate ellipsoid)
- `head_ap_m`  : head AP diameter [m]
- `head_lr_m`  : head LR diameter [m]
- `head_si_m`  : head SI diameter [m]
- `brain_ap_m` : brain AP diameter [m] (head - 2×skull - 2×scalp)
- `skull_thickness_m` : average skull thickness [m]
- `scalp_thickness_m` : scalp thickness [m]
"""
struct NeonatalBrain
    gestational_age_weeks :: Float64
    postnatal_age_weeks   :: Float64
    corrected_age_weeks   :: Float64
    # Head outer dimensions (ellipsoid semi-axes)
    head_ap_m             :: Float64
    head_lr_m             :: Float64
    head_si_m             :: Float64
    # Brain dimensions (inside skull)
    brain_ap_m            :: Float64
    brain_lr_m            :: Float64
    brain_si_m            :: Float64
    # Tissue thicknesses
    skull_thickness_m     :: Float64
    scalp_thickness_m     :: Float64
end

function NeonatalBrain(; gestational_age_weeks=40.0, postnatal_age_weeks=0.0)
    ga  = Float64(gestational_age_weeks)
    pna = Float64(postnatal_age_weeks)
    ca  = ga + pna  # corrected age in weeks

    # Head circumference [cm] from normative data
    # Preterm (24–42 weeks): Lindner et al. 2015 regression
    # Postnatal (0–52 weeks postnatal = 40–92 corrected): WHO + Knickmeyer
    hc_cm = head_circumference_cm(ca)

    # From head circumference, estimate AP diameter
    # For a prolate ellipsoid: HC ≈ π * (a + b) * (1 + 3h/(10+√(4-3h)))
    # where h = (a-b)²/(a+b)², a=AP/2, b=LR/2
    # Approximate: AP ≈ HC / (π * 0.95)  [empirical factor for neonatal head shape]
    head_ap = hc_cm / (π * 0.95) / 100  # meters

    # LR and SI as fractions of AP (from atlas measurements)
    # Preterm: more spherical; term+: more elongated
    lr_frac = 0.82 + 0.03 * min((ca - 24) / 20, 1.0)   # 0.82–0.85
    si_frac = 0.78 + 0.04 * min((ca - 24) / 20, 1.0)   # 0.78–0.82
    head_lr = head_ap * lr_frac
    head_si = head_ap * si_frac

    # Skull and scalp thickness [m] — increases with age
    skull_t = skull_thickness_m(ca)
    scalp_t = 0.003  # ~3 mm scalp, relatively constant

    # Brain dimensions = head - 2*(skull + scalp + CSF rim)
    csf_rim = 0.002  # ~2 mm subarachnoid CSF layer
    offset  = skull_t + scalp_t + csf_rim
    brain_ap = max(head_ap - 2*offset, head_ap * 0.7)
    brain_lr = max(head_lr - 2*offset, head_lr * 0.7)
    brain_si = max(head_si - 2*offset, head_si * 0.7)

    NeonatalBrain(ga, pna, ca,
                  head_ap, head_lr, head_si,
                  brain_ap, brain_lr, brain_si,
                  skull_t, scalp_t)
end

# ── Normative data functions ──────────────────────────────────────────────────

"""
    head_circumference_cm(corrected_age_weeks) -> Float64

Head circumference [cm] as a function of corrected age [weeks].
Covers 24–92 weeks corrected age (preterm through 12 months postnatal).
"""
function head_circumference_cm(ca::Float64)
    if ca < 24
        return 20.0  # very preterm floor
    elseif ca <= 42
        # Preterm: approximately linear 1 cm/week (Lindner 2015)
        return 20.0 + (ca - 24) * 1.0
    else
        # Postnatal: WHO chart approximation (slowing growth)
        pna = ca - 40  # postnatal weeks
        return 34.0 + 7.0 * (1 - exp(-pna / 20))  # 34 cm at term → ~41 cm at 1 year
    end
end

"""
    skull_thickness_m(corrected_age_weeks) -> Float64

Average skull thickness [m]. Increases from ~1 mm preterm to ~4 mm at 1 year.
"""
function skull_thickness_m(ca::Float64)
    # ~1 mm at 24 weeks, ~2 mm at term, ~4 mm at 1 year
    return clamp(0.001 + (ca - 24) * 0.00012, 0.001, 0.005)
end

# ── Convenience accessors ─────────────────────────────────────────────────────

"""
    head_dimensions(brain) -> NamedTuple

Head outer semi-axes (a, b, c) in meters and centimeters.
"""
function head_dimensions(b::NeonatalBrain)
    (ap_m=b.head_ap_m, lr_m=b.head_lr_m, si_m=b.head_si_m,
     ap_cm=b.head_ap_m*100, lr_cm=b.head_lr_m*100, si_cm=b.head_si_m*100)
end

"""
    head_circumference(brain) -> Float64

Head circumference [cm].
"""
head_circumference(b::NeonatalBrain) = head_circumference_cm(b.corrected_age_weeks)

"""
    brain_volume(brain) -> Float64

Approximate brain volume [cm³] = (4/3)π * a*b*c for the brain ellipsoid.
"""
function brain_volume(b::NeonatalBrain)
    a = b.brain_ap_m/2; bc = b.brain_lr_m/2; c = b.brain_si_m/2
    return (4/3) * π * a * bc * c * 1e6  # cm³
end

"""
    age_label(brain) -> String

Human-readable age label, e.g. "32w GA" or "40w GA + 8w postnatal (term+8w)".
"""
function age_label(b::NeonatalBrain)
    if b.postnatal_age_weeks < 1
        return "$(round(b.gestational_age_weeks, digits=1))w GA"
    else
        m = round(Int, b.postnatal_age_weeks / 4.33)
        return "$(round(b.gestational_age_weeks,digits=0))w GA + $(round(b.postnatal_age_weeks,digits=0))w (~$(m)mo postnatal)"
    end
end

function Base.show(io::IO, b::NeonatalBrain)
    println(io, "─"^52)
    println(io, "  NeonatalBrain — $(age_label(b))")
    println(io, "─"^52)
    println(io, "  Head circumference: $(round(head_circumference(b), digits=1)) cm")
    println(io, "  Head (AP×LR×SI):    $(round(b.head_ap_m*100,digits=1)) × $(round(b.head_lr_m*100,digits=1)) × $(round(b.head_si_m*100,digits=1)) cm")
    println(io, "  Brain (AP×LR×SI):   $(round(b.brain_ap_m*100,digits=1)) × $(round(b.brain_lr_m*100,digits=1)) × $(round(b.brain_si_m*100,digits=1)) cm")
    println(io, "  Brain volume:       $(round(brain_volume(b), digits=1)) cm³")
    println(io, "  Skull thickness:    $(round(b.skull_thickness_m*1000, digits=2)) mm")
    print(io,   "─"^52)
end

# ── 3D voxel masks ────────────────────────────────────────────────────────────

"""
    tissue_mask(brain, grid::Grid3D) -> Array{TissueType, 3}

Return a 3D array classifying each voxel as CSF, GrayMatter, WhiteMatter,
Skull, ScalpTissue, or Background.

The model uses concentric ellipsoidal shells:
  r > 1.0              → Background
  0.95 < r ≤ 1.0       → Scalp
  skull_frac < r ≤ 0.95 → Skull
  csf_frac < r ≤ skull  → CSF (subarachnoid space + ventricles approximation)
  wm_frac < r ≤ csf     → Gray matter
  r ≤ wm_frac           → White matter

where r is the normalised ellipsoidal radius (1 = head surface).
"""
function tissue_mask(b::NeonatalBrain, grid::Grid3D)
    # Semi-axes of head ellipsoid
    a  = b.head_ap_m / 2  # AP
    bc = b.head_lr_m / 2  # LR
    c  = b.head_si_m / 2  # SI

    # Radial fractions for each tissue boundary
    scalp_frac = 1.0 - b.scalp_thickness_m / (a)
    skull_frac = scalp_frac - b.skull_thickness_m / a
    csf_frac   = skull_frac - 0.002 / a   # 2 mm CSF rim

    # WM fraction depends on myelination (increases with age)
    # Preterm: very little WM signal; term+: substantial WM core
    wm_frac_center = 0.35 + 0.20 * min((b.corrected_age_weeks - 24) / 52, 1.0)

    nx, ny, nz = length(grid.xs), length(grid.ys), length(grid.zs)
    mask = fill(Background, nx, ny, nz)

    for k in 1:nz, j in 1:ny, i in 1:nx
        x, y, z = grid.xs[i], grid.ys[j], grid.zs[k]
        # Normalised ellipsoidal radius
        r = sqrt((x/a)^2 + (y/bc)^2 + (z/c)^2)

        if r > 1.0
            mask[i,j,k] = Background
        elseif r > scalp_frac
            mask[i,j,k] = ScalpTissue
        elseif r > skull_frac
            mask[i,j,k] = Skull
        elseif r > csf_frac
            mask[i,j,k] = CSF
        elseif r > wm_frac_center
            mask[i,j,k] = GrayMatter
        else
            mask[i,j,k] = WhiteMatter
        end
    end
    return mask
end

"""
    brain_mask(brain, grid::Grid3D) -> BitArray{3}

Boolean mask: true inside the brain (GM + WM + CSF), false outside.
"""
function brain_mask(b::NeonatalBrain, grid::Grid3D)
    mask = tissue_mask(b, grid)
    return mask .!= Background .&& mask .!= Skull .&& mask .!= ScalpTissue
end

export NeonatalBrain, TissueType, CSF, GrayMatter, WhiteMatter, Skull, ScalpTissue, Background
export head_dimensions, head_circumference, brain_volume, age_label
export tissue_mask, brain_mask
