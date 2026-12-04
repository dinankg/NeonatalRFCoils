"""
Dielectric properties of neonatal brain tissues.

Uses the 4-Cole-Cole model from Gabriel et al. (1996) with
age-dependent corrections for neonatal water content and myelination.

References:
  - Gabriel S, Lau RW, Gabriel C (1996). The dielectric properties of
    biological tissues. Phys Med Biol 41:2271-2293.
  - Pethig R (1992). Dielectric properties of biological materials.
  - Tuch DS et al. (2001). Conductivity mapping of neonatal brain.

Frequency range: 1 MHz – 10 MHz (quasi-static regime for low-field MRI)
"""

"""
    TissueProperties

Electromagnetic properties of a tissue at a given frequency.

# Fields
- `tissue`       : TissueType enum
- `frequency_hz` : frequency [Hz]
- `conductivity` : σ [S/m]
- `permittivity` : ε_r (relative permittivity, dimensionless)
- `loss_tangent` : tan δ = σ/(ωε₀ε_r)
- `age_corrected`: whether neonatal correction was applied
"""
struct TissueProperties
    tissue        :: TissueType
    frequency_hz  :: Float64
    conductivity  :: Float64   # S/m
    permittivity  :: Float64   # relative (dimensionless)
    loss_tangent  :: Float64
    age_corrected :: Bool
end

function Base.show(io::IO, t::TissueProperties)
    println(io, "  $(t.tissue) @ $(round(t.frequency_hz/1e6, digits=2)) MHz:")
    println(io, "    σ = $(round(t.conductivity, digits=4)) S/m")
    println(io, "    εᵣ = $(round(t.permittivity, digits=1))")
    print(io,   "    tan δ = $(round(t.loss_tangent, digits=4))")
end

const ε₀ = 8.854187817e-12  # F/m

# ── Gabriel 4-Cole-Cole parameters ───────────────────────────────────────────
# Gabriel S, Lau RW, Gabriel C (1996) Phys Med Biol 41:2271 (Part III, Table 1),
# adult tissues; neonatal corrections are applied in `neonatal_correction`.
#
# NOTE ON UNITS: the published table gives τ₁ in ps, τ₂ in ns, τ₃ in µs and
# τ₄ in ms. All τ below are converted to SECONDS explicitly. (An earlier
# version scaled every τ by 1e-12, which pushed the β/α dispersions into the
# MHz band and inflated σ at 5.8 MHz by 2–4 orders of magnitude.)
#
# Tissue mapping: Skull → "Bone (Cortical)", Scalp → "Skin (Wet)".
const psec, nsec, µsec, msec = 1e-12, 1e-9, 1e-6, 1e-3

const GABRIEL_PARAMS = Dict(
    :csf => (
        ε_inf=4.0,
        Δε=[65.0,         40.0,         0.0,          0.0],
        τ =[7.958psec,      1.592nsec,      159.155µsec,    15.915msec],
        α =[0.10,         0.00,         0.00,         0.00],
        σ=2.0),

    :gray_matter => (
        ε_inf=4.0,
        Δε=[45.0,         400.0,        2.0e5,        4.5e7],
        τ =[7.958psec,      15.915nsec,     106.103µsec,    5.305msec],
        α =[0.10,         0.15,         0.22,         0.00],
        σ=0.02),

    :white_matter => (
        ε_inf=4.0,
        Δε=[32.0,         100.0,        4.0e4,        3.5e7],
        τ =[7.958psec,      7.958nsec,      53.052µsec,     7.958msec],
        α =[0.10,         0.10,         0.30,         0.02],
        σ=0.02),

    :skull => (     # Bone (Cortical)
        ε_inf=2.5,
        Δε=[10.0,         180.0,        5.0e3,        1.0e5],
        τ =[13.263psec,     79.577nsec,     159.155µsec,    15.915msec],
        α =[0.20,         0.20,         0.20,         0.00],
        σ=0.02),

    :scalp => (     # Skin (Wet)
        ε_inf=4.0,
        Δε=[39.0,         280.0,        3.0e4,        3.0e4],
        τ =[7.958psec,      79.577nsec,     1.592µsec,      1.592msec],
        α =[0.10,         0.00,         0.16,         0.20],
        σ=0.0004),
)

"""
    cole_cole(params, f) -> (σ, εᵣ)

Evaluate the 4-Cole-Cole model at frequency f [Hz].
Returns (conductivity [S/m], relative permittivity).
"""
function cole_cole(params::NamedTuple, f::Float64)
    ω = 2π * f
    ε_star = complex(params.ε_inf, 0.0)
    for n in 1:4
        params.Δε[n] == 0.0 && continue
        τ = params.τ[n]
        α = params.α[n]
        ε_star += params.Δε[n] / (1 + (im * ω * τ)^(1 - α))
    end
    # Add static conductivity contribution
    ε_star += params.σ / (im * ω * ε₀)
    εᵣ = real(ε_star)
    σ  = -imag(ε_star) * ω * ε₀
    return σ, εᵣ
end

# ── Neonatal age correction ───────────────────────────────────────────────────
"""
    neonatal_correction(tissue_key, corrected_age_weeks) -> scale factors

Apply age-dependent corrections to adult Gabriel parameters.

Key effects:
  1. Higher water content in preterm brain → higher conductivity and permittivity
  2. Less myelin in WM → WM properties closer to GM in preterm
  3. Thinner skull → lower skull resistance

Water content correction (Dobbing & Sands 1973):
  Preterm GM: ~90% water → σ scales up by ~1.3×
  Term GM:    ~82% water → ~1.1× adult
  Adult GM:   ~72% water → reference

Myelination correction (WM only):
  WM conductivity increases as myelination progresses
  (myelin is insulating; unmyelinated WM is more conductive)
"""
function neonatal_correction(tissue_key::Symbol, ca::Float64)
    # Myelination index: 0 = fully unmyelinated (preterm), 1 = adult-like
    myelin_idx = clamp((ca - 24) / 80, 0.0, 1.0)
    # Water content correction (preterm has ~90% water vs ~72% adult)
    water_excess = max(0.0, (90 - (72 + 18 * myelin_idx)) / 90)
    σ_scale  = 1.0 + water_excess * 0.5
    εᵣ_scale = 1.0 + water_excess * 0.3

    if tissue_key == :white_matter
        # Unmyelinated WM is more conductive — WM → GM conductivity
        σ_scale  *= (1.0 + (1.0 - myelin_idx) * 1.5)
        εᵣ_scale *= (1.0 + (1.0 - myelin_idx) * 0.5)
    elseif tissue_key == :skull
        # Thinner neonatal skull, more porous → slightly more conductive
        skull_maturity = clamp((ca - 24) / 60, 0.0, 1.0)
        σ_scale  = 1.0 + (1 - skull_maturity) * 0.5
        εᵣ_scale = 1.0
    end
    return σ_scale, εᵣ_scale
end

# ── Main interface ────────────────────────────────────────────────────────────
const TISSUE_KEY_MAP = Dict(
    CSF        => :csf,
    GrayMatter => :gray_matter,
    WhiteMatter=> :white_matter,
    Skull      => :skull,
    ScalpTissue=> :scalp,
)

"""
    tissue_properties(tissue::TissueType, f, corrected_age_weeks=40.0) -> TissueProperties

Electromagnetic properties of a neonatal tissue at frequency f [Hz] and age.
"""
function tissue_properties(tissue::TissueType, f::Float64,
                            corrected_age_weeks::Float64=40.0)
    tissue == Background && return TissueProperties(Background, f, 0.0, 1.0, 0.0, false)
    key    = TISSUE_KEY_MAP[tissue]
    params = GABRIEL_PARAMS[key]
    σ_a, εᵣ_a = cole_cole(params, f)
    σ_s, εᵣ_s = neonatal_correction(key, corrected_age_weeks)
    σ   = σ_a  * σ_s
    εᵣ  = εᵣ_a * εᵣ_s
    tan_δ = σ / (2π * f * ε₀ * εᵣ)
    TissueProperties(tissue, f, σ, εᵣ, tan_δ, true)
end

"""
    tissue_properties(brain::NeonatalBrain, f) -> Dict{TissueType, TissueProperties}

All tissue properties for a given brain model at frequency f.
"""
function tissue_properties(brain::NeonatalBrain, f::Float64)
    Dict(t => tissue_properties(t, f, brain.corrected_age_weeks)
         for t in [CSF, GrayMatter, WhiteMatter, Skull, ScalpTissue])
end

"""
    conductivity(tissue, f, age_weeks=40.0) -> Float64

Shorthand: conductivity [S/m] of a tissue at frequency f.
"""
conductivity(t::TissueType, f, age=40.0) = tissue_properties(t, Float64(f), Float64(age)).conductivity

"""
    permittivity(tissue, f, age_weeks=40.0) -> Float64

Shorthand: relative permittivity of a tissue at frequency f.
"""
permittivity(t::TissueType, f, age=40.0) = tissue_properties(t, Float64(f), Float64(age)).permittivity

"""
    dielectric_properties(brain, f) -> Nothing

Print a formatted table of all tissue properties for the brain at frequency f.
"""
function dielectric_properties(brain::NeonatalBrain, f::Float64)
    tp = tissue_properties(brain, f)
    println("─"^60)
    println("  Tissue Properties — $(age_label(brain)) @ $(round(f/1e6,digits=2)) MHz")
    println("─"^60)
    println("  $(rpad("Tissue",15)) $(lpad("σ [S/m]",10)) $(lpad("εᵣ",10)) $(lpad("tan δ",10))")
    println("  " * "─"^57)
    for t in [CSF, GrayMatter, WhiteMatter, Skull, ScalpTissue]
        p = tp[t]
        println("  $(rpad(string(t),15)) $(lpad(round(p.conductivity,digits=4),10)) " *
                "$(lpad(round(p.permittivity,digits=1),10)) $(lpad(round(p.loss_tangent,digits=4),10))")
    end
    println("─"^60)
end

export TissueProperties, tissue_properties, conductivity, permittivity, dielectric_properties
export cole_cole
