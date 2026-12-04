# Neonatal RF coil design example
# Compares coil designs across different gestational ages

using NeonatalRFCoils
using LowFieldRFCoils
using BiotSavartRF
using LinearAlgebra
using GLMakie

f0 = 5.8e6   # 136 mT proton Larmor (~low-field neonatal MRI)

# ── 1. Brain models at different ages ─────────────────────────────────────────
ages = [
    NeonatalBrain(gestational_age_weeks=28),   # very preterm
    NeonatalBrain(gestational_age_weeks=32),   # moderate preterm
    NeonatalBrain(gestational_age_weeks=40),   # term
    NeonatalBrain(gestational_age_weeks=40, postnatal_age_weeks=26),  # 6 months
]

println("── Neonatal Brain Models ──")
for b in ages
    println(b)
    println()
end

# ── 2. Tissue properties vs frequency ─────────────────────────────────────────
println("── Tissue Properties at 5.8 MHz (term infant) ──")
term = ages[3]
dielectric_properties(term, f0)

# ── 3. Design solenoids for each age ──────────────────────────────────────────
println("\n── Solenoid Design by Age ──")
coils = [solenoid_for_head(b; clearance=0.012, n_turns=8,
                            wire_diameter=1.5e-3) for b in ages]
labels = [age_label(b) for b in ages]

# ── 4. Circuit parameters vs age ──────────────────────────────────────────────
println("\n── Circuit Parameters ──")
params = [circuit_params(c, f0) for c in coils]
for (lbl, p) in zip(labels, params)
    println("\n$lbl:")
    println("  L=$(round(p.L*1e6,digits=2))µH  R_ac=$(round(p.R_ac*1e3,digits=1))mΩ  Q=$(round(p.Q0,digits=0))  C_tune=$(round(p.C_tune,digits=1))pF")
end

# ── 5. Full analysis on the term brain ────────────────────────────────────────
println("\n── Full Analysis: Term Infant ──")
result = analyze_coil(coils[3], term, f0; n_grid=20)
println(result)

# ── 6. Plots ──────────────────────────────────────────────────────────────────

# Head size vs age
hcs  = head_circumference.(ages)
vols = brain_volume.(ages)
age_labels_short = ["28w GA", "32w GA", "40w GA", "40w+6mo"]

fig1 = Figure(size=(800, 380))
ax1 = Axis(fig1[1,1], xlabel="Age", ylabel="Head circumference [cm]",
           title="Neonatal head growth")
barplot!(ax1, 1:4, hcs, color=:royalblue)
ax1.xticks = (1:4, age_labels_short)

ax2 = Axis(fig1[1,2], xlabel="Age", ylabel="Brain volume [cm³]",
           title="Brain volume by age")
barplot!(ax2, 1:4, vols, color=:teal)
ax2.xticks = (1:4, age_labels_short)
display(GLMakie.Screen(), fig1)

# B1 and SAR cross-sections through term brain
mid = size(result.b1_map, 2) ÷ 2
b1_xz  = result.b1_map[:, mid, :]
sar_xz = result.sar_map[:, mid, :]
snr_xz = result.snr_map[:, mid, :]

xs_cm = result.grid.xs * 100
zs_cm = result.grid.zs * 100

fig2 = Figure(size=(1050, 380))
ax_b = Axis(fig2[1,1], xlabel="x [cm]", ylabel="z [cm]",
            title="|B1| [µT/A] — Term infant, solenoid", aspect=DataAspect())
hm1 = heatmap!(ax_b, xs_cm, zs_cm, b1_xz, colormap=:plasma)
Colorbar(fig2[1,1][1,2], hm1, label="µT/A")

ax_s = Axis(fig2[1,2], xlabel="x [cm]", ylabel="z [cm]",
            title="SAR [mW/kg] — XZ slice", aspect=DataAspect())
hm2 = heatmap!(ax_s, xs_cm, zs_cm, sar_xz*1e3, colormap=:hot)
Colorbar(fig2[1,2][1,2], hm2, label="mW/kg")

ax_n = Axis(fig2[1,3], xlabel="x [cm]", ylabel="z [cm]",
            title="Relative SNR — XZ slice", aspect=DataAspect())
hm3 = heatmap!(ax_n, xs_cm, zs_cm, snr_xz, colormap=:viridis)
Colorbar(fig2[1,3][1,2], hm3, label="Rel. SNR")
display(GLMakie.Screen(), fig2)

# Tissue conductivity vs frequency for term infant
freqs = range(1e6, 8e6, length=50)
σ_gm  = [conductivity(GrayMatter,  f, term.corrected_age_weeks) for f in freqs]
σ_wm  = [conductivity(WhiteMatter, f, term.corrected_age_weeks) for f in freqs]
σ_csf = [conductivity(CSF,         f, term.corrected_age_weeks) for f in freqs]

fig3 = Figure(size=(650, 380))
ax3 = Axis(fig3[1,1], xlabel="Frequency [MHz]", ylabel="σ [S/m]",
           title="Tissue conductivity vs frequency — Term infant")
lines!(ax3, collect(freqs)/1e6, σ_gm,  label="Gray matter",  linewidth=2, color=:royalblue)
lines!(ax3, collect(freqs)/1e6, σ_wm,  label="White matter", linewidth=2, color=:tomato)
lines!(ax3, collect(freqs)/1e6, σ_csf, label="CSF",          linewidth=2, color=:teal)
vlines!(ax3, [f0/1e6], color=:orange, linestyle=:dash, label="f₀")
axislegend(ax3)
display(GLMakie.Screen(), fig3)
