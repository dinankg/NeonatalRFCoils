using Test
using LinearAlgebra
using NeonatalRFCoils
using LowFieldRFCoils
using BiotSavartRF

@testset "NeonatalRFCoils" begin

    f0 = 5.8e6

    # ── Brain model ───────────────────────────────────────────────────────────
    @testset "NeonatalBrain" begin
        b_pt  = NeonatalBrain(gestational_age_weeks=28)  # preterm
        b_term = NeonatalBrain(gestational_age_weeks=40) # term
        b_6mo  = NeonatalBrain(gestational_age_weeks=40, postnatal_age_weeks=26)

        # Head grows with age
        @test head_circumference(b_pt) < head_circumference(b_term)
        @test head_circumference(b_term) < head_circumference(b_6mo)

        # Brain volume grows
        @test brain_volume(b_pt) < brain_volume(b_term)
        @test brain_volume(b_term) < brain_volume(b_6mo)

        # Reasonable ranges
        @test 20 < head_circumference(b_pt)   < 35
        @test 30 < head_circumference(b_term) < 40
        @test brain_volume(b_term) > 200  # cm³
    end

    # ── Tissue properties ─────────────────────────────────────────────────────
    @testset "TissueProperties" begin
        b = NeonatalBrain(gestational_age_weeks=40)

        # CSF most conductive
        σ_csf = conductivity(CSF, f0, 40.0)
        σ_gm  = conductivity(GrayMatter, f0, 40.0)
        σ_wm  = conductivity(WhiteMatter, f0, 40.0)
        @test σ_csf > σ_gm > 0
        @test σ_gm  > σ_wm

        # Preterm WM more conductive than term (less myelin)
        σ_wm_pt   = conductivity(WhiteMatter, f0, 28.0)
        σ_wm_term = conductivity(WhiteMatter, f0, 40.0)
        @test σ_wm_pt > σ_wm_term

        # All tissue_properties returns all tissue types
        tp = tissue_properties(b, f0)
        @test length(tp) == 5
    end

    # ── Coil design ───────────────────────────────────────────────────────────
    @testset "Coil design" begin
        b    = NeonatalBrain(gestational_age_weeks=32)
        coil = solenoid_for_head(b; clearance=0.012, n_turns=6, wire_diameter=1.5e-3)
        @test coil.radius > b.head_lr_m / 2  # coil outside head
        p = circuit_params(coil, f0)
        @test p.Q0 > 0
        @test p.srf > f0
    end

    # ── Tissue mask ───────────────────────────────────────────────────────────
    @testset "Tissue mask" begin
        b    = NeonatalBrain(gestational_age_weeks=40)
        grid = make_grid_3d((-0.06,0.06), (-0.06,0.06), (-0.06,0.06), n=10)
        mask = tissue_mask(b, grid)
        @test size(mask) == (10,10,10)
        # Center voxel should be WM or GM
        ctr = mask[5,5,5]
        @test ctr ∈ (GrayMatter, WhiteMatter, CSF)
        # Corner voxel should be Background
        @test mask[1,1,1] == Background
    end

    # ── Full analysis ─────────────────────────────────────────────────────────
    @testset "CoilAnalysis" begin
        b    = NeonatalBrain(gestational_age_weeks=40)
        coil = solenoid_for_head(b; n_turns=6, wire_diameter=1.5e-3)
        r    = analyze_coil(coil, b, f0; n_grid=8)
        @test mean_snr(r, tissue=GrayMatter) > 0
        @test peak_sar(r) > 0
        @test size(r.b1_map) == (8,8,8)
    end

end
