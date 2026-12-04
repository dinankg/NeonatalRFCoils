"""
Coil design helpers specific to neonatal head geometry.
Suggests coil dimensions based on brain model and design goals.
"""

"""
    solenoid_for_head(brain; clearance=0.015, n_turns=8,
                      wire_diameter=1.291e-3, insulation=0.1e-3) -> Solenoid

Design a solenoid coil sized for the given neonatal brain model.

The solenoid axis is SI (z). Its radius = head_ap/2 + clearance, so that the
circular winding clears the head along its widest in-plane axis (AP; the LR
gap is larger by (head_ap − head_lr)/2).
The length is n_turns × pitch (it is not set from the head).

# Arguments
- `clearance`     : gap between the AP head surface and the winding centreline [m]
- `n_turns`       : number of turns
- `wire_diameter` : wire diameter [m]
- `insulation`    : insulation thickness [m]
"""
function solenoid_for_head(brain::NeonatalBrain;
                            clearance=0.015,
                            n_turns=8,
                            wire_diameter=1.291e-3,
                            insulation=0.1e-3)
    radius = brain.head_ap_m / 2 + clearance
    coil   = Solenoid(radius=radius, n_turns=n_turns,
                      wire_diameter=wire_diameter,
                      insulation=insulation)
    println("Solenoid for $(age_label(brain)):")
    println("  Radius: $(round(radius*100, digits=1)) cm  " *
            "Length: $(round(coil_length(coil)*100, digits=1)) cm  " *
            "Clearance: $(round(clearance*1000, digits=1)) mm")
    w = winding_check(coil)
    println("  $(w.note)")
    return coil
end

"""
    surface_coil_for_head(brain; depth_target=0.02, n_turns=4,
                           wire_diameter=1.0e-3, insulation=0.08e-3) -> MultiTurnSurface

Design a surface coil for a given depth target into the neonatal brain.

Optimal surface coil radius ≈ depth_target for maximum SNR at depth.
r_outer is set to give n_turns with the specified wire pitch.
"""
function surface_coil_for_head(brain::NeonatalBrain;
                                depth_target=0.02,
                                n_turns=4,
                                wire_diameter=1.0e-3,
                                insulation=0.08e-3)
    r_inner = depth_target * 0.3   # small inner radius
    p       = wire_diameter + 2*insulation
    r_outer = r_inner + n_turns * p + 0.002  # 2 mm margin

    # Check it fits on the head
    max_r = brain.head_lr_m / 2
    if r_outer > max_r * 0.8
        @warn "Surface coil r_outer=$(round(r_outer*100,digits=1))cm may be too large " *
              "for head LR=$(round(brain.head_lr_m*100,digits=1))cm"
    end

    coil = MultiTurnSurface(r_inner=r_inner, r_outer=r_outer, n_turns=n_turns,
                             wire_diameter=wire_diameter, insulation=insulation)
    println("Surface coil for $(age_label(brain)) targeting $(round(depth_target*1000,digits=1))mm depth:")
    println("  r_inner=$(round(r_inner*100,digits=2))cm  r_outer=$(round(r_outer*100,digits=2))cm")
    w = winding_check(coil)
    println("  $(w.note)")
    return coil
end

"""
    recommended_coil(brain, f0; coil_type=:solenoid) -> coil, circuit_params

Recommend a coil design for the given brain and frequency, with circuit params.
"""
function recommended_coil(brain::NeonatalBrain, f0::Float64;
                           coil_type=:solenoid)
    if coil_type == :solenoid
        coil = solenoid_for_head(brain)
    else
        coil = surface_coil_for_head(brain)
    end
    cp = circuit_params(coil, f0)
    println("\nCircuit parameters:")
    println(cp)
    println("\n$(self_resonance_warning(coil, f0))")
    return coil, cp
end

export solenoid_for_head, surface_coil_for_head, recommended_coil
