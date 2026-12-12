//! VST-Native Hybrid & Surreal Showcase Presets (`src/preset_bank.rs`).
//!
//! All realistic physical instruments (Clarinet, Cornet, Flute, Cello, Marimba,
//! Carillon, Lyre, Whoopee Flatulophone, Crystal Singing Bowl, Concert Grand Piano,
//! Concert Classical Guitar, Ceramic Ocarina, Vibraphone, Tuning Fork, Crash Cymbal,
//! Concert Snare, and Timpani) are exported directly from `~/mesh` as real `.meshvst`
//! files with their full 3D FDTD Body IRs, Bridge Admittance modes, and Reflection FIRs.
//!
//! This module appends VST-native multi-layer hybrids and surreal/impossible instruments
//! built on top of the real Mesh presets.

use crate::preset::{
    ArticulationMode, BowedStringPreset, BridgeAdmittanceModePreset, BridgeAdmittancePreset,
    InstrumentKind, LayerPreset, MeshAcousticPreset, PresetFxDefaults, PresetMacroDefaults,
    SoundboxPreset, StringMaterialId,
};

/// Builds VST-native multi-layer hybrid and surreal presets appended after the real `.meshvst` files.
pub fn build_v3_showcase_presets(base_presets: &[MeshAcousticPreset]) -> Vec<MeshAcousticPreset> {
    let mut out = Vec::with_capacity(2);

    // 1. Ethereal Cello + Crystal Singing Bowl + Bronze Lyre (3-Layer Stacked Hybrid)
    {
        let cello = base_presets
            .iter()
            .find(|x| x.instrument_kind == InstrumentKind::BowedString)
            .cloned();
        let bowl = base_presets
            .iter()
            .find(|x| x.rim_singing.is_some())
            .cloned();
        let lyre = base_presets
            .iter()
            .find(|x| x.id == "soundbox_bronze_lyre")
            .cloned();

        if let Some(mut p) = cello {
            p.id = "18_ethereal_cello_bowl_harp_hybrid".to_string();
            p.name = "Ethereal Cello + Crystal Bowl + Lyre (3-Layer)".to_string();
            p.category = "Hybrid".to_string();
            p.description = "3-Layer cinematic hybrid combining the real 3D Cremonese Cello (center), Crystal Singing Bowl (+12 st, left), and Bronze Soundbox Lyre (right) with Chorus & Shimmer Reverb.".to_string();
            p.tags = vec!["hybrid".into(), "cinematic".into(), "3-layer".into(), "pad".into()];
            if let Some(bowl_src) = bowl {
                let mut l2 = LayerPreset::from_preset(&bowl_src, 0.45, -0.35, 12);
                l2.damping = 1.4;
                p.extra_layers.push(l2);
            }
            if let Some(lyre_src) = lyre {
                let mut l3 = LayerPreset::from_preset(&lyre_src, 0.50, 0.35, 0);
                l3.brightness = 0.25;
                p.extra_layers.push(l3);
            }
            p.default_macros = Some(PresetMacroDefaults {
                breath_drive: 0.92,
                embouchure_brightness: 0.12,
                bell_damping: 1.25,
                vibrato_depth: 0.28,
                vibrato_rate_hz: 5.2,
                reverb_mix: 0.38,
                attack_ms: 28.0,
                release_ms: 480.0,
            });
            p.default_fx = Some(PresetFxDefaults {
                chorus_on: true,
                chorus_rate_hz: 0.55,
                chorus_depth: 0.45,
                chorus_mix: 0.28,
                reverb_on: true,
                shimmer_amount: 0.65,
                shimmer_interval: 0, // +12 st
                widener_on: true,
                widener_width: 1.32,
                ..PresetFxDefaults::default()
            });
            out.push(p);
        }
    }

    // 2. Glass Leviathan Sub-Contrabass (Surreal / Physically Impossible)
    {
        let mut p = MeshAcousticPreset {
            version: 3,
            id: "19_glass_leviathan_sub_contrabass".to_string(),
            name: "Glass Leviathan Sub-Contrabass".to_string(),
            category: "Surreal".to_string(),
            description: "Physically impossible 4.5-meter cryogenic quartz-glass sub-contrabass with extreme inharmonicity, glassy alien overtones, and sub-octave shimmer.".to_string(),
            source_mesh_node: Some("glass_leviathan".to_string()),
            preview_png_base64: None,
            instrument_kind: InstrumentKind::BowedString,
            wind: None,
            bowed: Some(BowedStringPreset {
                material: StringMaterialId::Steel,
                length_m: 3.80,
                diameter_mm: 4.2,
                tension_n: 340.0,
                open_fundamental_hz: 36.71, // D1
                wave_impedance_z0: 1.45,
                inharmonicity_b: 0.0085,
                intrinsic_q: 2600.0,
                brightness: 0.92,
                default_bow_velocity_mps: 0.24,
                default_bow_force_n: 4.5,
                bow_beta: 0.072,
                bow_ribbon_width_m: 0.018,
                soundbox: Some(SoundboxPreset {
                    has_hollow_cavity: true,
                    cavity_volume_litres: 640.0,
                    port_count: 1,
                    port_radius_mm: Some(65.0),
                    port_length_mm: Some(18.0),
                    top_plate_thickness_mm: Some(5.0),
                    helmholtz_hz: Some(42.0),
                    helmholtz_q: 14.0,
                    top_plate_hz: 118.0,
                    body_mode_hz: 265.0,
                    dipole_cancel_hz: 520.0,
                    dipole_cancel_db: -4.0,
                    bridge_hill_hz: 2950.0,
                    bridge_hill_gain_db: 5.5,
                    radiation_gain: 1.25,
                }),
            }),
            modal: None,
            string: None,
            body_ir: None,
            membrane: None,
            nonlinear_plate: None,
            rim_singing: None,
            string_bank: Vec::new(),
            bridge_admittance: Some(BridgeAdmittancePreset {
                body_id: "glass_leviathan_bridge".to_string(),
                signature: "glass_leviathan_bridge".to_string(),
                base_mobility_m_per_ns: 0.002,
                modes: vec![
                    BridgeAdmittanceModePreset { freq_hz: 55.0, q: 16.0, admittance_gain: 0.08, mobility_m_per_ns: 0.004 },
                    BridgeAdmittanceModePreset { freq_hz: 164.0, q: 22.0, admittance_gain: 0.06, mobility_m_per_ns: 0.003 },
                    BridgeAdmittanceModePreset { freq_hz: 512.0, q: 28.0, admittance_gain: 0.05, mobility_m_per_ns: 0.0025 },
                    BridgeAdmittanceModePreset { freq_hz: 1420.0, q: 32.0, admittance_gain: 0.04, mobility_m_per_ns: 0.002 },
                ],
            }),
            voicing: None,
            default_articulation: Some(ArticulationMode::Bow),
            keyswitches: Vec::new(),
            performance: None,
            tags: vec!["surreal".into(), "impossible".into(), "glass".into(), "sub".into(), "sci-fi".into()],
            layer1_enabled: true,
            layer1_muted: false,
            layer1_solo: false,
            layer1_volume: 1.0,
            layer1_pan: 0.0,
            layer1_transpose: 0,
            extra_layers: Vec::new(),
            default_macros: Some(PresetMacroDefaults {
                breath_drive: 1.15,
                embouchure_brightness: 0.22,
                bell_damping: 1.45,
                vibrato_depth: 0.15,
                vibrato_rate_hz: 3.8,
                reverb_mix: 0.34,
                attack_ms: 35.0,
                release_ms: 620.0,
            }),
            default_fx: Some(PresetFxDefaults {
                dist_on: true,
                dist_mode: 0, // Tube warmth
                dist_drive: 0.28,
                dist_tone: 0.72,
                dist_mix: 0.32,
                reverb_on: true,
                shimmer_amount: 0.48,
                shimmer_interval: 2, // -12 st sub-octave shimmer
                widener_on: true,
                widener_width: 1.28,
                widener_bass_mono_hz: 95.0,
                ..PresetFxDefaults::default()
            }),
        };
        // Borrow the cello's 3D body IR if available so even the surreal sub-contrabass has rich 3D body resonance
        if let Some(cello) = base_presets.iter().find(|x| x.instrument_kind == InstrumentKind::BowedString) {
            p.body_ir = cello.body_ir.clone();
        }
        out.push(p);
    }

    out
}
