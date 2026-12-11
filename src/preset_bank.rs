//! Curated v3 Showcase Preset Bank (`src/preset_bank.rs`).
//!
//! Appends 10 new v3 acoustic, hybrid, and surreal showcase instruments on top of
//! the embedded `.meshvst` files, exercising every v3 DSP engine:
//!   - Unified 2x String Waveguide (Hunt–Crossley Felt Hammer, 2-Pol Pluck, Bowed)
//!   - Causal Reflection-Function FIR Helmholtz Cavity (Ceramic Ocarina)
//!   - High-Q Modal Percussion (Tibetan Singing Bowl, Precision Tuning Fork)
//!   - VK-Modal Nonlinear Plate (B20 Cast Bronze 18" Crash Cymbal)
//!   - Coupled 2D Membrane + 3D Air Cavity FDTD (Concert Snare, Copper Kettle Timpani)
//!   - 3-Layer Stacked Hybrid (Ethereal Cello + Singing Bowl + Lyre)
//!   - Surreal / Physically Impossible (Glass Leviathan Sub-Contrabass)

use crate::preset::{
    AcousticMaterialPreset, ArticulationMode, BoreShape, BowedStringPreset,
    BridgeAdmittanceModePreset, BridgeAdmittancePreset, InstrumentKind, LayerPreset,
    MembranePreset, MeshAcousticPreset, ModalBodyPreset, ModalRegime, ModalVoicePreset,
    NonlinearPlatePreset, PluckWaveguidePreset, PluckedStringPreset, PresetFxDefaults,
    PresetMacroDefaults, SoundboxPreset, StringMaterialId, WindBorePreset, WindExciter,
};

fn base_preset(
    id: &str,
    name: &str,
    category: &str,
    description: &str,
    kind: InstrumentKind,
    tags: &[&str],
) -> MeshAcousticPreset {
    MeshAcousticPreset {
        version: 3,
        id: id.to_string(),
        name: name.to_string(),
        category: category.to_string(),
        description: description.to_string(),
        source_mesh_node: Some(id.to_string()),
        preview_png_base64: None,
        instrument_kind: kind,
        wind: None,
        bowed: None,
        modal: None,
        string: None,
        body_ir: None,
        membrane: None,
        nonlinear_plate: None,
        rim_singing: None,
        string_bank: Vec::new(),
        bridge_admittance: None,
        voicing: None,
        default_articulation: None,
        keyswitches: Vec::new(),
        tags: tags.iter().map(|s| s.to_string()).collect(),
        layer1_enabled: true,
        layer1_muted: false,
        layer1_solo: false,
        layer1_volume: 1.0,
        layer1_pan: 0.0,
        layer1_transpose: 0,
        extra_layers: Vec::new(),
        default_macros: None,
        default_fx: None,
    }
}

fn make_soundbox(
    litres: f32,
    helmholtz_hz: Option<f32>,
    helmholtz_q: f32,
    top_plate_hz: f32,
    body_mode_hz: f32,
    dipole_cancel_hz: f32,
    dipole_cancel_db: f32,
    bridge_hill_hz: f32,
    bridge_hill_gain_db: f32,
    radiation_gain: f32,
) -> SoundboxPreset {
    SoundboxPreset {
        has_hollow_cavity: true,
        cavity_volume_litres: litres,
        port_count: 1,
        port_radius_mm: Some(45.0),
        port_length_mm: Some(12.0),
        top_plate_thickness_mm: Some(3.0),
        helmholtz_hz,
        helmholtz_q,
        top_plate_hz,
        body_mode_hz,
        dipole_cancel_hz,
        dipole_cancel_db,
        bridge_hill_hz,
        bridge_hill_gain_db,
        radiation_gain,
    }
}

fn make_bridge(id: &str, modes: &[(f32, f32, f32)]) -> BridgeAdmittancePreset {
    BridgeAdmittancePreset {
        body_id: id.to_string(),
        signature: id.to_string(),
        base_mobility_m_per_ns: 0.002,
        modes: modes
            .iter()
            .map(|&(freq_hz, q, admittance_gain)| BridgeAdmittanceModePreset {
                freq_hz,
                q,
                admittance_gain,
                mobility_m_per_ns: admittance_gain * 0.05,
            })
            .collect(),
    }
}

fn make_modal_body(
    regime: ModalRegime,
    fundamental_hz: f32,
    contact_duration_sec: f32,
    mat_label: &str,
    density: f32,
    modulus_gpa: f32,
    quality_q: f32,
    brightness: f32,
    strike_xi: f32,
    radiating_width_m: f32,
    modes: Vec<ModalVoicePreset>,
) -> ModalBodyPreset {
    ModalBodyPreset {
        fundamental_hz,
        overtone_ratio: 2.76,
        regime,
        material: AcousticMaterialPreset {
            label: mat_label.to_string(),
            density,
            modulus_gpa,
            quality_q,
            brightness,
        },
        contact_duration_sec,
        is_pluck: false,
        inharmonicity_b: 0.0,
        pluck_pos: 0.22,
        strike_xi,
        radiating_width_m,
        mass_kg: 0.85,
        raw_freqs_hz: Vec::new(),
        raw_base_gains: Vec::new(),
        raw_mode_qs: Vec::new(),
        mode_vectors: Vec::new(),
        modes,
        soundbox: None,
    }
}

/// Generates a physically causal Helmholtz cavity reflection-function FIR `r[n]`
/// (for a 523.25 Hz C5 ceramic ocarina at 48 kHz) encoded as little-endian `f32_base64`.
fn synthesize_ocarina_reflection_ir_b64() -> String {
    let sr = 48_000.0_f32;
    let f0 = 523.25_f32; // C5
    // Center the causal negative-phase cavity reflection to lock concert pitch with labium jet phase
    let center = (sr / f0) + 1.4;
    let len = 256usize;
    let mut taps = vec![0.0_f32; len];
    let mut sum = 0.0_f32;
    for n in 0..len {
        let d = n as f32 - center;
        let pulse = -(-0.5 * (d / 4.2).powi(2)).exp();
        taps[n] = pulse;
        sum += pulse.abs();
    }
    if sum > 1e-6 {
        let scale = 0.94 / sum;
        for t in &mut taps {
            *t *= scale;
        }
    }
    let mut bytes = Vec::with_capacity(len * 4);
    for &t in &taps {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    encode_base64(&bytes)
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
        let n = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if i + 1 < input.len() {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < input.len() {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

/// Builds the 10 curated v3 showcase presets (appended after the embedded `.meshvst` files).
pub fn build_v3_showcase_presets(base_presets: &[MeshAcousticPreset]) -> Vec<MeshAcousticPreset> {
    let mut out = Vec::with_capacity(10);

    // 1. Concert Grand Piano (9-ft Steinway Model D) — Hunt–Crossley Felt Hammer String Waveguide
    {
        let mut p = base_preset(
            "10_concert_grand_piano",
            "Concert Grand Piano (9-ft Felt Hammer)",
            "Strings",
            "9-ft concert grand piano with 1-DOF Hunt–Crossley nonlinear felt hammer, 4-stage stiff-string dispersion, and 2-way spruce soundboard bridge admittance.",
            InstrumentKind::PluckedString,
            &["piano", "grand", "hammer", "keys", "realistic"],
        );
        p.default_articulation = Some(ArticulationMode::MalletStrike);
        p.string = Some(PluckedStringPreset {
            material: StringMaterialId::Steel,
            length_m: 1.48,
            diameter_mm: 1.05,
            tension_n: 720.0,
            fundamental_hz: 261.63,
            inharmonicity_b: 0.00028,
            pluck_pos: 0.125,
            soundbox: Some(make_soundbox(
                185.0,
                Some(72.0),
                8.5,
                165.0,
                310.0,
                680.0,
                -2.5,
                1950.0,
                2.2,
                1.15,
            )),
            waveguide: Some(PluckWaveguidePreset {
                excitation_type: "hammer".to_string(),
                pitch_hz: 261.63,
                pluck_pos: 0.125,
                polarization_angle_deg: 24.0,
                inharmonicity_b: 0.00028,
                intrinsic_q: 1650.0,
                material_brightness: 0.68,
                bridge_coupling: 0.34,
                wave_impedance_z0: 0.42,
                pitch_droop_frac: 0.004,
                pitch_droop_scale: 0.45,
                action_height_mm: 18.0,
                pick_width_frac: 0.025,
                radiation_gain: 1.15,
                unison_detune_cents: 1.8,
                sympathetic_resonance: 0.42,
                hammer_contact_sec: Some(0.0014),
                felt_hardness: Some(1.05),
                felt_hysteresis: Some(0.00055),
                soundboard_bloom_ms: Some(16.0),
                hammer_knock_gain: Some(0.011),
            }),
        });
        p.bridge_admittance = Some(make_bridge(
            "grand_piano_soundboard",
            &[
                (88.0, 9.0, 0.045),
                (196.0, 12.0, 0.055),
                (412.0, 14.0, 0.040),
                (980.0, 16.0, 0.028),
            ],
        ));
        out.push(p);
    }

    // 2. Concert Classical Guitar (Spruce & Rosewood) — 2-Pol Nylon String Waveguide
    {
        let mut p = base_preset(
            "11_concert_classical_guitar",
            "Concert Classical Guitar (Spruce Top)",
            "Strings",
            "Torres-braced spruce & rosewood classical guitar with 2-polarization nylon string waveguide, two-stage bridge rotation decay, and subtle fretboard buzz.",
            InstrumentKind::PluckedString,
            &["guitar", "classical", "nylon", "pluck", "realistic"],
        );
        p.default_articulation = Some(ArticulationMode::Pluck);
        p.string = Some(PluckedStringPreset {
            material: StringMaterialId::Nylon,
            length_m: 0.650,
            diameter_mm: 0.85,
            tension_n: 72.0,
            fundamental_hz: 196.0,
            inharmonicity_b: 0.00009,
            pluck_pos: 0.21,
            soundbox: Some(make_soundbox(
                15.2,
                Some(98.0),
                11.0,
                192.0,
                390.0,
                740.0,
                -3.0,
                2100.0,
                1.8,
                1.05,
            )),
            waveguide: Some(PluckWaveguidePreset {
                excitation_type: "pluck".to_string(),
                pitch_hz: 196.0,
                pluck_pos: 0.21,
                polarization_angle_deg: 32.0,
                inharmonicity_b: 0.00009,
                intrinsic_q: 920.0,
                material_brightness: 0.48,
                bridge_coupling: 0.44,
                wave_impedance_z0: 0.24,
                pitch_droop_frac: 0.004,
                pitch_droop_scale: 0.25,
                action_height_mm: 4.2,
                pick_width_frac: 0.032,
                radiation_gain: 1.05,
                unison_detune_cents: 0.0,
                sympathetic_resonance: 0.28,
                hammer_contact_sec: None,
                felt_hardness: None,
                felt_hysteresis: None,
                soundboard_bloom_ms: None,
                hammer_knock_gain: None,
            }),
        });
        p.bridge_admittance = Some(make_bridge(
            "classical_guitar_top",
            &[(98.0, 11.0, 0.018), (192.0, 13.0, 0.022), (395.0, 14.0, 0.012)],
        ));
        out.push(p);
    }

    // 3. Glazed Ceramic 12-Hole Ocarina — Causal Reflection-Function FIR Helmholtz Cavity
    {
        let mut p = base_preset(
            "12_ceramic_ocarina",
            "Glazed Ceramic 12-Hole Ocarina",
            "Winds",
            "Sculpted clay Helmholtz cavity driven by a causal Reflection-Function FIR air-jet labium waveguide for pure, breathy ocarina tone.",
            InstrumentKind::WindBore,
            &["ocarina", "ceramic", "flute", "helmholtz", "realistic"],
        );
        p.default_articulation = Some(ArticulationMode::WindNormal);
        p.wind = Some(WindBorePreset {
            exciter: WindExciter::FluteJet,
            bore_shape: BoreShape::Conical,
            length_m: 0.145,
            mouth_radius_m: 0.007,
            bell_radius_m: 0.022,
            bell_cutoff_hz: 2400.0,
            mute_factor: 0.0,
            breach_factor: 0.08,
            cell_count: 16,
            exact_cells: 16.0,
            junction_k: Vec::new(),
            profile_radii_m: vec![0.007, 0.018, 0.026, 0.028, 0.022, 0.012],
            resonant_modes_hz: vec![523.25, 1085.0, 1690.0],
            mode_impedance_peaks: vec![14.0, 4.5, 2.2],
            impedance_grid: None,
            toneholes: Vec::new(),
            default_breath_kpa: 1.85,
            default_embouchure_hz: 523.25,
            harmonic_lock_mode: false,
            native_exciter: Some("air_jet".to_string()),
            bore_mode: Some("reflection".to_string()),
            non_tubular_kind: Some("ocarina".to_string()),
            reflection_ir_f32_base64: Some(synthesize_ocarina_reflection_ir_b64()),
            reflection_ir_taps: 256,
            characteristic_impedance_z0: None,
            brassiness: 0.0,
            tonehole_cutoff_hz: None,
            reed_formant_q: None,
            shunt_rad_scale: None,
            reed_cutoff_hz: None,
            reed_air_scale: None,
            mouthpiece_cup_hz: None,
            lip_q: None,
            labium_length_m: Some(0.0078),
        });
        out.push(p);
    }

    // 4. Himalayan Bronze Singing Bowl — High-Q Bronze Modal Plate
    {
        let mut p = base_preset(
            "13_tibetan_singing_bowl",
            "Himalayan Bronze Singing Bowl",
            "Percussion",
            "Hand-hammered bell-bronze singing bowl with authentic circular-shell overtone ratios (1 : 2.78 : 5.42 : 8.95) and shimmering 6.5-second sustain.",
            InstrumentKind::ModalPercussion,
            &["bowl", "singing", "bronze", "bell", "meditation", "realistic"],
        );
        p.default_articulation = Some(ArticulationMode::PercMallet);
        p.modal = Some(make_modal_body(
            ModalRegime::Plate,
            256.0,
            0.0024,
            "Bell Bronze",
            8600.0,
            105.0,
            1450.0,
            0.72,
            0.35,
            0.16,
            vec![
                ModalVoicePreset { freq_hz: 256.0, gain: 1.00, decay_sec: 6.4, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 257.4, gain: 0.42, decay_sec: 5.8, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 711.7, gain: 0.56, decay_sec: 4.1, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 714.2, gain: 0.25, decay_sec: 3.7, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 1387.5, gain: 0.28, decay_sec: 2.3, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 2291.2, gain: 0.14, decay_sec: 1.2, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 3420.0, gain: 0.06, decay_sec: 0.55, fixed_body_mode: false },
            ],
        ));
        out.push(p);
    }

    // 5. Precision A440 Steel Tuning Fork — Ultra-High-Q Modal Bar
    {
        let mut p = base_preset(
            "14_steel_tuning_fork",
            "Precision A440 Steel Tuning Fork",
            "Percussion",
            "Machined high-carbon steel tuning fork with crisp 6.27x clang overtone that vanishes in 90 ms, leaving a hypnotic pure sine fundamental.",
            InstrumentKind::ModalPercussion,
            &["tuning fork", "steel", "pure", "bell", "realistic"],
        );
        p.default_articulation = Some(ArticulationMode::PercMallet);
        p.modal = Some(make_modal_body(
            ModalRegime::Bar,
            440.0,
            0.00055,
            "Hardened Steel",
            7850.0,
            210.0,
            2400.0,
            0.85,
            0.18,
            0.024,
            vec![
                ModalVoicePreset { freq_hz: 440.0, gain: 1.00, decay_sec: 5.5, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 2758.8, gain: 0.32, decay_sec: 0.14, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 7726.0, gain: 0.09, decay_sec: 0.04, fixed_body_mode: false },
            ],
        ));
        out.push(p);
    }

    // 6. B20 Cast Bronze 18" Crash Cymbal — VK-Modal Nonlinear Plate Engine
    {
        let mut p = base_preset(
            "15_b20_crash_cymbal",
            "B20 Cast Bronze 18\" Crash Cymbal",
            "Percussion",
            "36-mode Kirchhoff–Chladni + 24-mode von Kármán Airy stress SAV nonlinear plate with 4x4 Hadamard metallic shimmer and momentary Choke keyswitch.",
            InstrumentKind::ModalPercussion,
            &["cymbal", "crash", "bronze", "vk-plate", "choke", "realistic"],
        );
        p.default_articulation = Some(ArticulationMode::PercMallet);
        p.modal = Some(make_modal_body(
            ModalRegime::Plate,
            245.0,
            0.00045,
            "B20 Cast Bronze",
            8650.0,
            108.0,
            980.0,
            0.90,
            0.65,
            0.45,
            vec![
                ModalVoicePreset { freq_hz: 245.0, gain: 1.0, decay_sec: 2.8, fixed_body_mode: false },
                ModalVoicePreset { freq_hz: 365.0, gain: 0.7, decay_sec: 2.4, fixed_body_mode: false },
            ],
        ));
        p.nonlinear_plate = Some(NonlinearPlatePreset {
            crash_sensitivity: 1.32,
            bloom_delay_ms: 46.0,
            pitch_glide_cents: 24.0,
            shimmer_mix: 0.80,
            arch_ratio: 0.14,
        });
        out.push(p);
    }

    // 7. Maple Concert Snare Drum (14x6.5") — Coupled 2D Membrane + 3D Air Cavity FDTD
    {
        let mut p = base_preset(
            "16_maple_concert_snare",
            "Maple Concert Snare Drum (14×6.5\")",
            "Percussion",
            "Two-way coupled 2D tensioned membrane + 3D staggered air cavity FDTD with 3-band steel snare bed and Center / Edge / Rimshot keyswitches.",
            InstrumentKind::ModalPercussion,
            &["snare", "drum", "fdtd", "rimshot", "realistic"],
        );
        p.default_articulation = Some(ArticulationMode::DrumCenter);
        p.modal = Some(make_modal_body(
            ModalRegime::Plate,
            185.0,
            0.0008,
            "Mylar + Maple",
            1380.0,
            4.5,
            65.0,
            0.78,
            0.20,
            0.35,
            vec![ModalVoicePreset { freq_hz: 185.0, gain: 1.0, decay_sec: 0.35, fixed_body_mode: false }],
        ));
        p.membrane = Some(MembranePreset {
            material: "mylar".to_string(),
            shape: "circular".to_string(),
            radius_m: 0.178,
            span_x_m: 0.356,
            span_y_m: 0.356,
            thickness_m: 0.00025,
            tension_n_per_m: 2700.0,
            areal_density_kg_m2: 0.28,
            wave_speed_mps: 98.2,
            mode_ratios: vec![1.0, 1.593, 2.135, 2.295, 2.653, 2.917],
            has_shell_cavity: true,
            is_closed_kettle: false,
            shell_volume_litres: 16.4,
            shell_helmholtz_hz: Some(210.0),
            snare_strainer_tension: 0.76,
            rimshot_sensitivity: 1.05,
        });
        out.push(p);
    }

    // 8. Orchestral Copper Kettle Timpani (29") — Closed-Kettle Coupled FDTD
    {
        let mut p = base_preset(
            "17_copper_kettle_timpani",
            "Orchestral Copper Kettle Timpani (29\")",
            "Percussion",
            "Closed parabolic copper kettle drum with pitched 2D membrane + 3D air-cavity FDTD and fortissimo nonlinear tension pitch glide.",
            InstrumentKind::ModalPercussion,
            &["timpani", "kettle", "orchestral", "drum", "fdtd", "realistic"],
        );
        p.default_articulation = Some(ArticulationMode::DrumEdge);
        p.modal = Some(make_modal_body(
            ModalRegime::Plate,
            110.0,
            0.0022,
            "Calfskin + Copper",
            1250.0,
            3.8,
            180.0,
            0.45,
            0.65,
            0.64,
            vec![ModalVoicePreset { freq_hz: 110.0, gain: 1.0, decay_sec: 2.2, fixed_body_mode: false }],
        ));
        p.membrane = Some(MembranePreset {
            material: "calfskin".to_string(),
            shape: "circular".to_string(),
            radius_m: 0.32,
            span_x_m: 0.64,
            span_y_m: 0.64,
            thickness_m: 0.00032,
            tension_n_per_m: 1950.0,
            areal_density_kg_m2: 0.34,
            wave_speed_mps: 75.7,
            mode_ratios: vec![1.0, 1.50, 1.98, 2.44, 2.91],
            has_shell_cavity: true,
            is_closed_kettle: true,
            shell_volume_litres: 115.0,
            shell_helmholtz_hz: None,
            snare_strainer_tension: 0.0,
            rimshot_sensitivity: 0.35,
        });
        out.push(p);
    }

    // 9. Ethereal Cello + Singing Bowl + Harp (3-Layer Stacked Hybrid)
    {
        let cello = base_presets
            .iter()
            .find(|x| x.instrument_kind == InstrumentKind::BowedString)
            .cloned();
        let lyre = base_presets
            .iter()
            .find(|x| x.instrument_kind == InstrumentKind::PluckedString)
            .cloned();
        let bowl = out[3].clone();

        let mut p = if let Some(mut c) = cello {
            c.id = "18_ethereal_cello_bowl_harp_hybrid".to_string();
            c.name = "Ethereal Cello + Bowl + Harp (3-Layer)".to_string();
            c.category = "Hybrid".to_string();
            c.description = "3-Layer cinematic hybrid: Layer 1 Cremonese Cello (center), Layer 2 Himalayan Singing Bowl (+12 st, left), Layer 3 Bronze Lyre (right).".to_string();
            c.tags = vec!["hybrid".into(), "cinematic".into(), "3-layer".into(), "pad".into()];
            c
        } else {
            base_preset(
                "18_ethereal_cello_bowl_harp_hybrid",
                "Ethereal Cello + Bowl + Harp (3-Layer)",
                "Hybrid",
                "3-Layer cinematic hybrid combining Bowed Cello, Singing Bowl (+12 st), and Plucked Harp.",
                InstrumentKind::BowedString,
                &["hybrid", "cinematic", "3-layer"],
            )
        };

        let mut l2 = LayerPreset::from_preset(&bowl, 0.42, -0.35, 12);
        l2.damping = 1.4;
        p.extra_layers.push(l2);

        if let Some(lyre_src) = lyre {
            let mut l3 = LayerPreset::from_preset(&lyre_src, 0.52, 0.35, 0);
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
            shimmer_amount: 0.62,
            shimmer_interval: 0, // +12 st
            widener_on: true,
            widener_width: 1.32,
            ..PresetFxDefaults::default()
        });
        out.push(p);
    }

    // 10. Glass Leviathan Sub-Contrabass (Surreal / Physically Impossible)
    {
        let mut p = base_preset(
            "19_glass_leviathan_sub_contrabass",
            "Glass Leviathan Sub-Contrabass",
            "Surreal",
            "Physically impossible 4.5-meter cryogenic quartz-glass sub-contrabass with extreme inharmonicity, glassy alien overtones, and seismic bowed/plucked resonance.",
            InstrumentKind::BowedString,
            &["surreal", "impossible", "glass", "sub", "cinematic", "sci-fi"],
        );
        p.default_macros = Some(PresetMacroDefaults {
            breath_drive: 1.15,
            embouchure_brightness: 0.22,
            bell_damping: 1.45,
            vibrato_depth: 0.15,
            vibrato_rate_hz: 3.8,
            reverb_mix: 0.34,
            attack_ms: 35.0,
            release_ms: 620.0,
        });
        p.default_fx = Some(PresetFxDefaults {
            dist_on: true,
            dist_mode: 0, // Tube warmth
            dist_drive: 0.28,
            dist_tone: 0.72,
            dist_mix: 0.32,
            reverb_on: true,
            shimmer_amount: 0.45,
            shimmer_interval: 2, // -12 st sub-octave shimmer!
            widener_on: true,
            widener_width: 1.28,
            widener_bass_mono_hz: 95.0,
            ..PresetFxDefaults::default()
        });
        p.default_articulation = Some(ArticulationMode::Bow);
        p.bowed = Some(BowedStringPreset {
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
            soundbox: Some(make_soundbox(
                640.0,
                Some(42.0),
                14.0,
                118.0,
                265.0,
                520.0,
                -4.0,
                2950.0,
                5.5,
                1.25,
            )),
        });
        p.bridge_admittance = Some(make_bridge(
            "glass_leviathan_bridge",
            &[
                (55.0, 16.0, 0.08),
                (164.0, 22.0, 0.06),
                (512.0, 28.0, 0.05),
                (1420.0, 32.0, 0.04),
            ],
        ));
        out.push(p);
    }

    out
}
