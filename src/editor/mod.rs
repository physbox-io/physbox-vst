//! VST3 / CLAP / Standalone Graphical User Interface (`nih_plug_egui`, `egui` 0.31)
//! for the Mesh Acoustic Synthesizer v2.
//!
//! Features:
//! 1. **Mesh 3D Simulation Viewport Card**: Pure-Rust `image` PNG base64 decoder cached by
//!    `(preset_revision, content_hash)` so decoding and GPU upload happen ONLY on preset load.
//!    Preserves aspect ratio, shows `3D Vibro-IR (4096 taps)` pills when present, and falls back
//!    to procedural CAD schematics (including 4/4 figure-8 cello lutherie) if a preset omits a PNG.
//! 2. **Pure-`egui` Preset Loader & Factory Bank**: 8-preset v2 factory bank + Prev/Next +
//!    non-blocking `.meshvst` / `.json` file browser modal + full-window drag-and-drop (zero GTK/C deps).
//! 3. **Acoustic Transfer & 3D Body IR Plot**:
//!    - Wind Bore: 1D TMM `|Z_in(f)|` & `H_1..H_10` (up to `H_1..H_28` for sub-resonant flap valves).
//!    - Bowed String: 24 Helmholtz stick-slip harmonics + coupled 3D Soundbox response curve
//!      (`f_H`, `f_top`, `f_BH` Belgian bridge hill, dipole cancellation valley).
//!    - Modal / Plucked String: Logarithmic Rayleigh-Ritz / Fletcher mode spectrum.
//!    - Toggleable `Spectrum` | `3D Body IR` mini-tab plotting the 85.3 ms 3D FDTD impulse response!
//! 4. **Context-Aware Studio Macro Knobs & QWERTY Piano**: 8 `ParamSetter`-synced controls whose
//!    labels adapt to `WindBore`, `BowedString`, or `ModalPercussion`/`PluckedString`, plus a
//!    29-key clickable & two-octave computer-QWERTY (`Z..M ,` / `Q..I`) audition keyboard.

pub mod acoustics_plot;
pub mod assets;
pub mod browser;
pub mod fx_view;
pub mod image_cache;
pub mod keyboard;
pub mod knobs;
pub mod seq_view;
pub mod theme;

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use nih_plug::prelude::{Editor, ParamSetter};
use nih_plug_egui::egui::{
    self, Color32, ComboBox, FontFamily, FontId, Pos2, Rect, RichText, TextureId, Ui, Vec2,
};
use nih_plug_egui::resizable_window::ResizableWindow;
use nih_plug_egui::{create_egui_editor, EguiState};

use crate::params::{KeyswitchOctave, MeshPluginParams, SharedPluginState};
use crate::preset::{
    factory_presets, BoreShape, InstrumentKind, LayerPreset, MeshAcousticPreset, ModalRegime,
    StringMaterialId, WindExciter,
};

use self::acoustics_plot::{
    compute_bowed_string_preview, compute_wind_harmonic_spectrum, decimate_body_ir_waveform,
    show_acoustics_plot_card, AcousticsPlotData, AcousticsPlotState, DecimatedBodyIr,
    PlotEditAction, BODY_IR_PLOT_BINS, BOWED_HARMONIC_COUNT, MAX_WIND_PLOT_HARMONICS,
    SOUNDBOX_CURVE_POINTS,
};
use self::assets::HardwareUiAssets;
use self::browser::{
    draw_stereo_vu_meter, handle_drag_and_drop, LoadedPresetPayload, PresetFileBrowser,
};
use self::image_cache::{
    show_hero_instrument_stage, SchematicKind, SimulationTextureCache, ViewportTelemetry,
};
use self::keyboard::{
    midi_note_name, show_midi_and_keyboard_strip, AuditionEvent as UiAuditionEvent,
    MidiTelemetrySnapshot, MiniKeyboardState,
};
use self::knobs::{MacroKnob, MacroKnobLabels, MacroUiMode};
use self::theme::{
    apply_studio_theme, header_bar_frame, paint_neon_circle_glow, paint_neon_frame_9slice,
    studio_card, with_alpha, InstrumentAccent, ACCENT_AMBER, ACCENT_CYAN, ACCENT_EMERALD,
    ACCENT_ROSE, ACCENT_VIOLET, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

pub const DEFAULT_EDITOR_WIDTH: u32 = 1040;
pub const DEFAULT_EDITOR_HEIGHT: u32 = 690;

pub fn default_state() -> Arc<EguiState> {
    EguiState::from_size(DEFAULT_EDITOR_WIDTH, DEFAULT_EDITOR_HEIGHT)
}

fn short_string_material_label(mat: StringMaterialId) -> &'static str {
    match mat {
        StringMaterialId::Gut => "Gut",
        StringMaterialId::Steel => "Steel",
        StringMaterialId::Bronze => "Bronze",
        StringMaterialId::Nylon => "Nylon",
    }
}

pub fn macro_ui_mode_for_kind(kind: InstrumentKind) -> MacroUiMode {
    match kind {
        InstrumentKind::WindBore => MacroUiMode::WindBore,
        InstrumentKind::BowedString => MacroUiMode::BowedString,
        InstrumentKind::ModalPercussion | InstrumentKind::PluckedString => {
            MacroUiMode::ModalOrPluck
        }
    }
}

/// Cached UI-side derived telemetry, pre-decimated 3D Body IR envelope, & plot arrays for the
/// currently loaded preset, recomputed ONLY when `(preset_revision, content_hash)` changes
/// (zero per-frame heap churn).
#[derive(Debug, Clone)]
pub struct CachedPresetUiModel {
    pub revision: u64,
    pub content_hash: u64,
    pub instrument_kind: InstrumentKind,
    pub macro_mode: MacroUiMode,
    pub preset_id: String,
    pub preset_name: String,
    pub category: String,
    pub description: String,
    pub badge_instrument: String,
    pub badge_regime: String,
    pub badge_pitch: String,
    pub badge_geometry: String,
    pub badge_body_ir: Option<String>,
    pub decimated_body_ir: Option<DecimatedBodyIr>,

    // Wind cached plot & schematic fields
    pub is_wind: bool,
    pub is_autonomous_flap: bool,
    pub wind_profile_radii: Vec<f32>,
    pub wind_mouth_r: f32,
    pub wind_bell_r: f32,
    pub wind_is_flared: bool,
    pub wind_tonehole_fracs: Vec<f32>,
    pub wind_grid_mag: Vec<f32>,
    pub wind_grid_f_min: f32,
    pub wind_grid_f_step: f32,
    pub wind_modes_hz: Vec<f32>,
    pub wind_mode_peaks: Vec<f32>,
    pub wind_harmonics: [f32; MAX_WIND_PLOT_HARMONICS],
    pub wind_harmonic_count: usize,
    pub wind_bell_cutoff_hz: f32,

    // BowedString cached plot & schematic fields
    pub is_bowed: bool,
    pub bowed_beta: f32,
    pub bowed_regime_label: &'static str,
    pub bowed_string_harmonics: [f32; BOWED_HARMONIC_COUNT],
    pub bowed_radiated_harmonics: [f32; BOWED_HARMONIC_COUNT],
    pub bowed_soundbox_curve: [f32; SOUNDBOX_CURVE_POINTS],
    pub bridge_hill_hz: Option<f32>,
    pub dipole_cancel_hz: Option<f32>,
    pub dipole_cancel_db: f32,

    // Modal / PluckedString cached plot & schematic fields
    pub is_string: bool,
    pub modal_is_arched: bool,
    pub modal_is_plate: bool,
    pub modal_modes: Vec<(f32, f32, f32)>,
    pub fundamental_hz: f32,
    pub helmholtz_hz: Option<f32>,
    pub top_plate_hz: Option<f32>,
    pub quality_q: f32,
    pub inharmonicity_b: f32,
}

impl CachedPresetUiModel {
    pub fn from_preset(revision: u64, preset: &MeshAcousticPreset) -> Self {
        let f0 = preset.summary_pitch_hz();
        let pitch_note = hz_to_nearest_note_label(f0);
        let badge_pitch = format!("{f0:.1} Hz ({pitch_note})");
        let badge_instrument = preset.instrument_kind.label().to_string();
        let macro_mode = macro_ui_mode_for_kind(preset.instrument_kind);

        // Pre-decode & decimate 3D Vibro-Acoustic `body_ir` ONCE per preset load
        let (decimated_body_ir, badge_body_ir) = if let Some(ir_payload) = preset.effective_body_ir()
        {
            match ir_payload.decode_samples() {
                Ok(samples) if !samples.is_empty() => {
                    let taps = samples.len();
                    let dec = decimate_body_ir_waveform(
                        &samples,
                        ir_payload.sample_rate,
                        ir_payload.radiation_gain,
                        BODY_IR_PLOT_BINS,
                    );
                    (dec, Some(format!("3D Vibro-IR ({taps} taps)")))
                }
                _ => {
                    let taps = ir_payload.tap_count_hint();
                    let badge = (taps > 0).then(|| format!("3D Vibro-IR ({taps} taps)"));
                    (None, badge)
                }
            }
        } else {
            (None, None)
        };

        match preset.instrument_kind {
            InstrumentKind::WindBore => {
                let w = preset.wind.as_ref();
                let exciter = w.map(|x| x.exciter).unwrap_or(WindExciter::Reed);
                let shape = w.map(|x| x.bore_shape).unwrap_or(BoreShape::Cylindrical);
                let length_cm = w.map(|x| x.length_m * 100.0).unwrap_or(66.0);
                let bell_cut = w.map(|x| x.bell_cutoff_hz).unwrap_or(1450.0);
                let mute = w.map(|x| x.mute_factor).unwrap_or(0.0);
                let breach = w.map(|x| x.breach_factor).unwrap_or(0.0);
                let first_bore_mode = w.and_then(|x| x.resonant_modes_hz.first().copied());
                let emb_hz = w.map(|x| x.default_embouchure_hz).unwrap_or(f0);

                let (grid_mag, grid_f_min, grid_f_step) = w
                    .and_then(|x| x.impedance_grid.as_ref())
                    .map(|g| (g.mag_norm.clone(), g.f_min, g.f_step))
                    .unwrap_or_else(|| (Vec::new(), 50.0, 5.0));

                let grid_opt = if grid_mag.is_empty() {
                    None
                } else {
                    Some((grid_mag.as_slice(), grid_f_min, grid_f_step))
                };

                let (harmonics, harm_count, is_flap) = compute_wind_harmonic_spectrum(
                    grid_opt,
                    f0,
                    first_bore_mode,
                    emb_hz,
                    bell_cut,
                    shape == BoreShape::Cylindrical && exciter == WindExciter::Reed,
                    exciter == WindExciter::FluteJet,
                    exciter == WindExciter::BrassLip,
                    mute,
                    breach,
                );

                let badge_regime = if is_flap {
                    format!("{} · Autonomous Flap", shape.label())
                } else {
                    format!("{} · {}", shape.label(), exciter.label())
                };
                let badge_geometry = if is_flap {
                    format!(
                        "L={length_cm:.1}cm · f_lip={emb_hz:.0}Hz · H1..{harm_count}"
                    )
                } else {
                    format!("L={length_cm:.1}cm · f_c={bell_cut:.0}Hz")
                };

                Self {
                    revision,
                    content_hash: preset.content_hash(),
                    instrument_kind: preset.instrument_kind,
                    macro_mode,
                    preset_id: preset.id.clone(),
                    preset_name: preset.name.clone(),
                    category: preset.category.clone(),
                    description: preset.description.clone(),
                    badge_instrument,
                    badge_regime,
                    badge_pitch,
                    badge_geometry,
                    badge_body_ir,
                    decimated_body_ir,
                    is_wind: true,
                    is_autonomous_flap: is_flap,
                    wind_profile_radii: w.map(|x| x.profile_radii_m.clone()).unwrap_or_default(),
                    wind_mouth_r: w.map(|x| x.mouth_radius_m).unwrap_or(0.007),
                    wind_bell_r: w.map(|x| x.bell_radius_m).unwrap_or(0.030),
                    wind_is_flared: shape == BoreShape::FlaredHorn,
                    wind_tonehole_fracs: w
                        .map(|x| x.toneholes.iter().map(|t| t.axial_fraction).collect())
                        .unwrap_or_default(),
                    wind_grid_mag: grid_mag,
                    wind_grid_f_min: grid_f_min,
                    wind_grid_f_step: grid_f_step,
                    wind_modes_hz: w.map(|x| x.resonant_modes_hz.clone()).unwrap_or_default(),
                    wind_mode_peaks: w
                        .map(|x| x.mode_impedance_peaks.clone())
                        .unwrap_or_default(),
                    wind_harmonics: harmonics,
                    wind_harmonic_count: harm_count,
                    wind_bell_cutoff_hz: bell_cut,
                    is_bowed: false,
                    bowed_beta: 0.0,
                    bowed_regime_label: "Helmholtz",
                    bowed_string_harmonics: [0.0; BOWED_HARMONIC_COUNT],
                    bowed_radiated_harmonics: [0.0; BOWED_HARMONIC_COUNT],
                    bowed_soundbox_curve: [0.0; SOUNDBOX_CURVE_POINTS],
                    bridge_hill_hz: None,
                    dipole_cancel_hz: None,
                    dipole_cancel_db: 0.0,
                    is_string: false,
                    modal_is_arched: false,
                    modal_is_plate: false,
                    modal_modes: Vec::new(),
                    fundamental_hz: f0,
                    helmholtz_hz: None,
                    top_plate_hz: None,
                    quality_q: 0.0,
                    inharmonicity_b: 0.0,
                }
            }
            InstrumentKind::BowedString => {
                let b = preset.bowed.as_ref();
                let mat = b.map(|x| x.material).unwrap_or(StringMaterialId::Gut);
                let len_m = b.map(|x| x.length_m).unwrap_or(0.64);
                let open_f0 = b.map(|x| x.open_fundamental_hz).unwrap_or(f0);
                let z0 = b.map(|x| x.wave_impedance_z0).unwrap_or(0.37);
                let bright = b.map(|x| x.brightness).unwrap_or(0.54);
                let v_bow = b.map(|x| x.default_bow_velocity_mps).unwrap_or(0.315);
                let force_n = b.map(|x| x.default_bow_force_n).unwrap_or(0.95);
                let bow_beta = b.map(|x| x.bow_beta).unwrap_or(0.094);
                let ribbon_m = b.map(|x| x.bow_ribbon_width_m).unwrap_or(0.009);

                let sb = b.and_then(|x| x.soundbox.as_ref());
                let helmholtz_hz = sb.and_then(|s| s.helmholtz_hz);
                let helmholtz_q = sb.map(|s| s.helmholtz_q).unwrap_or(9.5);
                let top_plate_hz = sb.map(|s| s.top_plate_hz);
                let body_mode_hz = sb.map(|s| s.body_mode_hz).unwrap_or(320.0);
                let bridge_hill_hz = sb.map(|s| s.bridge_hill_hz).filter(|&f| f > 100.0);
                let bridge_hill_gain_db = sb.map(|s| s.bridge_hill_gain_db).unwrap_or(0.0);
                let dipole_cancel_hz = sb.map(|s| s.dipole_cancel_hz).filter(|&f| f > 80.0);
                let dipole_cancel_db = sb.map(|s| s.dipole_cancel_db).unwrap_or(0.0);
                let radiation_gain = sb.map(|s| s.radiation_gain).unwrap_or(1.0);

                let preview = compute_bowed_string_preview(
                    open_f0,
                    len_m,
                    z0,
                    bright,
                    v_bow,
                    force_n,
                    bow_beta,
                    ribbon_m,
                    sb.is_some(),
                    helmholtz_hz,
                    helmholtz_q,
                    top_plate_hz.unwrap_or(190.0),
                    body_mode_hz,
                    bridge_hill_hz.unwrap_or(2150.0),
                    bridge_hill_gain_db,
                    dipole_cancel_hz.unwrap_or(760.0),
                    dipole_cancel_db,
                    radiation_gain,
                );

                let regime_label = b
                    .map(|x| x.schelleng_wedge().2)
                    .unwrap_or(preview.regime_label);
                let open_note = hz_to_nearest_note_label(open_f0);
                let bowed_pitch_badge = format!("{open_f0:.1} Hz ({open_note})");
                let bowed_regime_badge =
                    format!("{} · {}", short_string_material_label(mat), regime_label);
                let bowed_geom_badge = match (helmholtz_hz, bridge_hill_hz) {
                    (Some(fh), Some(fbh)) => {
                        format!("f_H={fh:.0}Hz · f_BH={fbh:.0}Hz · β={bow_beta:.3}")
                    }
                    (Some(fh), None) => {
                        format!("f_H={fh:.0}Hz · L={:.0}cm · β={bow_beta:.3}", len_m * 100.0)
                    }
                    (None, Some(fbh)) => {
                        format!(
                            "f_BH={fbh:.0}Hz · L={:.0}cm · β={bow_beta:.3}",
                            len_m * 100.0
                        )
                    }
                    (None, None) => {
                        format!("L={:.0}cm · Z0={z0:.2} · β={bow_beta:.3}", len_m * 100.0)
                    }
                };

                Self {
                    revision,
                    content_hash: preset.content_hash(),
                    instrument_kind: preset.instrument_kind,
                    macro_mode,
                    preset_id: preset.id.clone(),
                    preset_name: preset.name.clone(),
                    category: preset.category.clone(),
                    description: preset.description.clone(),
                    badge_instrument,
                    badge_regime: bowed_regime_badge,
                    badge_pitch: bowed_pitch_badge,
                    badge_geometry: bowed_geom_badge,
                    badge_body_ir,
                    decimated_body_ir,
                    is_wind: false,
                    is_autonomous_flap: false,
                    wind_profile_radii: Vec::new(),
                    wind_mouth_r: 0.0,
                    wind_bell_r: 0.0,
                    wind_is_flared: false,
                    wind_tonehole_fracs: Vec::new(),
                    wind_grid_mag: Vec::new(),
                    wind_grid_f_min: 50.0,
                    wind_grid_f_step: 5.0,
                    wind_modes_hz: Vec::new(),
                    wind_mode_peaks: Vec::new(),
                    wind_harmonics: [0.0; MAX_WIND_PLOT_HARMONICS],
                    wind_harmonic_count: 10,
                    wind_bell_cutoff_hz: 0.0,
                    is_bowed: true,
                    bowed_beta: bow_beta,
                    bowed_regime_label: regime_label,
                    bowed_string_harmonics: preview.string_harmonics,
                    bowed_radiated_harmonics: preview.radiated_harmonics,
                    bowed_soundbox_curve: preview.soundbox_curve_norm,
                    bridge_hill_hz,
                    dipole_cancel_hz,
                    dipole_cancel_db,
                    is_string: false,
                    modal_is_arched: false,
                    modal_is_plate: false,
                    modal_modes: Vec::new(),
                    fundamental_hz: open_f0,
                    helmholtz_hz,
                    top_plate_hz,
                    quality_q: 0.0,
                    inharmonicity_b: 0.0,
                }
            }
            InstrumentKind::ModalPercussion | InstrumentKind::PluckedString => {
                let is_string = preset.instrument_kind == InstrumentKind::PluckedString;
                let m = preset.modal.as_ref();
                let s = preset.string.as_ref();

                let regime_str = if let Some(str_spec) = s {
                    str_spec.material.label().to_string()
                } else if let Some(mod_spec) = m {
                    format!("{} · {}", mod_spec.regime.label(), mod_spec.material.label)
                } else {
                    "Modal Resonator".to_string()
                };

                let sb = s
                    .and_then(|x| x.soundbox.as_ref())
                    .or_else(|| m.and_then(|x| x.soundbox.as_ref()));
                let helmholtz_hz = sb.and_then(|b| b.helmholtz_hz);
                let top_plate_hz = sb.map(|b| b.top_plate_hz);
                let bridge_hill_hz = sb.map(|b| b.bridge_hill_hz).filter(|&f| f > 100.0);
                let dipole_cancel_hz = sb.map(|b| b.dipole_cancel_hz).filter(|&f| f > 80.0);
                let dipole_cancel_db = sb.map(|b| b.dipole_cancel_db).unwrap_or(0.0);

                let quality_q = m.map(|x| x.material.quality_q).unwrap_or(950.0);
                let inharmonicity_b = s
                    .map(|x| x.inharmonicity_b)
                    .or_else(|| m.map(|x| x.inharmonicity_b))
                    .unwrap_or(0.0);

                let badge_geometry = if let Some(str_spec) = s {
                    let span_cm = str_spec.length_m * 100.0;
                    if let Some(fh) = helmholtz_hz {
                        format!(
                            "L={span_cm:.1}cm · T={:.0}N · f_H={fh:.0}Hz",
                            str_spec.tension_n
                        )
                    } else {
                        format!("L={span_cm:.1}cm · T={:.0}N", str_spec.tension_n)
                    }
                } else if let Some(mod_spec) = m {
                    if let Some(fh) = helmholtz_hz {
                        format!(
                            "Q={:.0} · f_H={fh:.0}Hz",
                            mod_spec.material.quality_q
                        )
                    } else {
                        format!(
                            "Q={:.0} · τ_c={:.2}ms",
                            mod_spec.material.quality_q,
                            mod_spec.contact_duration_sec * 1000.0
                        )
                    }
                } else {
                    format!("Q={quality_q:.0}")
                };

                let modal_modes: Vec<(f32, f32, f32)> = if let Some(mod_spec) = m {
                    mod_spec
                        .modes
                        .iter()
                        .map(|v| (v.freq_hz, v.gain, v.decay_sec))
                        .collect()
                } else if let Some(str_spec) = s {
                    let b = str_spec.inharmonicity_b.max(0.0);
                    let ppos = str_spec.pluck_pos.clamp(0.05, 0.5);
                    (1..=12)
                        .filter_map(|n| {
                            let nf = n as f32;
                            let fn_hz = nf * f0 * (1.0 + b * nf * nf).sqrt();
                            let comb = (nf * std::f32::consts::PI * ppos).sin().abs();
                            (comb >= 0.04 && fn_hz < 16000.0).then_some((
                                fn_hz,
                                (comb / nf.powf(1.3)).min(1.0),
                                (1.8 / nf).clamp(0.06, 3.5),
                            ))
                        })
                        .collect()
                } else {
                    vec![(f0, 1.0, 0.8)]
                };

                Self {
                    revision,
                    content_hash: preset.content_hash(),
                    instrument_kind: preset.instrument_kind,
                    macro_mode,
                    preset_id: preset.id.clone(),
                    preset_name: preset.name.clone(),
                    category: preset.category.clone(),
                    description: preset.description.clone(),
                    badge_instrument,
                    badge_regime: regime_str,
                    badge_pitch,
                    badge_geometry,
                    badge_body_ir,
                    decimated_body_ir,
                    is_wind: false,
                    is_autonomous_flap: false,
                    wind_profile_radii: Vec::new(),
                    wind_mouth_r: 0.0,
                    wind_bell_r: 0.0,
                    wind_is_flared: false,
                    wind_tonehole_fracs: Vec::new(),
                    wind_grid_mag: Vec::new(),
                    wind_grid_f_min: 50.0,
                    wind_grid_f_step: 5.0,
                    wind_modes_hz: Vec::new(),
                    wind_mode_peaks: Vec::new(),
                    wind_harmonics: [0.0; MAX_WIND_PLOT_HARMONICS],
                    wind_harmonic_count: 10,
                    wind_bell_cutoff_hz: 0.0,
                    is_bowed: false,
                    bowed_beta: 0.0,
                    bowed_regime_label: "Helmholtz",
                    bowed_string_harmonics: [0.0; BOWED_HARMONIC_COUNT],
                    bowed_radiated_harmonics: [0.0; BOWED_HARMONIC_COUNT],
                    bowed_soundbox_curve: [0.0; SOUNDBOX_CURVE_POINTS],
                    bridge_hill_hz,
                    dipole_cancel_hz,
                    dipole_cancel_db,
                    is_string,
                    modal_is_arched: m.is_some_and(|x| x.regime == ModalRegime::ArchedBar),
                    modal_is_plate: m.is_some_and(|x| x.regime == ModalRegime::Plate),
                    modal_modes,
                    fundamental_hz: f0,
                    helmholtz_hz,
                    top_plate_hz,
                    quality_q,
                    inharmonicity_b,
                }
            }
        }
    }
}

fn hz_to_nearest_note_label(hz: f32) -> String {
    if !hz.is_finite() || hz <= 15.0 {
        return "--".to_string();
    }
    let midi_f = 69.0 + 12.0 * (hz / 440.0).log2();
    let midi = midi_f.round().clamp(0.0, 127.0) as u8;
    midi_note_name(midi)
}

/// Host-specific extra UI (e.g. the standalone audio / MIDI device selector bar) drawn directly
/// beneath the studio header. `None` inside VST3 / CLAP where the DAW owns audio & MIDI routing.
pub trait HostBar {
    fn draw(&mut self, ui: &mut Ui, accent: Color32, neon_frame_tex: Option<TextureId>);
}

/// Top-level editor view mode: boutique `Play` front face, Global Master `Fx` rack, or deep `Lab` physics drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditorViewMode {
    #[default]
    Play,
    Seq,
    Fx,
    Lab,
}

pub struct EditorGuiState {
    params: Arc<MeshPluginParams>,
    shared: Arc<SharedPluginState>,
    hw_assets: HardwareUiAssets,
    texture_cache: SimulationTextureCache,
    cached_ui: Option<CachedPresetUiModel>,
    file_browser: PresetFileBrowser,
    plot_state: AcousticsPlotState,
    keyboard: MiniKeyboardState,
    view_mode: EditorViewMode,
    show_keyboard: bool,
    show_bank_drawer: bool,
    bank_search: String,
    bank_category: String,
    selected_layer: usize,
    applied_macro_reset_rev: u64,
    smoothed_peak: f32,
}

impl EditorGuiState {
    pub fn new(params: Arc<MeshPluginParams>, shared: Arc<SharedPluginState>) -> Self {
        let initial_reset_rev = shared.macro_reset_rev();
        Self {
            params,
            shared,
            hw_assets: HardwareUiAssets::new(),
            texture_cache: SimulationTextureCache::new(),
            cached_ui: None,
            file_browser: PresetFileBrowser::new(),
            plot_state: AcousticsPlotState::default(),
            keyboard: MiniKeyboardState::default(),
            view_mode: EditorViewMode::Play,
            show_keyboard: true,
            show_bank_drawer: false,
            bank_search: String::new(),
            bank_category: "All".to_string(),
            selected_layer: 0,
            applied_macro_reset_rev: initial_reset_rev,
            smoothed_peak: 0.0,
        }
    }

    fn apply_loaded_payload(&mut self, res: Result<LoadedPresetPayload, String>) {
        match res {
            Ok(payload) => {
                let _ = self
                    .shared
                    .load_preset_from_json(&payload.raw_json, Some(payload.source_label));
            }
            Err(err) => {
                self.shared.set_error(Some(err));
            }
        }
    }

    /// Draws the Boutique Hardware Synth UI into `ui`.
    /// Default `Play` face shows only the clean 3D instrument stage + 4 chunky hardware knobs + output trim;
    /// toggling `LAB` flips to the deep acoustic plots, telemetry badges, and fine sculpting controls.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        ctx: &egui::Context,
        setter: &ParamSetter<'_>,
        host_bar: Option<&mut dyn HostBar>,
    ) {
        // 0. Ensure embedded anodized faceplate & knurled knob textures are uploaded once
        self.hw_assets.ensure_loaded(ctx);

        // Paint tactile brushed-aluminum hardware faceplate across the entire window
        let full_rect = ui.max_rect();
        if let Some(bg_tex) = self.hw_assets.faceplate_id() {
            ui.painter().image(
                bg_tex,
                full_rect,
                Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // 1. Check drag-and-drop `.meshvst` / `.json` anywhere on window
        if let Some(drop_res) = handle_drag_and_drop(ctx) {
            self.apply_loaded_payload(drop_res);
        }

        // 2. Show pure-egui file browser modal if open
        if let Some(pick_res) = self.file_browser.show(ctx) {
            self.apply_loaded_payload(pick_res);
        }

        // 3. Synchronize cached UI preset model & PNG texture/color extraction ONLY on revision change
        let rev = self.shared.revision();
        let current_preset = self.shared.preset();

        // 3b. Reinitialize Layer 1 macro knobs whenever a new preset is loaded (`macro_reset_rev` bumped)
        let macro_rev = self.shared.macro_reset_rev();
        if macro_rev != self.applied_macro_reset_rev {
            self.applied_macro_reset_rev = macro_rev;
            let dm = current_preset.effective_macro_defaults();
            let set_f = |p: &nih_plug::prelude::FloatParam, val: f32| {
                setter.begin_set_parameter(p);
                setter.set_parameter(p, val);
                setter.end_set_parameter(p);
            };
            set_f(&self.params.breath_drive, dm.breath_drive);
            set_f(&self.params.embouchure_brightness, dm.embouchure_brightness);
            set_f(&self.params.bell_damping, dm.bell_damping);
            set_f(&self.params.vibrato_depth, dm.vibrato_depth);
            set_f(&self.params.vibrato_rate_hz, dm.vibrato_rate_hz);
            set_f(&self.params.attack_ms, dm.attack_ms);
            set_f(&self.params.release_ms, dm.release_ms);
            if !self.shared.is_fx_locked() {
                set_f(&self.params.reverb_mix, dm.reverb_mix);
            }
        }
        let needs_rebuild = self
            .cached_ui
            .as_ref()
            .map(|c| c.revision != rev || c.content_hash != current_preset.content_hash())
            .unwrap_or(true);
        if needs_rebuild {
            self.cached_ui = Some(CachedPresetUiModel::from_preset(rev, &current_preset));
        }
        self.texture_cache
            .sync_preset(rev, current_preset.preview_png_base64.as_deref());

        // Derive harmonized neon accent from the instrument's 3D PNG (works for ANY user `.meshvst`!),
        // falling back deterministically to physical material / instrument family if grayscale or missing.
        let string_mat = current_preset
            .bowed
            .as_ref()
            .map(|b| b.material)
            .or_else(|| current_preset.string.as_ref().map(|s| s.material));
        let active_accent = self.texture_cache.extracted_accent().unwrap_or_else(|| {
            let is_flap = self
                .cached_ui
                .as_ref()
                .map(|m| m.is_autonomous_flap)
                .unwrap_or(false);
            InstrumentAccent::fallback_for_physics(
                current_preset.instrument_kind,
                is_flap,
                string_mat,
            )
        });

        // Snapshot lock-free audio/MIDI telemetry
        let (notes_lo, notes_hi) = self.shared.active_notes_mask();
        let (peak_l, peak_r) = self.shared.peak_levels();
        let raw_peak = peak_l.max(peak_r).clamp(0.0, 1.25);
        if raw_peak > self.smoothed_peak {
            self.smoothed_peak = self.smoothed_peak * 0.45 + raw_peak * 0.55;
        } else {
            self.smoothed_peak = self.smoothed_peak * 0.88 + raw_peak * 0.12;
        }
        let live_energy = self.smoothed_peak.clamp(0.0, 1.0).sqrt();
        let ui_time_sec = ctx.input(|i| i.time);

        let midi_snap = MidiTelemetrySnapshot {
            active_notes_lo: notes_lo,
            active_notes_hi: notes_hi,
            active_voices: self.shared.active_voice_count.load(Ordering::Relaxed),
            max_voices: 16,
            last_velocity: self.shared.last_velocity(),
            breath_kpa: self.shared.breath_kpa(),
            peak_l,
            peak_r,
        };

        ui.spacing_mut().item_spacing = Vec2::new(10.0, 12.0);
        let panel_frame = |top: i8, bottom: i8| {
            egui::Frame::NONE.inner_margin(egui::Margin {
                left: 16,
                right: 16,
                top,
                bottom,
            })
        };

        let knob_cap_tex = self.hw_assets.knob_cap_id();
        let glow_tex = self.hw_assets.glow_disc_id();
        let neon_frame_tex = self.hw_assets.neon_frame_id();

        egui::TopBottomPanel::top("mesh_header_panel")
            .frame(panel_frame(14, 6))
            .show_inside(ui, |ui| {
                draw_top_header_bar(
                    ui,
                    self,
                    &midi_snap,
                    active_accent,
                    live_energy,
                    neon_frame_tex,
                );
                if let Some(bar) = host_bar {
                    ui.add_space(6.0);
                    bar.draw(ui, active_accent.primary, neon_frame_tex);
                }
                if let Some(err_msg) = self.shared.last_error() {
                    draw_error_banner(ui, &err_msg, &self.shared);
                }
            });

        // Collapsible bottom audition keyboard strip (toggled by KEYS button in top bar)
        if self.show_keyboard {
            egui::TopBottomPanel::bottom("mesh_keyboard_panel")
                .frame(panel_frame(6, 14))
                .show_inside(ui, |ui| {
                    let text_input_blocked =
                        self.file_browser.is_open || ctx.wants_keyboard_input();
                    let shared_for_kb = self.shared.clone();
                    show_midi_and_keyboard_strip(
                        ui,
                        &mut self.keyboard,
                        &midi_snap,
                        text_input_blocked,
                        active_accent.primary,
                        active_accent.secondary,
                        neon_frame_tex,
                        |ev| match ev {
                            UiAuditionEvent::NoteOn { note, velocity } => {
                                shared_for_kb.audition_queue.push_note_on(note, velocity);
                            }
                            UiAuditionEvent::NoteOff { note } => {
                                shared_for_kb.audition_queue.push_note_off(note);
                            }
                            UiAuditionEvent::AllNotesOff => {
                                shared_for_kb.audition_queue.push_all_notes_off();
                            }
                        },
                    );
                });
        }

        // Guaranteed-height bottom Play Control Deck pinned directly above the keyboard in PLAY mode
        // so rotary knobs, labels, and typeable DragValues can NEVER be clipped by the keyboard!
        if self.view_mode == EditorViewMode::Play {
            let macro_mode = self
                .cached_ui
                .as_ref()
                .map(|m| m.macro_mode)
                .unwrap_or(MacroUiMode::WindBore);
            egui::TopBottomPanel::bottom("mesh_play_deck_panel")
                .frame(egui::Frame::NONE.inner_margin(egui::Margin {
                    left: 16,
                    right: 16,
                    top: 4,
                    bottom: if self.show_keyboard { 4 } else { 10 },
                }))
                .show_inside(ui, |ui| {
                    draw_hero_play_deck(
                        ui,
                        &self.params,
                        &self.shared,
                        setter,
                        &mut self.selected_layer,
                        macro_mode,
                        active_accent,
                        live_energy,
                        knob_cap_tex,
                        glow_tex,
                        neon_frame_tex,
                    );
                });
        }

        // Toggleable Left-Side Searchable & Categorized Preset Bank Drawer
        if self.show_bank_drawer {
            egui::SidePanel::left("mesh_preset_bank_panel")
                .resizable(false)
                .exact_width(256.0)
                .frame(egui::Frame::NONE.inner_margin(egui::Margin {
                    left: 14,
                    right: 4,
                    top: 10,
                    bottom: if self.show_keyboard { 10 } else { 14 },
                }))
                .show_inside(ui, |ui| {
                    fx_view::show_preset_bank_drawer(
                        ui,
                        &self.shared,
                        &mut self.bank_search,
                        &mut self.bank_category,
                        self.selected_layer,
                        active_accent,
                        neon_frame_tex,
                    );
                });
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.inner_margin(egui::Margin {
                left: if self.show_bank_drawer { 8 } else { 16 },
                right: 16,
                top: 10,
                bottom: if self.show_keyboard { 10 } else { 14 },
            }))
            .show_inside(ui, |ui| {
                let middle_h = (ui.available_height() - 2.0).max(180.0);
                match self.view_mode {
                    EditorViewMode::Play => {
                        self.show_play_front_face(
                            ui,
                            ctx,
                            setter,
                            rev,
                            current_preset.preview_png_base64.as_deref(),
                            active_accent,
                            live_energy,
                            midi_snap.active_voices,
                            ui_time_sec,
                            knob_cap_tex,
                            glow_tex,
                            neon_frame_tex,
                            middle_h,
                        );
                    }
                    EditorViewMode::Seq => {
                        seq_view::show_sequencer_view(
                            ui,
                            &self.shared,
                            active_accent,
                            neon_frame_tex,
                        );
                    }
                    EditorViewMode::Fx => {
                        fx_view::show_fx_rack_view(
                            ui,
                            &self.params,
                            &self.shared,
                            setter,
                            active_accent,
                            neon_frame_tex,
                        );
                    }
                    EditorViewMode::Lab => {
                        self.show_lab_drawer_view(
                            ui,
                            setter,
                            active_accent,
                            knob_cap_tex,
                            glow_tex,
                            neon_frame_tex,
                            middle_h,
                        );
                    }
                }
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn show_play_front_face(
        &mut self,
        ui: &mut Ui,
        ctx: &egui::Context,
        _setter: &ParamSetter<'_>,
        rev: u64,
        preview_png_base64: Option<&str>,
        accent: InstrumentAccent,
        live_energy: f32,
        active_voices: u32,
        time_sec: f64,
        _knob_cap_tex: Option<TextureId>,
        glow_tex: Option<TextureId>,
        neon_frame_tex: Option<TextureId>,
        middle_h: f32,
    ) {
        // Fill 100% of the CentralPanel height flush top-to-bottom (zero dead blank void!)
        let stage_h = middle_h.clamp(190.0, 340.0);
        let full_w = ui.available_width().max(540.0);
        let stack_w = (full_w * 0.43).clamp(320.0, 445.0);
        let hero_w = (full_w - stack_w - 12.0).max(260.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            ui.allocate_ui_with_layout(
                Vec2::new(hero_w, stage_h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    if let Some(ref model) = self.cached_ui {
                        let tel = build_viewport_telemetry(model);
                        show_hero_instrument_stage(
                            ui,
                            ctx,
                            &mut self.texture_cache,
                            rev,
                            preview_png_base64,
                            &tel,
                            accent,
                            glow_tex,
                            neon_frame_tex,
                            live_energy,
                            active_voices,
                            time_sec,
                            stage_h,
                        );
                    }
                },
            );

            ui.allocate_ui_with_layout(
                Vec2::new(stack_w, stage_h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    draw_three_layer_stack_panel(
                        ui,
                        &self.shared,
                        &mut self.selected_layer,
                        accent,
                        neon_frame_tex,
                        stack_w,
                        stage_h,
                    );
                },
            );
        });
    }

    /// Full-width Lab View: large draggable Acoustics Plot on top, full-width Editable Physics bar
    /// in the middle, and all 8 Lab & Envelope knobs in a single clean row below (zero cutoff!).
    #[allow(clippy::too_many_arguments)]
    fn show_lab_drawer_view(
        &mut self,
        ui: &mut Ui,
        setter: &ParamSetter<'_>,
        accent: InstrumentAccent,
        knob_cap_tex: Option<TextureId>,
        glow_tex: Option<TextureId>,
        neon_frame_tex: Option<TextureId>,
        middle_h: f32,
    ) {
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let full_w = ui.available_width().max(320.0);
                let plot_card_h = (middle_h - 236.0).clamp(155.0, 280.0);

                let macro_mode = self
                    .cached_ui
                    .as_ref()
                    .map(|m| m.macro_mode)
                    .unwrap_or(MacroUiMode::WindBore);

                let mut pending_plot_edit: Option<PlotEditAction> = None;
                if let Some(ref model) = self.cached_ui {
                    let plot_data = build_acoustics_plot_data(model);
                    pending_plot_edit = show_acoustics_plot_card(
                        ui,
                        &plot_data,
                        model.decimated_body_ir.as_ref(),
                        &mut self.plot_state,
                        plot_card_h,
                        accent.primary,
                        neon_frame_tex,
                    );
                }
                if let Some(action) = pending_plot_edit {
                    apply_plot_edit_action(&self.shared, action);
                }

                ui.add_space(4.0);
                draw_lab_physics_editor_card(ui, &self.shared, accent, neon_frame_tex, full_w);
                ui.add_space(4.0);

                draw_macro_knobs_card(
                    ui,
                    &self.params,
                    setter,
                    macro_mode,
                    accent,
                    knob_cap_tex,
                    glow_tex,
                    neon_frame_tex,
                    full_w,
                );
            });
    }
}

fn build_viewport_telemetry(model: &CachedPresetUiModel) -> ViewportTelemetry<'_> {
    let schematic = if model.is_wind {
        SchematicKind::WindBore {
            profile_radii_m: &model.wind_profile_radii,
            mouth_radius_m: model.wind_mouth_r,
            bell_radius_m: model.wind_bell_r,
            is_flared: model.wind_is_flared,
            tonehole_fractions: &model.wind_tonehole_fracs,
        }
    } else if model.is_bowed {
        SchematicKind::BowedString {
            bow_beta: model.bowed_beta,
            helmholtz_hz: model.helmholtz_hz,
            bridge_hill_hz: model.bridge_hill_hz,
            regime_label: model.bowed_regime_label,
        }
    } else if model.is_string {
        SchematicKind::PluckedString {
            has_soundbox: model.helmholtz_hz.is_some() || model.top_plate_hz.is_some(),
            inharmonicity_b: model.inharmonicity_b,
        }
    } else {
        SchematicKind::ModalPercussion {
            is_arched: model.modal_is_arched,
            is_plate: model.modal_is_plate,
            mode_count: model.modal_modes.len(),
        }
    };

    ViewportTelemetry {
        preset_name: &model.preset_name,
        category: &model.category,
        description: &model.description,
        schematic,
        badge_instrument: &model.badge_instrument,
        badge_regime: &model.badge_regime,
        badge_pitch: &model.badge_pitch,
        badge_geometry: &model.badge_geometry,
        badge_body_ir: model.badge_body_ir.as_deref(),
    }
}

fn build_acoustics_plot_data(model: &CachedPresetUiModel) -> AcousticsPlotData<'_> {
    if model.is_wind {
        let grid_opt = if model.wind_grid_mag.is_empty() {
            None
        } else {
            Some((
                model.wind_grid_mag.as_slice(),
                model.wind_grid_f_min,
                model.wind_grid_f_step,
            ))
        };
        let harm_len = model
            .wind_harmonic_count
            .clamp(1, MAX_WIND_PLOT_HARMONICS);
        AcousticsPlotData::Wind {
            impedance_grid: grid_opt,
            resonant_modes_hz: &model.wind_modes_hz,
            mode_peaks: &model.wind_mode_peaks,
            harmonic_weights: &model.wind_harmonics[..harm_len],
            bell_cutoff_hz: model.wind_bell_cutoff_hz,
            fundamental_hz: model.fundamental_hz,
            is_autonomous_flap: model.is_autonomous_flap,
        }
    } else if model.is_bowed {
        AcousticsPlotData::BowedString {
            fundamental_hz: model.fundamental_hz,
            bow_beta: model.bowed_beta,
            regime_label: model.bowed_regime_label,
            string_harmonics: &model.bowed_string_harmonics,
            radiated_harmonics: &model.bowed_radiated_harmonics,
            soundbox_curve_norm: &model.bowed_soundbox_curve,
            helmholtz_hz: model.helmholtz_hz,
            top_plate_hz: model.top_plate_hz,
            bridge_hill_hz: model.bridge_hill_hz,
            dipole_cancel_hz: model.dipole_cancel_hz,
            dipole_cancel_db: model.dipole_cancel_db,
        }
    } else {
        AcousticsPlotData::Modal {
            modes: &model.modal_modes,
            fundamental_hz: model.fundamental_hz,
            helmholtz_hz: model.helmholtz_hz,
            top_plate_hz: model.top_plate_hz,
            quality_q: model.quality_q,
            is_string: model.is_string,
        }
    }
}

pub fn create(
    params: Arc<MeshPluginParams>,
    shared: Arc<SharedPluginState>,
) -> Option<Box<dyn Editor>> {
    let egui_state = params.editor_state.clone();
    let gui_state = EditorGuiState::new(params, shared);

    create_egui_editor(
        egui_state.clone(),
        gui_state,
        |ctx, _state| {
            apply_studio_theme(ctx);
        },
        move |ctx, setter, state| {
            // Smooth ~60 Hz UI refresh while editor window is open for live MIDI & VU meters
            ctx.request_repaint_after(Duration::from_millis(16));
            ResizableWindow::new("mesh_acoustic_vst_resizable")
                .min_size(Vec2::new(760.0, 520.0))
                .show(ctx, egui_state.as_ref(), |ui| {
                    state.show(ui, ctx, setter, None);
                });
        },
    )
}


fn draw_top_header_bar(
    ui: &mut Ui,
    state: &mut EditorGuiState,
    midi_snap: &MidiTelemetrySnapshot,
    accent: InstrumentAccent,
    live_energy: f32,
    neon_frame_tex: Option<TextureId>,
) {
    let hdr_resp = header_bar_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.set_height(26.0);
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            // Minimal etched hardware brand mark + live neon power LED
            let (led_rect, _) =
                ui.allocate_exact_size(Vec2::new(14.0, 14.0), egui::Sense::hover());
            if ui.is_rect_visible(led_rect) {
                let p = ui.painter();
                paint_neon_circle_glow(
                    p,
                    led_rect.center(),
                    4.0,
                    accent.primary,
                    0.65 + live_energy * 0.75,
                );
                p.circle_filled(led_rect.center(), 3.8, accent.primary);
            }

            ui.label(
                RichText::new("PHYSBOX")
                    .font(FontId::new(14.0, FontFamily::Proportional))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new("ACOUSTIC")
                    .font(FontId::new(11.0, FontFamily::Monospace))
                    .color(with_alpha(accent.primary, 215)),
            );

            ui.add_space(12.0);

            // Recessed LCD Preset Bay (< | Instrument Name | > | Load)
            let factories = factory_presets();
            let current_id = state
                .cached_ui
                .as_ref()
                .map(|c| c.preset_id.as_str())
                .unwrap_or("");
            let current_name = state
                .cached_ui
                .as_ref()
                .map(|c| c.preset_name.as_str())
                .unwrap_or("Select Preset");

            let current_factory_idx = factories.iter().position(|p| p.id == current_id);

            if ui
                .add(egui::Button::new("◀").min_size(Vec2::new(24.0, 24.0)))
                .on_hover_text("Previous instrument")
                .clicked()
                && !factories.is_empty()
            {
                let next_idx = match current_factory_idx {
                    Some(0) | None => factories.len() - 1,
                    Some(i) => i - 1,
                };
                state.shared.select_factory_preset(next_idx);
            }

            let combo_w = (ui.available_width() - 320.0).clamp(130.0, 240.0);
            ComboBox::from_id_salt("mesh_factory_preset_combo")
                .width(combo_w)
                .selected_text(
                    RichText::new(current_name)
                        .font(FontId::new(12.0, FontFamily::Proportional))
                        .strong()
                        .color(TEXT_PRIMARY),
                )
                .show_ui(ui, |ui| {
                    for (idx, preset) in factories.iter().enumerate() {
                        let is_sel = current_factory_idx == Some(idx);
                        let row_label = format!("{}  [{}]", preset.name, preset.category);
                        if ui.selectable_label(is_sel, row_label).clicked() {
                            state.shared.select_factory_preset(idx);
                        }
                    }
                });

            if ui
                .add(egui::Button::new("▶").min_size(Vec2::new(24.0, 24.0)))
                .on_hover_text("Next instrument")
                .clicked()
                && !factories.is_empty()
            {
                let next_idx = match current_factory_idx {
                    Some(i) => (i + 1) % factories.len(),
                    None => 0,
                };
                state.shared.select_factory_preset(next_idx);
            }

            if ui
                .add(
                    egui::Button::new(
                        RichText::new("BANK")
                            .font(FontId::new(10.0, FontFamily::Monospace))
                            .strong()
                            .color(if state.show_bank_drawer {
                                accent.primary
                            } else {
                                TEXT_SECONDARY
                            }),
                    )
                    .fill(if state.show_bank_drawer {
                        with_alpha(accent.primary, 28)
                    } else {
                        Color32::from_rgba_unmultiplied(24, 24, 28, 215)
                    })
                    .stroke(egui::Stroke::new(
                        1.0_f32,
                        if state.show_bank_drawer {
                            with_alpha(accent.primary, 150)
                        } else {
                            Color32::from_rgb(56, 56, 62)
                        },
                    ))
                    .min_size(Vec2::new(48.0, 24.0)),
                )
                .on_hover_text("Toggle searchable categorized Preset Bank drawer")
                .clicked()
            {
                state.show_bank_drawer = !state.show_bank_drawer;
            }

            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Load...")
                            .font(FontId::new(11.0, FontFamily::Proportional))
                            .color(TEXT_SECONDARY),
                    )
                    .min_size(Vec2::new(54.0, 24.0)),
                )
                .on_hover_text("Load any Mesh .meshvst / .json export (or drag & drop onto window)")
                .clicked()
            {
                state.file_browser.open();
            }

            // Right side: PLAY | FX | LAB tabs | KEYS toggle | Neon Stereo VU
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                draw_stereo_vu_meter(ui, midi_snap.peak_l, midi_snap.peak_r);
                ui.add_space(6.0);

                let keys_on = state.show_keyboard;
                let keys_btn = egui::Button::new(
                    RichText::new("KEYS")
                        .font(FontId::new(10.0, FontFamily::Monospace))
                        .strong()
                        .color(if keys_on {
                            accent.primary
                        } else {
                            TEXT_MUTED
                        }),
                )
                .fill(if keys_on {
                    with_alpha(accent.primary, 26)
                } else {
                    Color32::from_rgba_unmultiplied(24, 24, 28, 215)
                })
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    if keys_on {
                        with_alpha(accent.primary, 150)
                    } else {
                        Color32::from_rgb(56, 56, 62)
                    },
                ))
                .min_size(Vec2::new(46.0, 24.0));
                if ui
                    .add(keys_btn)
                    .on_hover_text("Show or hide the on-screen & QWERTY audition keyboard")
                    .clicked()
                {
                    state.show_keyboard = !state.show_keyboard;
                }

                let seq_active = state.shared.sequencer_config().enabled;
                let seq_lbl = if seq_active { "● SEQ" } else { "SEQ" };
                for (mode, lbl, col) in [
                    (EditorViewMode::Lab, "LAB", accent.secondary),
                    (EditorViewMode::Fx, "FX", ACCENT_VIOLET),
                    (EditorViewMode::Seq, seq_lbl, ACCENT_AMBER),
                    (EditorViewMode::Play, "PLAY", accent.primary),
                ] {
                    let is_sel = state.view_mode == mode;
                    let highlight = is_sel || (mode == EditorViewMode::Seq && seq_active);
                    let tab_btn = egui::Button::new(
                        RichText::new(lbl)
                            .font(FontId::new(10.0, FontFamily::Monospace))
                            .strong()
                            .color(if highlight { col } else { TEXT_SECONDARY }),
                    )
                    .fill(if is_sel {
                        with_alpha(col, 32)
                    } else if mode == EditorViewMode::Seq && seq_active {
                        with_alpha(col, 18)
                    } else {
                        Color32::from_rgba_unmultiplied(24, 24, 28, 215)
                    })
                    .stroke(egui::Stroke::new(
                        1.0_f32,
                        if highlight {
                            with_alpha(col, 165)
                        } else {
                            Color32::from_rgb(56, 56, 62)
                        },
                    ))
                    .min_size(Vec2::new(44.0, 24.0));
                    if ui.add(tab_btn).clicked() {
                        state.view_mode = mode;
                    }
                }
            });
        });
    });
    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        hdr_resp.response.rect,
        10,
        accent.primary,
        0.25 + live_energy * 0.55,
    );
}

/// 3-Layer Sound Stack mixer panel matching the v3 neon carbon design.
fn draw_three_layer_stack_panel(
    ui: &mut Ui,
    shared: &Arc<SharedPluginState>,
    selected_layer: &mut usize,
    accent: InstrumentAccent,
    neon_frame_tex: Option<TextureId>,
    panel_w: f32,
    panel_h: f32,
) {
    let preset = shared.preset();
    let factories = factory_presets();
    let layer_colors = [ACCENT_CYAN, ACCENT_AMBER, ACCENT_ROSE];

    let inner_w = (panel_w - 16.0).max(260.0);
    let card_resp = studio_card()
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.set_min_width(inner_w);
        ui.set_max_width(inner_w);
        ui.set_min_height((panel_h - 14.0).max(150.0));

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("3-LAYER STACK")
                    .font(FontId::new(10.5, FontFamily::Monospace))
                    .strong()
                    .color(TEXT_SECONDARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let active_count = (if preset.layer1_enabled { 1 } else { 0 })
                    + preset.extra_layers.iter().filter(|l| l.enabled).count();
                ui.label(
                    RichText::new(format!("{active_count}/3 ACTIVE"))
                        .font(FontId::new(9.5, FontFamily::Monospace))
                        .color(accent.primary),
                );
            });
        });
        ui.add_space(2.0);

        // Render Layers 0, 1, 2
        for (layer_idx, &col) in layer_colors.iter().enumerate() {
            let (enabled, muted, solo, name, kind_tag, mut vol_pct, mut pan_pct, mut trans) =
                if layer_idx == 0 {
                    (
                        preset.layer1_enabled,
                        preset.layer1_muted,
                        preset.layer1_solo,
                        preset.name.clone(),
                        short_kind_tag(preset.instrument_kind),
                        preset.layer1_volume * 100.0,
                        preset.layer1_pan * 100.0,
                        preset.layer1_transpose as i32,
                    )
                } else if let Some(extra) = preset.extra_layers.get(layer_idx - 1) {
                    (
                        extra.enabled,
                        extra.muted,
                        extra.solo,
                        extra.name.clone(),
                        short_kind_tag(extra.instrument_kind),
                        extra.volume * 100.0,
                        extra.pan * 100.0,
                        extra.transpose_semitones as i32,
                    )
                } else {
                    (
                        false,
                        false,
                        false,
                        "+ Add Layer...".to_string(),
                        "EMPTY",
                        65.0,
                        if layer_idx == 1 { -18.0 } else { 22.0 },
                        0,
                    )
                };

            let is_selected = *selected_layer == layer_idx;
            let row_frame = egui::Frame::NONE
                .fill(if is_selected {
                    Color32::from_rgb(27, 31, 40)
                } else if enabled {
                    Color32::from_rgb(20, 23, 30)
                } else {
                    Color32::from_rgb(15, 17, 22)
                })
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    if is_selected {
                        Color32::from_rgba_unmultiplied(255, 255, 255, 34)
                    } else {
                        Color32::from_rgba_unmultiplied(255, 255, 255, 14)
                    },
                ))
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(egui::Margin {
                    left: 9,
                    right: 6,
                    top: 3,
                    bottom: 3,
                });

            let row_resp = row_frame.show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.set_min_width((inner_w - 18.0).max(220.0));
                ui.vertical(|ui| {
                    // Top sub-row: Power LED + Layer # + Preset Picker + Engine Badge
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        let led_btn = egui::Button::new(
                            RichText::new(format!("{}", layer_idx + 1))
                                .font(FontId::new(10.0, FontFamily::Monospace))
                                .strong()
                                .color(if enabled { Color32::BLACK } else { TEXT_MUTED }),
                        )
                        .fill(if enabled {
                            col
                        } else {
                            Color32::from_rgb(36, 38, 44)
                        })
                        .min_size(Vec2::new(18.0, 18.0));
                        if ui
                            .add(led_btn)
                            .on_hover_text("Enable / disable this sound layer")
                            .clicked()
                        {
                            shared.mutate_preset(|cur| {
                                if layer_idx == 0 {
                                    cur.layer1_enabled = !cur.layer1_enabled;
                                } else {
                                    let slot = layer_idx - 1;
                                    if slot < cur.extra_layers.len() {
                                        cur.extra_layers[slot].enabled =
                                            !cur.extra_layers[slot].enabled;
                                    } else if let Some(first) = factories.get(4).or_else(|| factories.first()) {
                                        while cur.extra_layers.len() <= slot {
                                            let mut lp = LayerPreset::from_preset(first, 0.58, if layer_idx == 1 { -0.18 } else { 0.22 }, 0);
                                            lp.enabled = cur.extra_layers.len() == slot;
                                            cur.extra_layers.push(lp);
                                        }
                                    }
                                }
                            });
                        }

                        let combo_w = (inner_w - 135.0).clamp(95.0, 195.0);
                        ComboBox::from_id_salt(("layer_preset_combo", layer_idx))
                            .width(combo_w)
                            .selected_text(
                                RichText::new(&name)
                                    .font(FontId::new(10.5, FontFamily::Proportional))
                                    .color(if enabled { TEXT_PRIMARY } else { TEXT_MUTED }),
                            )
                            .show_ui(ui, |ui| {
                                for fp in factories {
                                    if ui.selectable_label(fp.name == name, &fp.name).clicked() {
                                        shared.load_preset_into_layer(layer_idx, fp);
                                        *selected_layer = layer_idx;
                                    }
                                }
                            });

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let has_slot = layer_idx == 0 || preset.extra_layers.get(layer_idx - 1).is_some();
                            let edit_btn = egui::Button::new(
                                RichText::new(if is_selected { "EDITING" } else { kind_tag })
                                    .font(FontId::new(8.5, FontFamily::Monospace))
                                    .strong()
                                    .color(if is_selected {
                                        Color32::BLACK
                                    } else if enabled {
                                        col
                                    } else {
                                        TEXT_MUTED
                                    }),
                            )
                            .fill(if is_selected {
                                col
                            } else {
                                Color32::from_rgba_unmultiplied(24, 26, 32, 180)
                            })
                            .corner_radius(egui::CornerRadius::same(4))
                            .min_size(Vec2::new(42.0, 17.0));
                            if ui
                                .add_enabled(has_slot, edit_btn)
                                .on_hover_text("Focus this layer's main controls & articulations below")
                                .clicked()
                            {
                                *selected_layer = layer_idx;
                            }
                        });
                    });

                    // Bottom sub-row: Vol % + Pan + Transpose + M / S (disabled when layer slot is empty)
                    let has_layer = layer_idx == 0 || preset.extra_layers.get(layer_idx - 1).is_some();
                    ui.add_space(1.0);
                    ui.add_enabled_ui(has_layer, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(RichText::new("Vol").size(9.5).color(TEXT_MUTED));
                        if ui
                            .add(
                                egui::DragValue::new(&mut vol_pct)
                                    .range(0.0..=200.0)
                                    .speed(1.0)
                                    .suffix("%")
                                    .fixed_decimals(0),
                            )
                            .changed()
                        {
                            let v = (vol_pct * 0.01).clamp(0.0, 2.0);
                            shared.mutate_preset(|cur| {
                                if layer_idx == 0 {
                                    cur.layer1_volume = v;
                                } else if let Some(ex) = cur.extra_layers.get_mut(layer_idx - 1) {
                                    ex.volume = v;
                                }
                            });
                        }

                        ui.label(RichText::new("Pan").size(9.5).color(TEXT_MUTED));
                        if ui
                            .add(
                                egui::DragValue::new(&mut pan_pct)
                                    .range(-100.0..=100.0)
                                    .speed(1.0)
                                    .fixed_decimals(0),
                            )
                            .changed()
                        {
                            let p = (pan_pct * 0.01).clamp(-1.0, 1.0);
                            shared.mutate_preset(|cur| {
                                if layer_idx == 0 {
                                    cur.layer1_pan = p;
                                } else if let Some(ex) = cur.extra_layers.get_mut(layer_idx - 1) {
                                    ex.pan = p;
                                }
                            });
                        }

                        if ui
                            .add(
                                egui::DragValue::new(&mut trans)
                                    .range(-24..=24)
                                    .speed(0.2)
                                    .suffix(" st"),
                            )
                            .changed()
                        {
                            let t = trans.clamp(-24, 24) as i8;
                            shared.mutate_preset(|cur| {
                                if layer_idx == 0 {
                                    cur.layer1_transpose = t;
                                } else if let Some(ex) = cur.extra_layers.get_mut(layer_idx - 1) {
                                    ex.transpose_semitones = t;
                                }
                            });
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let s_btn = egui::Button::new(
                                RichText::new("S")
                                    .size(9.5)
                                    .strong()
                                    .color(if solo { Color32::BLACK } else { TEXT_MUTED }),
                            )
                            .fill(if solo {
                                ACCENT_AMBER
                            } else {
                                Color32::from_rgb(28, 30, 36)
                            })
                            .min_size(Vec2::new(20.0, 18.0));
                            if ui.add(s_btn).on_hover_text("Solo layer").clicked() {
                                shared.mutate_preset(|cur| {
                                    if layer_idx == 0 {
                                        cur.layer1_solo = !cur.layer1_solo;
                                    } else if let Some(ex) = cur.extra_layers.get_mut(layer_idx - 1) {
                                        ex.solo = !ex.solo;
                                    }
                                });
                            }

                            let m_btn = egui::Button::new(
                                RichText::new("M")
                                    .size(9.5)
                                    .strong()
                                    .color(if muted { Color32::WHITE } else { TEXT_MUTED }),
                            )
                            .fill(if muted {
                                ACCENT_ROSE
                            } else {
                                Color32::from_rgb(28, 30, 36)
                            })
                            .min_size(Vec2::new(20.0, 18.0));
                            if ui.add(m_btn).on_hover_text("Mute layer").clicked() {
                                shared.mutate_preset(|cur| {
                                    if layer_idx == 0 {
                                        cur.layer1_muted = !cur.layer1_muted;
                                    } else if let Some(ex) = cur.extra_layers.get_mut(layer_idx - 1) {
                                        ex.muted = !ex.muted;
                                    }
                                });
                            }
                        });
                    });
                    });
                });
            });
            // Crisp 3px left accent rail (modern restrained color hierarchy!)
            let r = row_resp.response.rect;
            let rail = egui::Rect::from_min_max(
                egui::pos2(r.left() + 1.0, r.top() + 3.0),
                egui::pos2(r.left() + 4.0, r.bottom() - 3.0),
            );
            ui.painter().rect_filled(
                rail,
                egui::CornerRadius::same(2),
                if is_selected {
                    col
                } else if enabled {
                    with_alpha(col, 130)
                } else {
                    Color32::from_rgb(48, 52, 62)
                },
            );
            ui.add_space(2.0);
        }
    });
    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        card_resp.response.rect,
        10,
        accent.primary,
        0.22,
    );
}

fn short_kind_tag(kind: InstrumentKind) -> &'static str {
    match kind {
        InstrumentKind::WindBore => "WIND",
        InstrumentKind::BowedString => "STRING",
        InstrumentKind::PluckedString => "PLUCK",
        InstrumentKind::ModalPercussion => "MODAL",
    }
}

/// Boutique hardware hero control deck for the clean `Play` front face:
/// Per-layer selector (`[L1] [L2] [L3]`) + Articulation / Keyswitch pill bar + main controls.
#[allow(clippy::too_many_arguments)]
fn draw_hero_play_deck(
    ui: &mut Ui,
    params: &MeshPluginParams,
    shared: &Arc<SharedPluginState>,
    setter: &ParamSetter<'_>,
    selected_layer: &mut usize,
    macro_mode: MacroUiMode,
    accent: InstrumentAccent,
    live_energy: f32,
    knob_cap_tex: Option<TextureId>,
    glow_tex: Option<TextureId>,
    neon_frame_tex: Option<TextureId>,
) {
    let preset = shared.preset();
    // Clamp selected_layer to Layer 0 if the selected extra layer doesn't exist
    if *selected_layer > 0 && preset.extra_layers.get(*selected_layer - 1).is_none() {
        *selected_layer = 0;
    }
    let layer_idx = *selected_layer;
    let layer_colors = [ACCENT_CYAN, ACCENT_AMBER, ACCENT_ROSE];
    let layer_accent = layer_colors[layer_idx.min(2)];

    let eff_macro_mode = if layer_idx == 0 {
        macro_mode
    } else if let Some(ex) = preset.extra_layers.get(layer_idx - 1) {
        macro_ui_mode_for_kind(ex.instrument_kind)
    } else {
        macro_mode
    };
    let labels = MacroKnobLabels::for_mode(eff_macro_mode);

    let active_art = if layer_idx == 0 {
        shared.active_articulation()
    } else if let Some(ex) = preset.extra_layers.get(layer_idx - 1) {
        ex.articulation.unwrap_or_else(|| {
            crate::preset::ArticulationMode::default_for_kind(
                ex.instrument_kind,
                false,
                ex.membrane.is_some(),
            )
        })
    } else {
        shared.active_articulation()
    };

    let keyswitches = if layer_idx == 0 {
        preset.effective_keyswitches()
    } else if let Some(ex) = preset.extra_layers.get(layer_idx - 1) {
        crate::preset::KeyswitchEntry::defaults_for_kind(ex.instrument_kind, ex.membrane.is_some())
    } else {
        preset.effective_keyswitches()
    };

    let ks_oct = params.current_keyswitch_octave();
    let ks_offset = ks_oct.semitone_offset();

    let deck_resp = studio_card().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.set_min_height(140.0);

        // Layer Focus Pills ([L1] [L2] [L3]) + Articulation / Keyswitch Pill Bar
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
            for (li, &col) in layer_colors.iter().enumerate() {
                let exists = li == 0 || preset.extra_layers.get(li - 1).is_some();
                let is_sel = layer_idx == li;
                let btn = egui::Button::new(
                    RichText::new(format!("L{}", li + 1))
                        .font(FontId::new(9.5, FontFamily::Monospace))
                        .strong()
                        .color(if is_sel {
                            Color32::BLACK
                        } else if exists {
                            col
                        } else {
                            TEXT_MUTED
                        }),
                )
                .fill(if is_sel {
                    col
                } else {
                    Color32::from_rgba_unmultiplied(22, 24, 30, 215)
                })
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    if is_sel { col } else { Color32::from_rgb(52, 54, 62) },
                ))
                .corner_radius(egui::CornerRadius::same(5))
                .min_size(Vec2::new(26.0, 21.0));
                if ui
                    .add_enabled(exists, btn)
                    .on_hover_text(format!("Edit Layer {} main controls & articulation", li + 1))
                    .clicked()
                {
                    *selected_layer = li;
                }
            }

            ui.add_space(4.0);
            for ks in &keyswitches {
                let is_active = active_art == ks.mode;
                let note_prefix = if layer_idx == 0 {
                    if let Some(off) = ks_offset {
                        let n = (ks.midi_note as i16 + off).clamp(0, 127) as u8;
                        format!("[{}] ", midi_note_name(n))
                    } else {
                        String::new()
                    }
                } else {
                    String::new()
                };
                let pill_label = format!("{note_prefix}{}", ks.mode.label());
                let pill_col = if ks.momentary {
                    ACCENT_ROSE
                } else {
                    layer_accent
                };
                let btn = egui::Button::new(
                    RichText::new(pill_label)
                        .font(FontId::new(9.5, FontFamily::Monospace))
                        .strong()
                        .color(if is_active {
                            Color32::WHITE
                        } else {
                            TEXT_SECONDARY
                        }),
                )
                .fill(if is_active {
                    with_alpha(pill_col, 72)
                } else {
                    Color32::from_rgba_unmultiplied(22, 24, 30, 215)
                })
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    if is_active {
                        pill_col
                    } else {
                        Color32::from_rgb(52, 54, 62)
                    },
                ))
                .corner_radius(egui::CornerRadius::same(6))
                .min_size(Vec2::new(46.0, 21.0));

                if ui.add(btn).clicked() {
                    if layer_idx == 0 {
                        shared.audition_queue.push_set_articulation(ks.mode);
                    } else {
                        let slot = layer_idx - 1;
                        let mode = ks.mode;
                        shared.mutate_preset(|cur| {
                            if let Some(ex) = cur.extra_layers.get_mut(slot) {
                                ex.articulation = Some(mode);
                            }
                        });
                    }
                }
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ComboBox::from_id_salt("ks_octave_combo")
                    .width(74.0)
                    .selected_text(
                        RichText::new(format!("KS: {}", ks_oct.short_label()))
                            .font(FontId::new(9.5, FontFamily::Monospace))
                            .color(ACCENT_AMBER),
                    )
                    .show_ui(ui, |ui| {
                        for opt in [
                            KeyswitchOctave::C0,
                            KeyswitchOctave::CMinus1,
                            KeyswitchOctave::C1,
                            KeyswitchOctave::Off,
                        ] {
                            if ui
                                .selectable_label(ks_oct == opt, format!("KS: {}", opt.short_label()))
                                .clicked()
                            {
                                setter.begin_set_parameter(&params.keyswitch_octave);
                                setter.set_parameter(&params.keyswitch_octave, opt);
                                setter.end_set_parameter(&params.keyswitch_octave);
                            }
                        }
                    });
            });
        });
        ui.add_space(4.0);

        if layer_idx > 0 {
            if let Some(ex) = preset.extra_layers.get(layer_idx - 1) {
                let mut drv = ex.drive;
                let mut brt = ex.brightness;
                let mut dmp = ex.damping;
                let mut vib = ex.vibrato * 100.0;
                let mut atk = ex.attack_ms;
                let mut rel = ex.release_ms;
                let mut dirty = false;

                let avail_w = ui.available_width().max(480.0);
                let dial_w = ((avail_w - 170.0) / 6.0).clamp(58.0, 88.0);
                let total_w = dial_w * 6.0 + 148.0 + 7.0 * 6.0;
                let side_pad = ((avail_w - total_w) * 0.5).max(4.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(side_pad);
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if fx_view::draw_layer_scalar_control(
                        ui,
                        labels.breath_drive,
                        &mut drv,
                        0.25..=2.00,
                        "x",
                        2,
                        layer_accent,
                        dial_w,
                    ) {
                        dirty = true;
                    }
                    if fx_view::draw_layer_scalar_control(
                        ui,
                        labels.embouchure_brightness,
                        &mut brt,
                        -1.00..=1.00,
                        "",
                        2,
                        accent.secondary,
                        dial_w,
                    ) {
                        dirty = true;
                    }
                    if fx_view::draw_layer_scalar_control(
                        ui,
                        labels.bell_damping,
                        &mut dmp,
                        0.25..=2.50,
                        "x",
                        2,
                        layer_accent,
                        dial_w,
                    ) {
                        dirty = true;
                    }
                    if fx_view::draw_layer_scalar_control(
                        ui,
                        labels.vibrato_depth,
                        &mut vib,
                        0.0..=100.0,
                        "%",
                        0,
                        ACCENT_CYAN,
                        dial_w,
                    ) {
                        dirty = true;
                    }
                    if fx_view::draw_layer_scalar_control(
                        ui,
                        "Attack",
                        &mut atk,
                        1.5..=250.0,
                        " ms",
                        0,
                        accent.secondary,
                        dial_w,
                    ) {
                        dirty = true;
                    }
                    if fx_view::draw_layer_scalar_control(
                        ui,
                        labels.release_ms,
                        &mut rel,
                        10.0..=2000.0,
                        " ms",
                        0,
                        accent.secondary,
                        dial_w,
                    ) {
                        dirty = true;
                    }

                    // Global Reverb & Master Gain trims remain reachable on every layer
                    ui.add(
                        MacroKnob::new(
                            &params.reverb_mix,
                            setter,
                            labels.reverb_mix,
                            ACCENT_VIOLET,
                        )
                        .with_diameter(42.0)
                        .with_cap_texture(knob_cap_tex)
                        .with_glow_texture(glow_tex)
                        .with_norm_override(params.host_norm(&params.reverb_mix)),
                    );
                    ui.add(
                        MacroKnob::new(
                            &params.master_gain,
                            setter,
                            labels.master_gain,
                            ACCENT_EMERALD,
                        )
                        .with_diameter(42.0)
                        .with_cap_texture(knob_cap_tex)
                        .with_glow_texture(glow_tex)
                        .with_norm_override(params.host_norm(&params.master_gain)),
                    );
                });

                if dirty {
                    let slot = layer_idx - 1;
                    shared.mutate_preset(|cur| {
                        if let Some(dst) = cur.extra_layers.get_mut(slot) {
                            dst.drive = drv;
                            dst.brightness = brt;
                            dst.damping = dmp;
                            dst.vibrato = (vib * 0.01).clamp(0.0, 1.0);
                            dst.attack_ms = atk;
                            dst.release_ms = rel;
                        }
                    });
                }
                return;
            }
        }

        let avail_w = ui.available_width().max(480.0);
        let hero_d = if avail_w < 680.0 { 42.0_f32 } else { 46.0_f32 };
        let trim_d = if avail_w < 680.0 { 36.0_f32 } else { 40.0_f32 };
        let hero_w = hero_d + 32.0;
        let trim_w = trim_d + 22.0;
        let content_w = 4.0 * hero_w + 3.0 * trim_w + 2.0; // 4 hero + 3 trim + divider
        let gap = ((avail_w - content_w - 16.0) / 7.0).clamp(4.0, 30.0);
        let total_row_w = content_w + 7.0 * gap;
        let side_pad = ((avail_w - total_row_w) * 0.5).max(4.0);

        // Cohesive restrained palette: primary 4 knobs in focused layer accent, 3 trim knobs in muted slate-accent
        let trim_col = theme::lerp_color(layer_accent, Color32::from_rgb(180, 190, 208), 0.42);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(side_pad);
            ui.spacing_mut().item_spacing.x = gap;

            ui.add(
                MacroKnob::new(
                    &params.breath_drive,
                    setter,
                    labels.breath_drive,
                    layer_accent,
                )
                .with_diameter(hero_d)
                .with_cap_texture(knob_cap_tex)
                .with_glow_texture(glow_tex)
                .with_hint(labels.hint_breath_drive)
                .with_norm_override(params.host_norm(&params.breath_drive)),
            );

            ui.add(
                MacroKnob::new(
                    &params.embouchure_brightness,
                    setter,
                    labels.embouchure_brightness,
                    layer_accent,
                )
                .with_diameter(hero_d)
                .with_cap_texture(knob_cap_tex)
                .with_glow_texture(glow_tex)
                .with_hint(labels.hint_embouchure_brightness)
                .with_norm_override(params.host_norm(&params.embouchure_brightness)),
            );

            ui.add(
                MacroKnob::new(
                    &params.bell_damping,
                    setter,
                    labels.bell_damping,
                    layer_accent,
                )
                .with_diameter(hero_d)
                .with_cap_texture(knob_cap_tex)
                .with_glow_texture(glow_tex)
                .with_hint(labels.hint_bell_damping)
                .with_norm_override(params.host_norm(&params.bell_damping)),
            );

            ui.add(
                MacroKnob::new(
                    &params.reverb_mix,
                    setter,
                    labels.reverb_mix,
                    layer_accent,
                )
                .with_diameter(hero_d)
                .with_cap_texture(knob_cap_tex)
                .with_glow_texture(glow_tex)
                .with_hint(labels.hint_reverb_mix)
                .with_norm_override(params.host_norm(&params.reverb_mix)),
            );

            // Subtle etched vertical hardware divider before Release + Output Trim
            let (div_rect, _) = ui.allocate_exact_size(Vec2::new(2.0, 76.0), egui::Sense::hover());
            ui.painter().line_segment(
                [
                    Pos2::new(div_rect.center().x, div_rect.top() + 8.0),
                    Pos2::new(div_rect.center().x, div_rect.bottom() - 8.0),
                ],
                egui::Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 20)),
            );

            ui.add(
                MacroKnob::new(
                    &params.vibrato_depth,
                    setter,
                    labels.vibrato_depth,
                    trim_col,
                )
                .with_diameter(trim_d)
                .with_cap_texture(knob_cap_tex)
                .with_glow_texture(glow_tex)
                .with_hint(labels.hint_vibrato_depth)
                .with_norm_override(params.host_norm(&params.vibrato_depth)),
            );

            ui.add(
                MacroKnob::new(
                    &params.release_ms,
                    setter,
                    labels.release_ms,
                    trim_col,
                )
                .with_diameter(trim_d)
                .with_cap_texture(knob_cap_tex)
                .with_glow_texture(glow_tex)
                .with_hint(labels.hint_release_ms)
                .with_norm_override(params.host_norm(&params.release_ms)),
            );

            ui.add(
                MacroKnob::new(
                    &params.master_gain,
                    setter,
                    labels.master_gain,
                    ACCENT_EMERALD,
                )
                .with_diameter(trim_d)
                .with_cap_texture(knob_cap_tex)
                .with_glow_texture(glow_tex)
                .with_hint(labels.hint_master_gain)
                .with_norm_override(params.host_norm(&params.master_gain)),
            );
        });
    });

    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        deck_resp.response.rect,
        11,
        accent.primary,
        0.24 + live_energy * 0.55,
    );
}

/// Applies a live graph-drag edit action from the Lab Acoustics Plot to the active preset & DSP patch.
fn apply_plot_edit_action(shared: &SharedPluginState, action: PlotEditAction) {
    shared.mutate_preset(|preset| match action {
        PlotEditAction::SetWindBellCutoffHz(hz) => {
            if let Some(ref mut w) = preset.wind {
                w.bell_cutoff_hz = hz.clamp(380.0, 7500.0);
            }
        }
        PlotEditAction::SculptWindImpedance {
            freq_hz,
            target_peak_ratio,
        } => {
            if let Some(ref mut w) = preset.wind {
                if let Some(ref mut grid) = w.impedance_grid {
                    if !grid.mag_norm.is_empty() && grid.f_step > 0.0 {
                        let max_z = grid
                            .mag_norm
                            .iter()
                            .copied()
                            .fold(2.0_f32, f32::max);
                        let target_z = (target_peak_ratio * max_z).clamp(0.25, max_z * 1.15);
                        let sigma_hz = ((grid.mag_norm.len() as f32) * grid.f_step * 0.045).max(38.0);
                        for (i, z) in grid.mag_norm.iter_mut().enumerate() {
                            let f = grid.f_min + (i as f32) * grid.f_step;
                            let d = (f - freq_hz) / sigma_hz;
                            let influence = (-0.5 * d * d).exp();
                            if influence > 0.02 {
                                *z = (*z + (target_z - *z) * (0.65 * influence)).clamp(0.2, 48.0);
                            }
                        }
                    }
                }
                // Also nudge any matching discrete mode peak for presets without a dense grid
                for (idx, &mf) in w.resonant_modes_hz.iter().enumerate() {
                    if (mf - freq_hz).abs() < 120.0 {
                        if let Some(pk) = w.mode_impedance_peaks.get_mut(idx) {
                            *pk = (target_peak_ratio * 14.0).clamp(0.8, 28.0);
                        }
                    }
                }
            }
        }
        PlotEditAction::SetBowedHelmholtz { freq_hz, q } => {
            if let Some(ref mut b) = preset.bowed {
                if let Some(ref mut sb) = b.soundbox {
                    sb.helmholtz_hz = Some(freq_hz.clamp(45.0, 320.0));
                    sb.helmholtz_q = q.clamp(3.0, 22.0);
                }
            }
        }
        PlotEditAction::SetBowedTopPlateHz(hz) => {
            if let Some(ref mut b) = preset.bowed {
                if let Some(ref mut sb) = b.soundbox {
                    sb.top_plate_hz = hz.clamp(90.0, 680.0);
                }
            }
        }
        PlotEditAction::SetBowedDipole { freq_hz, dip_db } => {
            if let Some(ref mut b) = preset.bowed {
                if let Some(ref mut sb) = b.soundbox {
                    sb.dipole_cancel_hz = freq_hz.clamp(220.0, 2400.0);
                    sb.dipole_cancel_db = dip_db.clamp(0.5, 14.0);
                }
            }
        }
        PlotEditAction::SetBowedBridgeHill { freq_hz, gain_db } => {
            if let Some(ref mut b) = preset.bowed {
                if let Some(ref mut sb) = b.soundbox {
                    sb.bridge_hill_hz = freq_hz.clamp(750.0, 5200.0);
                    sb.bridge_hill_gain_db = gain_db.clamp(0.5, 14.0);
                }
            }
        }
        PlotEditAction::EditModalMode {
            index,
            freq_hz,
            gain,
        } => {
            if let Some(ref mut m) = preset.modal {
                if let Some(mode) = m.modes.get_mut(index) {
                    mode.freq_hz = freq_hz.clamp(45.0, 12_000.0);
                    mode.gain = gain.clamp(0.03, 1.5);
                }
                if index == 0 {
                    m.fundamental_hz = freq_hz.clamp(45.0, 4000.0);
                }
            }
        }
        PlotEditAction::SetModalHelmholtzHz(hz) => {
            if let Some(ref mut m) = preset.modal {
                if let Some(ref mut sb) = m.soundbox {
                    sb.helmholtz_hz = Some(hz.clamp(45.0, 420.0));
                }
            } else if let Some(ref mut s) = preset.string {
                if let Some(ref mut sb) = s.soundbox {
                    sb.helmholtz_hz = Some(hz.clamp(45.0, 420.0));
                }
            }
        }
        PlotEditAction::SetModalTopPlateHz(hz) => {
            if let Some(ref mut m) = preset.modal {
                if let Some(ref mut sb) = m.soundbox {
                    sb.top_plate_hz = hz.clamp(90.0, 900.0);
                }
            } else if let Some(ref mut s) = preset.string {
                if let Some(ref mut sb) = s.soundbox {
                    sb.top_plate_hz = hz.clamp(90.0, 900.0);
                }
            }
        }
    });
}

/// Compact, directly editable (typeable + draggable) Physics Inspector card in the `LAB` view.
fn draw_lab_physics_editor_card(
    ui: &mut Ui,
    shared: &SharedPluginState,
    accent: InstrumentAccent,
    neon_frame_tex: Option<TextureId>,
    card_width: f32,
) {
    let preset = shared.preset();
    let factories = factory_presets();
    let factory_idx = factories.iter().position(|f| f.id == preset.id);

    let card_resp = studio_card().show(ui, |ui| {
        let target_w = (card_width - 20.0).max(200.0);
        ui.set_min_width(target_w);
        ui.set_max_width(target_w);
        ui.horizontal(|ui| {
            let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
            paint_neon_circle_glow(ui.painter(), dot_rect.center(), 3.0, accent.secondary, 0.7);
            ui.painter()
                .circle_filled(dot_rect.center(), 3.0, accent.secondary);
            ui.label(
                RichText::new("EDITABLE PHYSICS")
                    .font(FontId::new(10.5, FontFamily::Proportional))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(idx) = factory_idx {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Reset")
                                    .font(FontId::new(9.5, FontFamily::Monospace))
                                    .color(TEXT_SECONDARY),
                            )
                            .min_size(Vec2::new(46.0, 18.0)),
                        )
                        .on_hover_text("Restore original factory physics & curves for this instrument")
                        .clicked()
                    {
                        shared.select_factory_preset(idx);
                    }
                }
                ui.label(
                    RichText::new("Drag or click to type")
                        .font(FontId::new(9.0, FontFamily::Proportional))
                        .color(TEXT_MUTED),
                );
            });
        });

        ui.add_space(4.0);

        // Helper closure for a compact labeled DragValue
        let mut changed = false;
        let mut next_preset = (*preset).clone();

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 5.0);

            match next_preset.instrument_kind {
                InstrumentKind::WindBore => {
                    if let Some(ref mut w) = next_preset.wind {
                        // Exciter selector
                        ComboBox::from_id_salt("lab_wind_exciter")
                            .width(86.0)
                            .selected_text(match w.exciter {
                                WindExciter::Reed => "Reed",
                                WindExciter::BrassLip => "Brass Lip",
                                WindExciter::FluteJet => "Flute Jet",
                            })
                            .show_ui(ui, |ui| {
                                for (ex, lbl) in [
                                    (WindExciter::Reed, "Reed"),
                                    (WindExciter::BrassLip, "Brass Lip"),
                                    (WindExciter::FluteJet, "Flute Jet"),
                                ] {
                                    if ui.selectable_label(w.exciter == ex, lbl).clicked() {
                                        w.exciter = ex;
                                        changed = true;
                                    }
                                }
                            });

                        // Bore shape selector
                        ComboBox::from_id_salt("lab_wind_bore")
                            .width(84.0)
                            .selected_text(w.bore_shape.label())
                            .show_ui(ui, |ui| {
                                for sh in [
                                    BoreShape::Cylindrical,
                                    BoreShape::Conical,
                                    BoreShape::FlaredHorn,
                                ] {
                                    if ui.selectable_label(w.bore_shape == sh, sh.label()).clicked()
                                    {
                                        w.bore_shape = sh;
                                        changed = true;
                                    }
                                }
                            });

                        ui.label(RichText::new("f_c").size(10.0).color(TEXT_MUTED));
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut w.bell_cutoff_hz)
                                    .range(380.0..=7500.0)
                                    .speed(12.0)
                                    .suffix(" Hz")
                                    .fixed_decimals(0),
                            )
                            .changed();

                        ui.label(RichText::new("Emb").size(10.0).color(TEXT_MUTED));
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut w.default_embouchure_hz)
                                    .range(18.0..=2400.0)
                                    .speed(2.0)
                                    .suffix(" Hz")
                                    .fixed_decimals(0),
                            )
                            .changed();

                        let mut mute_pct = w.mute_factor * 100.0;
                        ui.label(RichText::new("Mute").size(10.0).color(TEXT_MUTED));
                        if ui
                            .add(
                                egui::DragValue::new(&mut mute_pct)
                                    .range(0.0..=100.0)
                                    .speed(0.8)
                                    .suffix("%")
                                    .fixed_decimals(0),
                            )
                            .changed()
                        {
                            w.mute_factor = (mute_pct * 0.01).clamp(0.0, 1.0);
                            changed = true;
                        }

                        let mut breach_pct = w.breach_factor * 100.0;
                        ui.label(RichText::new("Breach").size(10.0).color(TEXT_MUTED));
                        if ui
                            .add(
                                egui::DragValue::new(&mut breach_pct)
                                    .range(0.0..=100.0)
                                    .speed(0.8)
                                    .suffix("%")
                                    .fixed_decimals(0),
                            )
                            .changed()
                        {
                            w.breach_factor = (breach_pct * 0.01).clamp(0.0, 1.0);
                            changed = true;
                        }
                    }
                }
                InstrumentKind::BowedString => {
                    if let Some(ref mut b) = next_preset.bowed {
                        ComboBox::from_id_salt("lab_bowed_mat")
                            .width(74.0)
                            .selected_text(short_string_material_label(b.material))
                            .show_ui(ui, |ui| {
                                for m in [
                                    StringMaterialId::Gut,
                                    StringMaterialId::Steel,
                                    StringMaterialId::Bronze,
                                    StringMaterialId::Nylon,
                                ] {
                                    if ui
                                        .selectable_label(
                                            b.material == m,
                                            short_string_material_label(m),
                                        )
                                        .clicked()
                                    {
                                        b.material = m;
                                        changed = true;
                                    }
                                }
                            });

                        ui.label(RichText::new("β").size(10.0).color(TEXT_MUTED));
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut b.bow_beta)
                                    .range(0.035..=0.45)
                                    .speed(0.002)
                                    .fixed_decimals(3),
                            )
                            .changed();

                        ui.label(RichText::new("Force").size(10.0).color(TEXT_MUTED));
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut b.default_bow_force_n)
                                    .range(0.05..=8.0)
                                    .speed(0.04)
                                    .suffix(" N")
                                    .fixed_decimals(2),
                            )
                            .changed();

                        if let Some(ref mut sb) = b.soundbox {
                            if let Some(ref mut fh) = sb.helmholtz_hz {
                                ui.label(RichText::new("f_H").size(10.0).color(ACCENT_VIOLET));
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(fh)
                                            .range(45.0..=320.0)
                                            .speed(1.0)
                                            .suffix(" Hz")
                                            .fixed_decimals(0),
                                    )
                                    .changed();
                            }
                            ui.label(RichText::new("f_top").size(10.0).color(ACCENT_AMBER));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut sb.top_plate_hz)
                                        .range(90.0..=680.0)
                                        .speed(2.0)
                                        .suffix(" Hz")
                                        .fixed_decimals(0),
                                )
                                .changed();
                            ui.label(RichText::new("f_BH").size(10.0).color(ACCENT_EMERALD));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut sb.bridge_hill_hz)
                                        .range(750.0..=5200.0)
                                        .speed(15.0)
                                        .suffix(" Hz")
                                        .fixed_decimals(0),
                                )
                                .changed();
                            ui.label(RichText::new("Hill").size(10.0).color(ACCENT_EMERALD));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut sb.bridge_hill_gain_db)
                                        .range(0.0..=14.0)
                                        .speed(0.15)
                                        .suffix(" dB")
                                        .fixed_decimals(1),
                                )
                                .changed();
                        }
                    }
                }
                InstrumentKind::ModalPercussion => {
                    if let Some(ref mut m) = next_preset.modal {
                        ui.label(RichText::new("Q").size(10.0).color(TEXT_MUTED));
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut m.material.quality_q)
                                    .range(40.0..=8000.0)
                                    .speed(12.0)
                                    .fixed_decimals(0),
                            )
                            .changed();

                        let mut tau_ms = m.contact_duration_sec * 1000.0;
                        ui.label(RichText::new("τ_c").size(10.0).color(TEXT_MUTED));
                        if ui
                            .add(
                                egui::DragValue::new(&mut tau_ms)
                                    .range(0.1..=14.0)
                                    .speed(0.05)
                                    .suffix(" ms")
                                    .fixed_decimals(2),
                            )
                            .changed()
                        {
                            m.contact_duration_sec = (tau_ms * 0.001).clamp(0.0001, 0.014);
                            changed = true;
                        }

                        ui.label(RichText::new("Strike ξ").size(10.0).color(TEXT_MUTED));
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut m.strike_xi)
                                    .range(0.0..=0.95)
                                    .speed(0.01)
                                    .fixed_decimals(2),
                            )
                            .changed();

                        ui.label(RichText::new("Bright").size(10.0).color(TEXT_MUTED));
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut m.material.brightness)
                                    .range(0.1..=1.0)
                                    .speed(0.01)
                                    .fixed_decimals(2),
                            )
                            .changed();
                    }
                }
                InstrumentKind::PluckedString => {
                    if let Some(ref mut s) = next_preset.string {
                        ComboBox::from_id_salt("lab_pluck_mat")
                            .width(74.0)
                            .selected_text(short_string_material_label(s.material))
                            .show_ui(ui, |ui| {
                                for m in [
                                    StringMaterialId::Bronze,
                                    StringMaterialId::Steel,
                                    StringMaterialId::Gut,
                                    StringMaterialId::Nylon,
                                ] {
                                    if ui
                                        .selectable_label(
                                            s.material == m,
                                            short_string_material_label(m),
                                        )
                                        .clicked()
                                    {
                                        s.material = m;
                                        changed = true;
                                    }
                                }
                            });

                        ui.label(RichText::new("Pluck").size(10.0).color(TEXT_MUTED));
                        if ui
                            .add(
                                egui::DragValue::new(&mut s.pluck_pos)
                                    .range(0.05..=0.50)
                                    .speed(0.005)
                                    .fixed_decimals(3),
                            )
                            .changed()
                        {
                            if let Some(ref mut wg) = s.waveguide {
                                wg.pluck_pos = s.pluck_pos;
                            }
                            changed = true;
                        }

                        let prev_tension = s.tension_n;
                        ui.label(RichText::new("Tension").size(10.0).color(TEXT_MUTED));
                        if ui
                            .add(
                                egui::DragValue::new(&mut s.tension_n)
                                    .range(10.0..=1200.0)
                                    .speed(2.0)
                                    .suffix(" N")
                                    .fixed_decimals(0),
                            )
                            .changed()
                        {
                            if prev_tension > 1.0 && s.tension_n > 1.0 {
                                let t_ratio = s.tension_n / prev_tension;
                                let z_scale = t_ratio.sqrt();
                                if let Some(ref mut wg) = s.waveguide {
                                    wg.wave_impedance_z0 = (wg.wave_impedance_z0 * z_scale).clamp(0.02, 5.0);
                                }
                                for entry in &mut next_preset.string_bank {
                                    entry.tension_n *= t_ratio;
                                    entry.wave_impedance_z0 = (entry.wave_impedance_z0 * z_scale).clamp(0.02, 5.0);
                                }
                            }
                            changed = true;
                        }

                        let prev_b = s.inharmonicity_b;
                        let mut b_scaled = s.inharmonicity_b * 10_000.0;
                        ui.label(RichText::new("B×1e4").size(10.0).color(TEXT_MUTED));
                        if ui
                            .add(
                                egui::DragValue::new(&mut b_scaled)
                                    .range(0.0..=50.0)
                                    .speed(0.1)
                                    .fixed_decimals(2),
                            )
                            .changed()
                        {
                            let next_b = (b_scaled * 1.0e-4).max(0.0);
                            s.inharmonicity_b = next_b;
                            if let Some(ref mut wg) = s.waveguide {
                                wg.inharmonicity_b = next_b;
                            }
                            if !next_preset.string_bank.is_empty() {
                                if prev_b > 1e-7 {
                                    let ratio = (next_b / prev_b).clamp(0.0, 100.0);
                                    for entry in &mut next_preset.string_bank {
                                        entry.inharmonicity_b = (entry.inharmonicity_b * ratio).clamp(0.0, 0.02);
                                    }
                                } else {
                                    for entry in &mut next_preset.string_bank {
                                        entry.inharmonicity_b = next_b;
                                    }
                                }
                            }
                            changed = true;
                        }

                        if let Some(ref mut wg) = s.waveguide {
                            ui.label(RichText::new("Bright").size(10.0).color(TEXT_MUTED));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut wg.material_brightness)
                                        .range(0.15..=1.0)
                                        .speed(0.01)
                                        .fixed_decimals(2),
                                )
                                .changed();

                            ui.label(RichText::new("Q").size(10.0).color(TEXT_MUTED));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut wg.intrinsic_q)
                                        .range(200.0..=3000.0)
                                        .speed(10.0)
                                        .fixed_decimals(0),
                                )
                                .changed();

                            ui.label(RichText::new("Bridge").size(10.0).color(TEXT_MUTED));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut wg.bridge_coupling)
                                        .range(0.0..=1.0)
                                        .speed(0.01)
                                        .fixed_decimals(2),
                                )
                                .changed();

                            ui.label(RichText::new("Unison").size(10.0).color(TEXT_MUTED));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut wg.unison_detune_cents)
                                        .range(0.0..=15.0)
                                        .speed(0.05)
                                        .suffix(" c")
                                        .fixed_decimals(2),
                                )
                                .changed();

                            ui.label(RichText::new("Symp").size(10.0).color(TEXT_MUTED));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut wg.sympathetic_resonance)
                                        .range(0.0..=1.0)
                                        .speed(0.01)
                                        .fixed_decimals(2),
                                )
                                .changed();

                            if wg.excitation_type.eq_ignore_ascii_case("hammer") {
                                let mut fh = wg.felt_hardness.unwrap_or(1.0);
                                ui.label(RichText::new("Felt").size(10.0).color(ACCENT_AMBER));
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut fh)
                                            .range(0.3..=2.2)
                                            .speed(0.02)
                                            .fixed_decimals(2),
                                    )
                                    .changed()
                                {
                                    wg.felt_hardness = Some(fh);
                                    changed = true;
                                }

                                let mut hyst_ms = wg.felt_hysteresis.unwrap_or(0.0005) * 1000.0;
                                ui.label(RichText::new("Hyst").size(10.0).color(ACCENT_AMBER));
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut hyst_ms)
                                            .range(0.0..=3.0)
                                            .speed(0.02)
                                            .fixed_decimals(2),
                                    )
                                    .changed()
                                {
                                    wg.felt_hysteresis = Some(hyst_ms * 0.001);
                                    changed = true;
                                }

                                let mut bloom = wg.soundboard_bloom_ms.unwrap_or(18.0);
                                ui.label(RichText::new("Bloom").size(10.0).color(ACCENT_AMBER));
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut bloom)
                                            .range(2.0..=45.0)
                                            .speed(0.5)
                                            .suffix(" ms")
                                            .fixed_decimals(1),
                                    )
                                    .changed()
                                {
                                    wg.soundboard_bloom_ms = Some(bloom);
                                    changed = true;
                                }

                                let mut knock = wg.hammer_knock_gain.unwrap_or(0.009);
                                ui.label(RichText::new("Knock").size(10.0).color(ACCENT_AMBER));
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut knock)
                                            .range(0.0..=0.05)
                                            .speed(0.001)
                                            .fixed_decimals(3),
                                    )
                                    .changed()
                                {
                                    wg.hammer_knock_gain = Some(knock);
                                    changed = true;
                                }
                            }
                        }

                        if let Some(ref mut sb) = s.soundbox {
                            if let Some(ref mut fh) = sb.helmholtz_hz {
                                ui.label(RichText::new("f_H").size(10.0).color(ACCENT_VIOLET));
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(fh)
                                            .range(45.0..=420.0)
                                            .speed(1.0)
                                            .suffix(" Hz")
                                            .fixed_decimals(0),
                                    )
                                    .changed();
                            }
                            ui.label(RichText::new("Plate").size(10.0).color(ACCENT_VIOLET));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut sb.top_plate_hz)
                                        .range(60.0..=400.0)
                                        .speed(1.0)
                                        .suffix(" Hz")
                                        .fixed_decimals(0),
                                )
                                .changed();
                            ui.label(RichText::new("Hill").size(10.0).color(ACCENT_VIOLET));
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut sb.bridge_hill_gain_db)
                                        .range(-6.0..=8.0)
                                        .speed(0.1)
                                        .suffix(" dB")
                                        .fixed_decimals(1),
                                )
                                .changed();
                        }
                    }
                }
            }
        });

        if changed {
            shared.mutate_preset(|p| {
                *p = next_preset;
            });
        }
    });
    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        card_resp.response.rect,
        11,
        accent.secondary,
        0.26,
    );
}

fn draw_error_banner(ui: &mut Ui, err_msg: &str, shared: &SharedPluginState) {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(68, 16, 26, 220))
        .stroke(egui::Stroke::new(1.0_f32, ACCENT_ROSE))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(10, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("Preset Load Error: {err_msg}"))
                        .font(FontId::new(11.0, FontFamily::Proportional))
                        .color(TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Dismiss").clicked() {
                        shared.set_error(None);
                    }
                });
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_macro_knobs_card(
    ui: &mut Ui,
    params: &MeshPluginParams,
    setter: &ParamSetter<'_>,
    macro_mode: MacroUiMode,
    accent: InstrumentAccent,
    knob_cap_tex: Option<TextureId>,
    glow_tex: Option<TextureId>,
    neon_frame_tex: Option<TextureId>,
    card_width: f32,
) {
    let labels = MacroKnobLabels::for_mode(macro_mode);
    let mode_tag = match macro_mode {
        MacroUiMode::WindBore => "WIND BORE",
        MacroUiMode::BowedString => "BOWED LUTHERIE",
        MacroUiMode::ModalOrPluck => "MODAL / PLUCK",
    };

    let inner_w = (card_width - 20.0).max(300.0);
    let card_resp = studio_card().show(ui, |ui| {
        ui.set_min_width(inner_w);
        ui.set_max_width(inner_w);
        ui.horizontal(|ui| {
            let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
            paint_neon_circle_glow(ui.painter(), dot_rect.center(), 3.0, accent.primary, 0.7);
            ui.painter()
                .circle_filled(dot_rect.center(), 3.0, accent.primary);
            ui.label(
                RichText::new("LAB PARAMETERS & ENVELOPE")
                    .font(FontId::new(11.0, FontFamily::Proportional))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(mode_tag)
                        .font(FontId::new(9.5, FontFamily::Monospace))
                        .color(accent.primary),
                );
            });
        });
        ui.add_space(4.0);

        // Single full-width 9-knob row when window is wide enough, or clean 5+4 if narrow!
        let lab_d = 42.0_f32;
        let knob_w = (lab_d + 24.0).max(66.0);
        let all_nine = [
            (&params.attack_ms, labels.attack_ms, ACCENT_AMBER, labels.hint_attack_ms),
            (&params.release_ms, labels.release_ms, ACCENT_EMERALD, labels.hint_release_ms),
            (&params.vibrato_depth, labels.vibrato_depth, ACCENT_CYAN, labels.hint_vibrato_depth),
            (
                &params.vibrato_rate_hz,
                "Vib Rate",
                ACCENT_CYAN,
                "Vibrato LFO speed (0.5 Hz to 14.0 Hz)",
            ),
            (&params.breath_drive, labels.breath_drive, accent.primary, labels.hint_breath_drive),
            (&params.embouchure_brightness, labels.embouchure_brightness, accent.secondary, labels.hint_embouchure_brightness),
            (&params.bell_damping, labels.bell_damping, ACCENT_VIOLET, labels.hint_bell_damping),
            (&params.reverb_mix, labels.reverb_mix, ACCENT_VIOLET, labels.hint_reverb_mix),
            (&params.master_gain, labels.master_gain, ACCENT_EMERALD, labels.hint_master_gain),
        ];
        let single_row = inner_w >= 9.0 * knob_w + 8.0 * 4.0;

        if single_row {
            let spacing_x = ((inner_w - 9.0 * knob_w) / 8.0).clamp(4.0, 22.0);
            let side_pad = ((inner_w - (9.0 * knob_w + 8.0 * spacing_x)) * 0.5).max(0.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space(side_pad);
                ui.spacing_mut().item_spacing.x = spacing_x;
                for (p, lbl, col, hint) in all_nine {
                    ui.add(
                        MacroKnob::new(p, setter, lbl, col)
                            .with_diameter(lab_d)
                            .with_cap_texture(knob_cap_tex)
                            .with_glow_texture(glow_tex)
                            .with_hint(hint)
                            .with_norm_override(params.host_norm(p)),
                    );
                }
            });
        } else {
            for slice in [&all_nine[0..5], &all_nine[5..9]] {
                let n = slice.len() as f32;
                let spacing_x = ((inner_w - n * knob_w) / (n - 1.0).max(1.0)).clamp(4.0, 28.0);
                let side_pad = ((inner_w - (n * knob_w + (n - 1.0) * spacing_x)) * 0.5).max(0.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(side_pad);
                    ui.spacing_mut().item_spacing.x = spacing_x;
                    for &(p, lbl, col, hint) in slice {
                        ui.add(
                            MacroKnob::new(p, setter, lbl, col)
                                .with_diameter(lab_d)
                                .with_cap_texture(knob_cap_tex)
                                .with_glow_texture(glow_tex)
                                .with_hint(hint)
                                .with_norm_override(params.host_norm(p)),
                        );
                    }
                });
                ui.add_space(2.0);
            }
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let key_on = params.current_key_noise();
            let btn = egui::Button::new(
                egui::RichText::new(if key_on {
                    "Key / Mech Noise: ON"
                } else {
                    "Key / Mech Noise: OFF"
                })
                .size(11.0)
                .color(if key_on {
                    egui::Color32::WHITE
                } else {
                    egui::Color32::from_rgb(160, 174, 192)
                }),
            )
            .fill(if key_on {
                with_alpha(ACCENT_VIOLET, 195)
            } else {
                egui::Color32::from_rgb(30, 30, 34)
            })
            .stroke(egui::Stroke::new(
                1.0_f32,
                if key_on {
                    ACCENT_VIOLET
                } else {
                    with_alpha(ACCENT_VIOLET, 70)
                },
            ))
            .corner_radius(egui::CornerRadius::same(7));
            if ui
                .add(btn)
                .on_hover_text("Toggle mechanical key-pad, piston-valve, and fingerboard click transients")
                .clicked()
            {
                let next = !key_on;
                setter.begin_set_parameter(&params.key_noise);
                setter.set_parameter(&params.key_noise, next);
                setter.end_set_parameter(&params.key_noise);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new("Click any value to type · Double-click to reset")
                        .font(FontId::new(9.5, FontFamily::Proportional))
                        .color(TEXT_MUTED),
                );
            });
        });
    });
    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        card_resp.response.rect,
        11,
        accent.primary,
        0.26,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset::{BodyIrPayload, BowedStringPreset, SoundboxPreset};

    #[test]
    fn decodes_all_factory_preset_simulation_pngs_and_caches_by_revision() {
        let presets = factory_presets();
        assert!(
            presets.len() >= 8,
            "Expected >= 8 v2 built-in factory presets, found {}",
            presets.len()
        );

        let mut tex_cache = SimulationTextureCache::new();
        let mut expected_decodes = 0u64;
        for (idx, preset) in presets.iter().enumerate() {
            let rev = (idx as u64) + 1;
            if preset.preview_png_base64.is_none() {
                continue;
            }
            expected_decodes += 1;
            // Calling sync_preset multiple times with same revision must only decode once
            tex_cache.sync_preset(rev, preset.preview_png_base64.as_deref());
            tex_cache.sync_preset(rev, preset.preview_png_base64.as_deref());
            tex_cache.sync_preset(rev, preset.preview_png_base64.as_deref());

            assert_eq!(tex_cache.decode_count(), expected_decodes);
            let (w, h) = tex_cache
                .decoded_dimensions()
                .expect("factory PNG should decode to non-zero RGBA dimensions");
            assert!(w >= 64 && h >= 64, "unexpected PNG dimensions {w}x{h}");
            assert!(tex_cache.last_error().is_none());
        }
        assert!(expected_decodes >= 8);
    }

    #[test]
    fn shared_preset_state_updates_cached_ui_model_across_all_v2_instrument_kinds() {
        let shared = SharedPluginState::new();
        let initial_rev = shared.revision();
        let p0 = shared.preset();
        let m0 = CachedPresetUiModel::from_preset(initial_rev, &p0);
        assert_eq!(m0.preset_name, p0.name);
        assert!(!m0.badge_pitch.is_empty());

        let mut seen_wind = false;
        let mut seen_flap_wind = false;
        let mut seen_bowed = false;
        let mut seen_modal = false;
        let mut seen_string = false;
        let mut seen_body_ir_4096 = false;

        for idx in 0..factory_presets().len() {
            let loaded = shared
                .select_factory_preset(idx)
                .expect("factory index must exist");
            let rev = shared.revision();
            assert!(rev > initial_rev);

            let ui_model = CachedPresetUiModel::from_preset(rev, &loaded);
            assert_eq!(ui_model.preset_id, loaded.id);

            if ui_model.badge_body_ir.as_deref() == Some("3D Vibro-IR (4096 taps)") {
                seen_body_ir_4096 = true;
                let dec = ui_model
                    .decimated_body_ir
                    .as_ref()
                    .expect("4096-tap body_ir must pre-decimate waveform");
                assert_eq!(dec.tap_count, 4096);
                assert!((dec.duration_ms - 85.333).abs() < 0.1);
            }

            match loaded.instrument_kind {
                InstrumentKind::WindBore => {
                    seen_wind = true;
                    assert!(ui_model.is_wind);
                    assert_eq!(ui_model.macro_mode, MacroUiMode::WindBore);
                    assert!(ui_model.wind_bell_cutoff_hz > 100.0);
                    if ui_model.is_autonomous_flap {
                        seen_flap_wind = true;
                        assert_eq!(ui_model.wind_harmonic_count, 26);
                    }
                }
                InstrumentKind::BowedString => {
                    seen_bowed = true;
                    assert!(ui_model.is_bowed);
                    assert_eq!(ui_model.macro_mode, MacroUiMode::BowedString);
                    assert!(
                        ui_model.badge_regime.contains("Gut")
                            || ui_model.badge_regime.contains("Steel")
                    );
                    assert!(ui_model.badge_regime.contains("Helmholtz"));
                    assert!(ui_model.badge_geometry.contains("f_H="));
                    assert!(ui_model.badge_geometry.contains("f_BH="));
                    assert!(ui_model.bowed_radiated_harmonics.iter().any(|&w| w > 0.9));
                }
                InstrumentKind::ModalPercussion => {
                    seen_modal = true;
                    assert!(!ui_model.is_wind && !ui_model.is_string && !ui_model.is_bowed);
                    assert_eq!(ui_model.macro_mode, MacroUiMode::ModalOrPluck);
                    assert!(!ui_model.modal_modes.is_empty());
                }
                InstrumentKind::PluckedString => {
                    seen_string = true;
                    assert!(ui_model.is_string);
                    assert_eq!(ui_model.macro_mode, MacroUiMode::ModalOrPluck);
                    assert!(!ui_model.modal_modes.is_empty());
                }
            }
        }
        assert!(
            seen_wind
                && seen_flap_wind
                && seen_bowed
                && seen_modal
                && seen_string
                && seen_body_ir_4096
        );

        // Invalid JSON sets a user-visible error without corrupting the active preset
        let prev_id = shared.preset().id.clone();
        assert!(shared
            .load_preset_from_json("{invalid json", Some("bad.meshvst".to_string()))
            .is_err());
        assert!(shared.last_error().is_some());
        assert_eq!(shared.preset().id, prev_id);
    }

    #[test]
    fn bowed_string_ui_model_covers_schelleng_regimes_materials_and_inline_body_ir() {
        let samples: Vec<f32> = (0..4096)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                (-t * 36.0).exp() * (2.0 * std::f32::consts::PI * 98.0 * t).sin()
            })
            .collect();

        let make_bowed_preset = |mat: StringMaterialId, force_n: f32| MeshAcousticPreset {
            version: 2,
            id: "test_bowed_cello".to_string(),
            name: "Test Bowed Cello".to_string(),
            category: "Bowed String".to_string(),
            description: "Synthetic bowed preset".to_string(),
            source_mesh_node: Some("cello_soundbox".to_string()),
            preview_png_base64: None,
            instrument_kind: InstrumentKind::BowedString,
            wind: None,
            bowed: Some(BowedStringPreset {
                material: mat,
                length_m: 0.64,
                diameter_mm: 1.38,
                tension_n: 69.8,
                open_fundamental_hz: 98.0,
                wave_impedance_z0: 0.38,
                inharmonicity_b: 0.00015,
                intrinsic_q: 1450.0,
                brightness: 0.55,
                default_bow_velocity_mps: 0.30,
                default_bow_force_n: force_n,
                bow_beta: 0.094,
                bow_ribbon_width_m: 0.009,
                soundbox: Some(SoundboxPreset {
                    has_hollow_cavity: true,
                    cavity_volume_litres: 26.5,
                    port_count: 2,
                    port_radius_mm: Some(21.7),
                    port_length_mm: Some(3.4),
                    top_plate_thickness_mm: Some(3.4),
                    helmholtz_hz: Some(98.0),
                    helmholtz_q: 10.6,
                    top_plate_hz: 186.5,
                    body_mode_hz: 338.0,
                    dipole_cancel_hz: 768.0,
                    dipole_cancel_db: 7.5,
                    bridge_hill_hz: 2180.0,
                    bridge_hill_gain_db: 6.8,
                    radiation_gain: 1.28,
                }),
            }),
            modal: None,
            string: None,
            body_ir: Some(BodyIrPayload {
                sample_rate: 48_000,
                channels: Some(1),
                tap_count: Some(samples.len()),
                radiation_gain: 1.28,
                signature: "test_ir_sig".to_string(),
                f32_base64: None,
                right_f32_base64: None,
                wav_base64: None,
                samples: samples.clone(),
            }),
            membrane: None,
            nonlinear_plate: None,
            rim_singing: None,
            string_bank: Vec::new(),
            bridge_admittance: None,
            voicing: None,
            default_articulation: None,
            keyswitches: Vec::new(),
            performance: None,
            tags: Vec::new(),
            layer1_enabled: true,
            layer1_muted: false,
            layer1_solo: false,
            layer1_volume: 1.0,
            layer1_pan: 0.0,
            layer1_transpose: 0,
            extra_layers: Vec::new(),
            default_macros: None,
            default_fx: None,
        };

        // 1. Flautando regime (very light bow force < F_min) on Steel
        let m_flaut = CachedPresetUiModel::from_preset(
            1,
            &make_bowed_preset(StringMaterialId::Steel, 0.04),
        );
        assert_eq!(m_flaut.badge_regime, "Steel · Flautando");
        assert_eq!(
            m_flaut.badge_body_ir.as_deref(),
            Some("3D Vibro-IR (4096 taps)")
        );
        assert_eq!(
            MacroKnobLabels::for_mode(m_flaut.macro_mode).labels_array(),
            [
                "Gain",
                "Bow Force",
                "Bow Pos (β)",
                "High Sheen",
                "Vibrato",
                "Room Reverb",
                "Bow Attack",
                "Ring Decay",
            ]
        );

        // 2. Helmholtz lock regime on Gut
        let m_helm =
            CachedPresetUiModel::from_preset(2, &make_bowed_preset(StringMaterialId::Gut, 0.95));
        assert_eq!(m_helm.badge_regime, "Gut · Helmholtz");
        assert!(m_helm.badge_geometry.contains("f_H=98Hz"));
        assert!(m_helm.badge_geometry.contains("f_BH=2180Hz"));

        // 3. Raucous regime (heavy bow force > F_max) on Bronze
        let m_rauc = CachedPresetUiModel::from_preset(
            3,
            &make_bowed_preset(StringMaterialId::Bronze, 9.5),
        );
        assert_eq!(m_rauc.badge_regime, "Bronze · Raucous");
    }
}
