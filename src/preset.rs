//! `.meshvst` / `.json` v2 preset schema, embedded 3D Mesh simulation PNG snapshot
//! decoder, 3D Vibro-Acoustic Impulse Response (`body_ir`) codec & resampler,
//! built-in 8-instrument factory preset bank, and conversion to `ActiveDspPatch`.

use std::path::Path;
use std::sync::OnceLock;

use base64::Engine as _;
use serde::{Deserialize, Serialize};

use crate::dsp::bowed::BowedStringPatch;
use crate::dsp::convolver::MAX_BODY_IR_TAPS;
use crate::dsp::modal::{ModalModeSpec, ModalRegime as DspModalRegime};
use crate::dsp::wind::{
    BoreShape as DspBoreShape, ToneholeSpec as DspToneholeSpec, WindExciter as DspWindExciter,
};
use crate::dsp::ActiveDspPatch;

pub const PRESET_SCHEMA_VERSION: u32 = 3;
pub const DEFAULT_BODY_IR_SAMPLE_RATE: u32 = 48_000;
pub const MAX_LAYERS: usize = 3;
pub const MAX_KEYSWITCHES: usize = 8;

fn default_schema_version() -> u32 {
    PRESET_SCHEMA_VERSION
}

fn default_preset_id() -> String {
    "custom_mesh_preset".to_string()
}

fn default_category() -> String {
    "Mesh Export".to_string()
}

fn default_breath_kpa() -> f32 {
    3.0
}

fn default_embouchure_hz() -> f32 {
    330.0
}

fn default_pluck_pos() -> f32 {
    0.20
}

fn default_body_ir_sample_rate() -> u32 {
    DEFAULT_BODY_IR_SAMPLE_RATE
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_layer_vibrato() -> f32 {
    0.20
}

fn default_layer_attack_ms() -> f32 {
    12.0
}

fn default_layer_release_ms() -> f32 {
    140.0
}

fn default_helmholtz_q() -> f32 {
    10.5
}

fn default_dipole_cancel_hz() -> f32 {
    800.0
}

fn default_bridge_hill_hz() -> f32 {
    2150.0
}

fn default_cello_scale_m() -> f32 {
    0.640
}

fn default_cello_diam_mm() -> f32 {
    1.38
}

fn default_cello_tension_n() -> f32 {
    69.8
}

fn default_wave_impedance_z0() -> f32 {
    0.3713
}

fn default_bow_brightness() -> f32 {
    0.54
}

fn default_bow_velocity_mps() -> f32 {
    0.315
}

fn default_bow_force_n() -> f32 {
    0.95
}

fn default_bow_beta() -> f32 {
    0.094
}

fn default_bow_ribbon_width_m() -> f32 {
    0.009
}

fn default_radiating_width_m() -> f32 {
    0.038
}

fn default_modal_mass_kg() -> f32 {
    0.22
}

fn default_bow_inharmonicity_b() -> f32 {
    0.00015
}

fn default_bow_intrinsic_q() -> f32 {
    1450.0
}

fn default_layer_mask() -> u8 {
    0b111
}

fn default_true() -> bool {
    true
}

fn default_midi_high() -> u8 {
    127
}

/// Physical excitation / articulation mode switchable via MIDI keyswitches, DAW params, or UI pills.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum ArticulationMode {
    // String family
    Bow = 0,
    Pluck = 1,
    MalletStrike = 2,
    SulPonticello = 3,
    SulTasto = 4,
    // Wind family
    WindNormal = 5,
    WindSoft = 6,
    WindOverblow = 7,
    WindMuted = 8,
    // Modal / Plate / Singing Bowl family
    PercMallet = 9,
    PercHardStick = 10,
    PercChoke = 11,
    // Coupled Drum / Membrane family
    DrumCenter = 12,
    DrumEdge = 13,
    DrumRimshot = 14,
    // Rubbed Singing Rim (Crystal Bowl / Tibetan Bowl / Wineglass)
    RimRub = 15,
    // Physics-captured Mark Tree / Chime Array runs
    ChimeRunUp = 16,
    ChimeRunDown = 17,
    /// Forward-compatible fallback for future `.meshvst` articulation modes.
    #[serde(other)]
    Custom = 255,
}

impl ArticulationMode {
    pub fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Bow,
            1 => Self::Pluck,
            2 => Self::MalletStrike,
            3 => Self::SulPonticello,
            4 => Self::SulTasto,
            5 => Self::WindNormal,
            6 => Self::WindSoft,
            7 => Self::WindOverblow,
            8 => Self::WindMuted,
            9 => Self::PercMallet,
            10 => Self::PercHardStick,
            11 => Self::PercChoke,
            12 => Self::DrumCenter,
            13 => Self::DrumEdge,
            14 => Self::DrumRimshot,
            15 => Self::RimRub,
            16 => Self::ChimeRunUp,
            17 => Self::ChimeRunDown,
            255 => Self::Custom,
            _ => Self::Bow,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bow => "BOW",
            Self::Pluck => "PLUCK",
            Self::MalletStrike => "MALLET",
            Self::SulPonticello => "PONTICELLO",
            Self::SulTasto => "TASTO",
            Self::WindNormal => "NORMAL",
            Self::WindSoft => "SOFT",
            Self::WindOverblow => "OVERBLOW",
            Self::WindMuted => "MUTED",
            Self::PercMallet => "MALLET",
            Self::PercHardStick => "HARD STICK",
            Self::PercChoke => "CHOKE",
            Self::DrumCenter => "CENTER",
            Self::DrumEdge => "EDGE",
            Self::DrumRimshot => "RIMSHOT",
            Self::RimRub => "RIM RUB",
            Self::ChimeRunUp => "RUN UP",
            Self::ChimeRunDown => "RUN DOWN",
            Self::Custom => "CUSTOM",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Bow => "BOW",
            Self::Pluck => "PLK",
            Self::MalletStrike => "MLT",
            Self::SulPonticello => "PNT",
            Self::SulTasto => "TST",
            Self::WindNormal => "NRM",
            Self::WindSoft => "SFT",
            Self::WindOverblow => "OVB",
            Self::WindMuted => "MUT",
            Self::PercMallet => "MLT",
            Self::PercHardStick => "STK",
            Self::PercChoke => "CHK",
            Self::DrumCenter => "CTR",
            Self::DrumEdge => "EDG",
            Self::DrumRimshot => "RIM",
            Self::RimRub => "RUB",
            Self::ChimeRunUp => "UP",
            Self::ChimeRunDown => "DN",
            Self::Custom => "EXT",
        }
    }

    pub fn default_for_kind(kind: InstrumentKind, is_hammer: bool, is_membrane: bool) -> Self {
        match kind {
            InstrumentKind::WindBore => Self::WindNormal,
            InstrumentKind::BowedString => Self::Bow,
            InstrumentKind::PluckedString => {
                if is_hammer {
                    Self::MalletStrike
                } else {
                    Self::Pluck
                }
            }
            InstrumentKind::ModalPercussion => {
                if is_membrane {
                    Self::DrumCenter
                } else {
                    Self::PercMallet
                }
            }
        }
    }
}

/// MIDI keyswitch binding (base C0 = MIDI 24; shifted at runtime by `KeyswitchOctave`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyswitchEntry {
    pub midi_note: u8,
    pub mode: ArticulationMode,
    #[serde(default)]
    pub momentary: bool,
    #[serde(default = "default_layer_mask")]
    pub layer_mask: u8,
}

impl KeyswitchEntry {
    pub fn defaults_for_kind(kind: InstrumentKind, is_membrane: bool) -> Vec<Self> {
        match kind {
            InstrumentKind::WindBore => vec![
                Self { midi_note: 24, mode: ArticulationMode::WindNormal, momentary: false, layer_mask: 0b111 },
                Self { midi_note: 25, mode: ArticulationMode::WindSoft, momentary: false, layer_mask: 0b111 },
                Self { midi_note: 26, mode: ArticulationMode::WindOverblow, momentary: false, layer_mask: 0b111 },
                Self { midi_note: 27, mode: ArticulationMode::WindMuted, momentary: false, layer_mask: 0b111 },
            ],
            InstrumentKind::BowedString | InstrumentKind::PluckedString => vec![
                Self { midi_note: 24, mode: ArticulationMode::Bow, momentary: false, layer_mask: 0b111 },
                Self { midi_note: 25, mode: ArticulationMode::Pluck, momentary: false, layer_mask: 0b111 },
                Self { midi_note: 26, mode: ArticulationMode::MalletStrike, momentary: false, layer_mask: 0b111 },
                Self { midi_note: 27, mode: ArticulationMode::SulPonticello, momentary: false, layer_mask: 0b111 },
                Self { midi_note: 28, mode: ArticulationMode::SulTasto, momentary: false, layer_mask: 0b111 },
            ],
            InstrumentKind::ModalPercussion => {
                if is_membrane {
                    vec![
                        Self { midi_note: 24, mode: ArticulationMode::DrumCenter, momentary: false, layer_mask: 0b111 },
                        Self { midi_note: 25, mode: ArticulationMode::DrumEdge, momentary: false, layer_mask: 0b111 },
                        Self { midi_note: 26, mode: ArticulationMode::DrumRimshot, momentary: false, layer_mask: 0b111 },
                    ]
                } else {
                    vec![
                        Self { midi_note: 24, mode: ArticulationMode::PercMallet, momentary: false, layer_mask: 0b111 },
                        Self { midi_note: 25, mode: ArticulationMode::PercHardStick, momentary: false, layer_mask: 0b111 },
                        Self { midi_note: 26, mode: ArticulationMode::PercChoke, momentary: true, layer_mask: 0b111 },
                    ]
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentKind {
    #[serde(alias = "WindBore", alias = "wind")]
    WindBore,
    #[serde(alias = "BowedString", alias = "bowed", alias = "cello")]
    BowedString,
    #[serde(alias = "ModalPercussion", alias = "modal")]
    ModalPercussion,
    #[serde(alias = "PluckedString", alias = "string")]
    PluckedString,
}

impl InstrumentKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::WindBore => "Wind Bore (TMM)",
            Self::BowedString => "Bowed String (3D Lutherie)",
            Self::ModalPercussion => "Modal Percussion",
            Self::PluckedString => "Plucked String",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindExciter {
    #[serde(alias = "clarinet_reed", alias = "sax_reed", alias = "Reed")]
    Reed,
    #[serde(alias = "BrassLip")]
    BrassLip,
    #[serde(alias = "FluteJet")]
    FluteJet,
}

impl WindExciter {
    pub fn to_dsp(self) -> DspWindExciter {
        match self {
            Self::Reed => DspWindExciter::Reed,
            Self::BrassLip => DspWindExciter::BrassLip,
            Self::FluteJet => DspWindExciter::FluteJet,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Reed => "Single/Double Reed",
            Self::BrassLip => "Brass Lip-Reed",
            Self::FluteJet => "Air-Jet Flute",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoreShape {
    #[serde(alias = "Cylindrical")]
    Cylindrical,
    #[serde(alias = "Conical")]
    Conical,
    #[serde(alias = "FlaredHorn")]
    FlaredHorn,
}

impl BoreShape {
    pub fn to_dsp(self) -> DspBoreShape {
        match self {
            Self::Cylindrical => DspBoreShape::Cylindrical,
            Self::Conical => DspBoreShape::Conical,
            Self::FlaredHorn => DspBoreShape::FlaredHorn,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Cylindrical => "Cylindrical",
            Self::Conical => "Conical",
            Self::FlaredHorn => "Flared Horn",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpedanceGrid {
    #[serde(alias = "fMin")]
    pub f_min: f32,
    #[serde(alias = "fStep")]
    pub f_step: f32,
    #[serde(alias = "magNorm")]
    pub mag_norm: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToneholePreset {
    #[serde(default, alias = "cellIndex")]
    pub cell_index: usize,
    #[serde(alias = "axialFraction")]
    pub axial_fraction: f32,
    #[serde(alias = "radiusMm")]
    pub radius_mm: f32,
    #[serde(default, alias = "shuntCoeff")]
    pub shunt_coeff: f32,
    #[serde(default, alias = "openAmount")]
    pub open_amount: f32,
    #[serde(default, alias = "keyJointName")]
    pub key_joint_name: Option<String>,
    #[serde(default, alias = "fromGeometry")]
    pub from_geometry: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindBorePreset {
    pub exciter: WindExciter,
    #[serde(alias = "boreShape")]
    pub bore_shape: BoreShape,
    #[serde(alias = "lengthM")]
    pub length_m: f32,
    #[serde(alias = "mouthRadiusM")]
    pub mouth_radius_m: f32,
    #[serde(alias = "bellRadiusM")]
    pub bell_radius_m: f32,
    #[serde(alias = "bellCutoffHz")]
    pub bell_cutoff_hz: f32,
    #[serde(default, alias = "muteFactor")]
    pub mute_factor: f32,
    #[serde(default, alias = "breachFactor")]
    pub breach_factor: f32,
    #[serde(default, alias = "cellCount")]
    pub cell_count: usize,
    #[serde(default, alias = "exactCells")]
    pub exact_cells: f32,
    #[serde(default, alias = "junctionK")]
    pub junction_k: Vec<f32>,
    #[serde(default, alias = "profileRadiiM")]
    pub profile_radii_m: Vec<f32>,
    #[serde(default, alias = "resonantModesHz")]
    pub resonant_modes_hz: Vec<f32>,
    #[serde(default, alias = "modeImpedancePeaks")]
    pub mode_impedance_peaks: Vec<f32>,
    #[serde(default, alias = "impedanceGrid")]
    pub impedance_grid: Option<ImpedanceGrid>,
    #[serde(default)]
    pub toneholes: Vec<ToneholePreset>,
    #[serde(default = "default_breath_kpa", alias = "breathKPa")]
    pub default_breath_kpa: f32,
    #[serde(default = "default_embouchure_hz", alias = "embouchureHz")]
    pub default_embouchure_hz: f32,
    #[serde(default, alias = "harmonicLockMode")]
    pub harmonic_lock_mode: bool,
    // v3 Mesh exporter fields (all optional for v2 compatibility)
    #[serde(default)]
    pub native_exciter: Option<String>,
    #[serde(default)]
    pub bore_mode: Option<String>,
    #[serde(default)]
    pub non_tubular_kind: Option<String>,
    #[serde(default)]
    pub reflection_ir_f32_base64: Option<String>,
    #[serde(default)]
    pub reflection_ir_taps: usize,
    #[serde(default)]
    pub characteristic_impedance_z0: Option<f32>,
    #[serde(default)]
    pub brassiness: f32,
    #[serde(default)]
    pub tonehole_cutoff_hz: Option<f32>,
    #[serde(default)]
    pub reed_formant_q: Option<f32>,
    #[serde(default)]
    pub shunt_rad_scale: Option<f32>,
    #[serde(default)]
    pub reed_cutoff_hz: Option<f32>,
    #[serde(default)]
    pub reed_air_scale: Option<f32>,
    #[serde(default)]
    pub mouthpiece_cup_hz: Option<f32>,
    #[serde(default)]
    pub lip_q: Option<f32>,
    #[serde(default)]
    pub labium_length_m: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModalRegime {
    #[serde(alias = "Bar")]
    Bar,
    #[serde(alias = "ArchedBar")]
    ArchedBar,
    #[serde(alias = "Tube")]
    Tube,
    #[serde(alias = "Plate")]
    Plate,
    #[serde(alias = "Block")]
    Block,
}

impl ModalRegime {
    pub fn to_dsp(self) -> DspModalRegime {
        match self {
            Self::Bar => DspModalRegime::Bar,
            Self::ArchedBar => DspModalRegime::ArchedBar,
            Self::Tube => DspModalRegime::Tube,
            Self::Plate => DspModalRegime::Plate,
            Self::Block => DspModalRegime::Block,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bar => "Free-Free Bar",
            Self::ArchedBar => "Luthier Arched Bar",
            Self::Tube => "Hollow Chime / Wire",
            Self::Plate => "Kirchhoff Plate",
            Self::Block => "3D Solid Body",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticMaterialPreset {
    pub label: String,
    pub density: f32,
    #[serde(alias = "modulusGPa")]
    pub modulus_gpa: f32,
    #[serde(alias = "qualityQ")]
    pub quality_q: f32,
    pub brightness: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModalVoicePreset {
    #[serde(alias = "freqHz")]
    pub freq_hz: f32,
    pub gain: f32,
    #[serde(alias = "decaySec")]
    pub decay_sec: f32,
    #[serde(default, alias = "fixedBodyMode")]
    pub fixed_body_mode: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoundboxPreset {
    #[serde(default, alias = "hasHollowCavity")]
    pub has_hollow_cavity: bool,
    #[serde(default, alias = "cavityVolumeLitres")]
    pub cavity_volume_litres: f32,
    #[serde(default, alias = "portCount")]
    pub port_count: usize,
    #[serde(default, alias = "portRadiusMm")]
    pub port_radius_mm: Option<f32>,
    #[serde(default, alias = "portLengthMm")]
    pub port_length_mm: Option<f32>,
    #[serde(default, alias = "topPlateThicknessMm")]
    pub top_plate_thickness_mm: Option<f32>,
    #[serde(default, alias = "helmholtzHz")]
    pub helmholtz_hz: Option<f32>,
    #[serde(default = "default_helmholtz_q", alias = "helmholtzQ")]
    pub helmholtz_q: f32,
    #[serde(alias = "topPlateHz")]
    pub top_plate_hz: f32,
    #[serde(alias = "bodyModeHz")]
    pub body_mode_hz: f32,
    #[serde(default = "default_dipole_cancel_hz", alias = "dipoleCancelHz")]
    pub dipole_cancel_hz: f32,
    #[serde(default, alias = "dipoleCancelDb")]
    pub dipole_cancel_db: f32,
    #[serde(default = "default_bridge_hill_hz", alias = "bridgeHillHz")]
    pub bridge_hill_hz: f32,
    #[serde(default, alias = "bridgeHillGainDb")]
    pub bridge_hill_gain_db: f32,
    #[serde(alias = "radiationGain")]
    pub radiation_gain: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalBodyPreset {
    #[serde(alias = "fundamentalHz")]
    pub fundamental_hz: f32,
    #[serde(default, alias = "overtoneRatio")]
    pub overtone_ratio: f32,
    pub regime: ModalRegime,
    pub material: AcousticMaterialPreset,
    #[serde(alias = "contactDurationSec")]
    pub contact_duration_sec: f32,
    #[serde(default, alias = "isPluck")]
    pub is_pluck: bool,
    #[serde(default, alias = "inharmonicityB")]
    pub inharmonicity_b: f32,
    #[serde(default = "default_pluck_pos", alias = "pluckPos")]
    pub pluck_pos: f32,
    #[serde(default, alias = "strikeXi")]
    pub strike_xi: f32,
    #[serde(default = "default_radiating_width_m", alias = "radiatingWidthM")]
    pub radiating_width_m: f32,
    #[serde(default = "default_modal_mass_kg", alias = "massKg")]
    pub mass_kg: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty", alias = "rawFreqsHz")]
    pub raw_freqs_hz: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty", alias = "rawBaseGains")]
    pub raw_base_gains: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty", alias = "rawModeQs")]
    pub raw_mode_qs: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty", alias = "modeVectors")]
    pub mode_vectors: Vec<Vec<f32>>,
    pub modes: Vec<ModalVoicePreset>,
    #[serde(default)]
    pub soundbox: Option<SoundboxPreset>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StringMaterialId {
    #[serde(alias = "Steel")]
    Steel,
    #[serde(alias = "Bronze")]
    Bronze,
    #[serde(alias = "Nylon")]
    Nylon,
    #[serde(alias = "Gut")]
    Gut,
}

impl StringMaterialId {
    pub fn label(self) -> &'static str {
        match self {
            Self::Steel => "Music Wire (Steel)",
            Self::Bronze => "80/20 Acoustic Bronze",
            Self::Nylon => "Concert Nylon",
            Self::Gut => "Luthier Gut",
        }
    }

    pub fn intrinsic_brightness(self) -> f32 {
        match self {
            Self::Steel => 0.88,
            Self::Bronze => 0.76,
            Self::Nylon => 0.44,
            Self::Gut => 0.50,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluckedStringPreset {
    pub material: StringMaterialId,
    #[serde(alias = "lengthM")]
    pub length_m: f32,
    #[serde(alias = "diameterMm")]
    pub diameter_mm: f32,
    #[serde(alias = "tensionN")]
    pub tension_n: f32,
    #[serde(default, alias = "inharmonicityB")]
    pub inharmonicity_b: f32,
    #[serde(default = "default_pluck_pos", alias = "pluckPos")]
    pub pluck_pos: f32,
    #[serde(alias = "fundamentalHz")]
    pub fundamental_hz: f32,
    #[serde(default)]
    pub soundbox: Option<SoundboxPreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waveguide: Option<PluckWaveguidePreset>,
}

/// v3 time-domain plucked/hammered string waveguide configuration from Mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluckWaveguidePreset {
    #[serde(default)]
    pub excitation_type: String,
    #[serde(default)]
    pub pitch_hz: f32,
    #[serde(default = "default_pluck_pos")]
    pub pluck_pos: f32,
    #[serde(default)]
    pub polarization_angle_deg: f32,
    #[serde(default)]
    pub inharmonicity_b: f32,
    #[serde(default = "default_bow_intrinsic_q")]
    pub intrinsic_q: f32,
    #[serde(default = "default_bow_brightness")]
    pub material_brightness: f32,
    #[serde(default = "default_one_f32")]
    pub bridge_coupling: f32,
    #[serde(default = "default_wave_impedance_z0")]
    pub wave_impedance_z0: f32,
    #[serde(default)]
    pub pitch_droop_frac: f32,
    #[serde(default = "default_one_f32")]
    pub pitch_droop_scale: f32,
    #[serde(default)]
    pub action_height_mm: f32,
    #[serde(default)]
    pub pick_width_frac: f32,
    #[serde(default = "default_one_f32")]
    pub radiation_gain: f32,
    #[serde(default)]
    pub unison_detune_cents: f32,
    #[serde(default)]
    pub sympathetic_resonance: f32,
    #[serde(default)]
    pub hammer_contact_sec: Option<f32>,
    #[serde(default)]
    pub felt_hardness: Option<f32>,
    #[serde(default)]
    pub felt_hysteresis: Option<f32>,
    #[serde(default)]
    pub soundboard_bloom_ms: Option<f32>,
    #[serde(default)]
    pub hammer_knock_gain: Option<f32>,
}

/// Two-way bridge driving-point admittance mode (v3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BridgeAdmittanceModePreset {
    pub freq_hz: f32,
    pub q: f32,
    pub admittance_gain: f32,
    #[serde(default)]
    pub mobility_m_per_ns: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeAdmittancePreset {
    #[serde(default)]
    pub body_id: String,
    #[serde(default)]
    pub signature: String,
    #[serde(default)]
    pub base_mobility_m_per_ns: f32,
    #[serde(default)]
    pub modes: Vec<BridgeAdmittanceModePreset>,
}

/// Per-string entry in a multi-string bank (piano, guitar, lyre, cello).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StringBankEntry {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub name: String,
    pub midi_note: u8,
    pub fundamental_hz: f32,
    pub material: StringMaterialId,
    pub length_m: f32,
    pub diameter_mm: f32,
    pub tension_n: f32,
    #[serde(default)]
    pub inharmonicity_b: f32,
    #[serde(default = "default_wave_impedance_z0")]
    pub wave_impedance_z0: f32,
}

/// v3 membrane drum preset exported from Mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembranePreset {
    #[serde(default)]
    pub material: String,
    #[serde(default)]
    pub shape: String,
    #[serde(default)]
    pub radius_m: f32,
    #[serde(default)]
    pub span_x_m: f32,
    #[serde(default)]
    pub span_y_m: f32,
    #[serde(default)]
    pub thickness_m: f32,
    #[serde(default)]
    pub tension_n_per_m: f32,
    #[serde(default)]
    pub areal_density_kg_m2: f32,
    #[serde(default)]
    pub wave_speed_mps: f32,
    #[serde(default)]
    pub mode_ratios: Vec<f32>,
    #[serde(default)]
    pub has_shell_cavity: bool,
    #[serde(default)]
    pub is_closed_kettle: bool,
    #[serde(default)]
    pub shell_volume_litres: f32,
    #[serde(default)]
    pub shell_helmholtz_hz: Option<f32>,
    #[serde(default)]
    pub snare_strainer_tension: f32,
    #[serde(default = "default_one_f32")]
    pub rimshot_sensitivity: f32,
}

fn default_wash_decay_sec() -> f32 {
    0.42
}
fn default_sizzle_decay_sec() -> f32 {
    0.22
}
fn default_air_rolloff_hz() -> f32 {
    11_600.0
}

/// v3 VK-Modal nonlinear plate / cymbal preset exported from Mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonlinearPlatePreset {
    #[serde(default = "default_one_f32")]
    pub crash_sensitivity: f32,
    #[serde(default)]
    pub bloom_delay_ms: f32,
    #[serde(default)]
    pub pitch_glide_cents: f32,
    #[serde(default)]
    pub shimmer_mix: f32,
    #[serde(default)]
    pub arch_ratio: f32,
    #[serde(default = "default_wash_decay_sec")]
    pub wash_decay_sec: f32,
    #[serde(default = "default_sizzle_decay_sec")]
    pub sizzle_decay_sec: f32,
    #[serde(default = "default_air_rolloff_hz")]
    pub air_rolloff_hz: f32,
    #[serde(default = "default_one_f32")]
    pub stick_attack_gain: f32,
    #[serde(default = "default_one_f32")]
    pub bronze_damping: f32,
}

/// One 3D Love-Kirchhoff azimuthal shell doublet mode `(n, 0)` for Stribeck rubbed-rim synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RimSingingModePreset {
    #[serde(default = "default_rim_n")]
    pub n: i32,
    pub freq_hz: f32,
    #[serde(default = "default_rim_mass")]
    pub modal_mass_kg: f32,
    #[serde(default = "default_rim_q")]
    pub quality_q: f32,
    #[serde(default = "default_one_f32")]
    pub gain: f32,
}

fn default_rim_n() -> i32 { 2 }
fn default_rim_mass() -> f32 { 0.35 }
fn default_rim_q() -> f32 { 880.0 }
fn default_rim_radius() -> f32 { 0.145 }
fn default_rim_fn() -> f32 { 1.65 }
fn default_rim_slip() -> f32 { 0.20 }
fn default_rim_mu() -> f32 { 0.34 }
fn default_rim_rough() -> f32 { 0.06 }
fn default_rim_split() -> f32 { 0.00055 }

/// v3 Stribeck-coupled doublet ODE singing-rim preset exported from Mesh (crystal/bronze bowls).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RimSingingPreset {
    #[serde(default = "default_rim_radius")]
    pub rim_radius_m: f32,
    #[serde(default = "default_rim_fn")]
    pub default_normal_force_n: f32,
    #[serde(default = "default_rim_slip")]
    pub default_slip_speed_mps: f32,
    #[serde(default = "default_rim_mu")]
    pub mu_friction: f32,
    #[serde(default = "default_rim_rough")]
    pub roughness: f32,
    #[serde(default = "default_rim_split")]
    pub doublet_split_frac: f32,
    #[serde(default)]
    pub modes: Vec<RimSingingModePreset>,
}

/// Lumped micro-material & boundary voicing defaults exported by Mesh v3.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VoicingPreset {
    #[serde(default)]
    pub soundboard_wet_mix: f32,
    #[serde(default = "default_one_f32")]
    pub inharmonicity_scale: f32,
    #[serde(default)]
    pub felt_hardness: Option<f32>,
    #[serde(default)]
    pub felt_hysteresis: Option<f32>,
    #[serde(default)]
    pub soundboard_bloom_ms: Option<f32>,
    #[serde(default)]
    pub hammer_knock_gain: Option<f32>,
    #[serde(default)]
    pub polarization_angle_deg: Option<f32>,
    #[serde(default)]
    pub action_height_mm: Option<f32>,
    #[serde(default)]
    pub pluck_pos: Option<f32>,
    #[serde(default)]
    pub unison_detune_cents: Option<f32>,
    #[serde(default)]
    pub sympathetic_resonance: Option<f32>,
    #[serde(default)]
    pub bow_velocity_mps: Option<f32>,
    #[serde(default)]
    pub bow_force_n: Option<f32>,
    #[serde(default)]
    pub bow_beta: Option<f32>,
    #[serde(default)]
    pub vibrato_rate_hz: Option<f32>,
    #[serde(default)]
    pub vibrato_depth_cents: Option<f32>,
    #[serde(default)]
    pub brass_shock_steepening: Option<f32>,
    #[serde(default)]
    pub breath_kpa: Option<f32>,
    #[serde(default)]
    pub embouchure_hz: Option<f32>,
    #[serde(default)]
    pub vibrato_depth: Option<f32>,
    #[serde(default)]
    pub reed_stiffness: Option<f32>,
    #[serde(default)]
    pub breath_smoothing_ms: Option<f32>,
    #[serde(default)]
    pub snare_strainer_tension: Option<f32>,
    #[serde(default)]
    pub rimshot_sensitivity: Option<f32>,
}

/// Stackable sound layer configuration (Layers 2..3; Layer 1 is the root preset).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerPreset {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_one_f32")]
    pub volume: f32,
    #[serde(default)]
    pub pan: f32,
    #[serde(default)]
    pub transpose_semitones: i8,
    #[serde(default)]
    pub detune_cents: f32,
    #[serde(default)]
    pub key_low: u8,
    #[serde(default = "default_midi_high")]
    pub key_high: u8,
    #[serde(default)]
    pub vel_low: u8,
    #[serde(default = "default_midi_high")]
    pub vel_high: u8,
    // Independent per-layer expressive macro controls (for Layers 2 & 3)
    #[serde(default = "default_one_f32")]
    pub drive: f32,
    #[serde(default)]
    pub brightness: f32,
    #[serde(default = "default_one_f32")]
    pub damping: f32,
    #[serde(default = "default_layer_vibrato")]
    pub vibrato: f32,
    #[serde(default = "default_layer_attack_ms")]
    pub attack_ms: f32,
    #[serde(default = "default_layer_release_ms")]
    pub release_ms: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub articulation: Option<ArticulationMode>,
    #[serde(alias = "instrumentKind")]
    pub instrument_kind: InstrumentKind,
    #[serde(default)]
    pub wind: Option<WindBorePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bowed: Option<BowedStringPreset>,
    #[serde(default)]
    pub modal: Option<ModalBodyPreset>,
    #[serde(default)]
    pub string: Option<PluckedStringPreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub membrane: Option<MembranePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonlinear_plate: Option<NonlinearPlatePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rim_singing: Option<RimSingingPreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_admittance: Option<BridgeAdmittancePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "bodyIr")]
    pub body_ir: Option<BodyIrPayload>,
}

impl LayerPreset {
    pub fn from_preset(preset: &MeshAcousticPreset, volume: f32, pan: f32, transpose: i8) -> Self {
        Self {
            enabled: true,
            muted: false,
            solo: false,
            name: preset.name.clone(),
            volume,
            pan,
            transpose_semitones: transpose,
            detune_cents: 0.0,
            key_low: 0,
            key_high: 127,
            vel_low: 0,
            vel_high: 127,
            drive: 1.0,
            brightness: 0.0,
            damping: 1.0,
            vibrato: 0.20,
            attack_ms: 12.0,
            release_ms: 140.0,
            articulation: Some(preset.effective_default_articulation()),
            instrument_kind: preset.instrument_kind,
            wind: preset.wind.clone(),
            bowed: preset.bowed.clone(),
            modal: preset.modal.clone(),
            string: preset.string.clone(),
            membrane: preset.membrane.clone(),
            nonlinear_plate: preset.nonlinear_plate.clone(),
            rim_singing: preset.rim_singing.clone(),
            bridge_admittance: preset.bridge_admittance.clone(),
            body_ir: preset.body_ir.clone(),
        }
    }
}

/// Helmholtz / Schelleng bowed-string lutherie preset (`src/utils/stringAcoustics.ts` + `bowedCello.ts`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BowedStringPreset {
    pub material: StringMaterialId,
    #[serde(default = "default_cello_scale_m", alias = "lengthM", alias = "scaleLengthM")]
    pub length_m: f32,
    #[serde(default = "default_cello_diam_mm", alias = "diameterMm")]
    pub diameter_mm: f32,
    #[serde(default = "default_cello_tension_n", alias = "tensionN")]
    pub tension_n: f32,
    #[serde(alias = "openFundamentalHz", alias = "fundamentalHz")]
    pub open_fundamental_hz: f32,
    #[serde(default = "default_wave_impedance_z0", alias = "waveImpedanceZ0")]
    pub wave_impedance_z0: f32,
    #[serde(default = "default_bow_inharmonicity_b", alias = "inharmonicityB")]
    pub inharmonicity_b: f32,
    #[serde(default = "default_bow_intrinsic_q", alias = "intrinsicQ")]
    pub intrinsic_q: f32,
    #[serde(default = "default_bow_brightness")]
    pub brightness: f32,
    #[serde(
        default = "default_bow_velocity_mps",
        alias = "defaultBowVelocityMps",
        alias = "bowVelocityMps"
    )]
    pub default_bow_velocity_mps: f32,
    #[serde(
        default = "default_bow_force_n",
        alias = "defaultBowForceN",
        alias = "bowForceN"
    )]
    pub default_bow_force_n: f32,
    #[serde(default = "default_bow_beta", alias = "bowBeta")]
    pub bow_beta: f32,
    #[serde(default = "default_bow_ribbon_width_m", alias = "bowRibbonWidthM")]
    pub bow_ribbon_width_m: f32,
    #[serde(default)]
    pub soundbox: Option<SoundboxPreset>,
}

impl BowedStringPreset {
    /// Computes Schelleng (1973) bow-force wedge limits `(f_min_n, f_max_n, regime_label)`.
    pub fn schelleng_wedge(&self) -> (f32, f32, &'static str) {
        let z0 = self.wave_impedance_z0.max(0.02);
        let v_bow = self.default_bow_velocity_mps.abs().max(0.01);
        let beta = self.bow_beta.clamp(0.03, 0.5);
        let f_min = (0.042 * z0 * v_bow) / (beta * beta);
        let f_max = (4.6 * z0 * v_bow) / beta;
        let force = self.default_bow_force_n.max(0.0);
        let regime = if force < f_min {
            "Flautando"
        } else if force > f_max {
            "Raucous"
        } else {
            "Helmholtz"
        };
        (f_min, f_max, regime)
    }
}

/// 3D Vibro-Acoustic Body Impulse Response (`simulate3DVibroAcousticIR` in `solidAcoustics3D.ts`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyIrPayload {
    #[serde(default = "default_body_ir_sample_rate", alias = "sampleRate")]
    pub sample_rate: u32,
    #[serde(default)]
    pub channels: Option<u8>,
    #[serde(default)]
    pub tap_count: Option<usize>,
    #[serde(default = "default_one_f32", alias = "radiationGain")]
    pub radiation_gain: f32,
    #[serde(default, alias = "bodyIrSig")]
    pub signature: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "f32Base64",
        alias = "body_ir_f32_base64",
        alias = "bodyIrF32Base64"
    )]
    pub f32_base64: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "rightF32Base64"
    )]
    pub right_f32_base64: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "wavBase64",
        alias = "body_ir_wav_base64",
        alias = "bodyIrWavBase64"
    )]
    pub wav_base64: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        alias = "body_ir_48k",
        alias = "bodyIr48k",
        alias = "ir"
    )]
    pub samples: Vec<f32>,
}

fn decode_clean_base64(input: &str) -> Result<Vec<u8>, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let raw = if let Some(idx) = trimmed.find(";base64,") {
        &trimmed[idx + ";base64,".len()..]
    } else {
        trimmed
    };
    let cleaned: Vec<u8> = raw
        .bytes()
        .filter(|b| !matches!(b, b'\n' | b'\r' | b' ' | b'\t'))
        .collect();
    base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .or_else(|_| {
            let unpadded: Vec<u8> = cleaned.iter().copied().take_while(|&b| b != b'=').collect();
            base64::engine::general_purpose::STANDARD_NO_PAD.decode(&unpadded)
        })
        .map_err(|e| format!("Invalid base64 payload: {e}"))
}

fn decode_minimal_wav_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Invalid RIFF WAVE header in body_ir wav_base64".to_string());
    }
    let mut pos = 12usize;
    let mut audio_format = 1u16;
    let mut channels = 1u16;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_size).min(bytes.len());
        if chunk_id == b"fmt " && body_end - body_start >= 16 {
            let fmt = &bytes[body_start..body_end];
            audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
            channels = u16::from_le_bytes([fmt[2], fmt[3]]).max(1);
            bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
            break;
        }
        pos = body_start.saturating_add(chunk_size + (chunk_size & 1));
    }

    let raw = data_slice.ok_or_else(|| "RIFF WAVE missing data chunk".to_string())?;
    let ch = channels as usize;
    match (audio_format, bits_per_sample) {
        (3, 32) => {
            let frame_bytes = 4 * ch;
            Ok(raw
                .chunks_exact(frame_bytes)
                .take(MAX_BODY_IR_TAPS)
                .map(|frame| {
                    let s = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                    if s.is_finite() {
                        s.clamp(-2.0, 2.0)
                    } else {
                        0.0
                    }
                })
                .collect())
        }
        (1, 16) => {
            let frame_bytes = 2 * ch;
            Ok(raw
                .chunks_exact(frame_bytes)
                .take(MAX_BODY_IR_TAPS)
                .map(|frame| {
                    let s = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
                    s.clamp(-2.0, 2.0)
                })
                .collect())
        }
        _ => Err(format!(
            "Unsupported WAV format ({audio_format}, {bits_per_sample}-bit) in body_ir"
        )),
    }
}

impl BodyIrPayload {
    /// Encodes a float impulse response into compact little-endian `f32_base64`.
    pub fn encode_from_f32(
        samples: &[f32],
        sample_rate: u32,
        radiation_gain: f32,
        signature: impl Into<String>,
    ) -> Self {
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for &s in samples.iter().take(MAX_BODY_IR_TAPS) {
            let clean = if s.is_finite() { s.clamp(-2.0, 2.0) } else { 0.0 };
            bytes.extend_from_slice(&clean.to_le_bytes());
        }
        let tap_len = samples.len().min(MAX_BODY_IR_TAPS);
        Self {
            sample_rate: sample_rate.max(8_000),
            channels: Some(1),
            tap_count: Some(tap_len),
            radiation_gain: if radiation_gain.is_finite() {
                radiation_gain.clamp(0.1, 4.0)
            } else {
                1.0
            },
            signature: signature.into(),
            f32_base64: Some(base64::engine::general_purpose::STANDARD.encode(&bytes)),
            right_f32_base64: None,
            wav_base64: None,
            samples: Vec::new(),
        }
    }

    /// Fast O(1) tap count estimate for UI badges without allocating.
    pub fn tap_count_hint(&self) -> usize {
        if !self.samples.is_empty() {
            self.samples.len().min(MAX_BODY_IR_TAPS)
        } else if let Some(b64) = &self.f32_base64 {
            let clean_len = b64
                .bytes()
                .filter(|b| !matches!(b, b'\n' | b'\r' | b' ' | b'\t' | b'='))
                .count();
            ((clean_len * 3) / 16).min(MAX_BODY_IR_TAPS)
        } else if let Some(wav) = &self.wav_base64 {
            let clean_len = wav.len().saturating_sub(60);
            ((clean_len * 3) / 8).min(MAX_BODY_IR_TAPS)
        } else {
            0
        }
    }

    /// Deterministic 64-bit FNV-1a hash of the IR identity & encoded payload.
    pub fn signature_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for bytes in [
            self.signature.as_bytes(),
            &self.sample_rate.to_le_bytes(),
            &self.radiation_gain.to_bits().to_le_bytes(),
            self.f32_base64.as_deref().unwrap_or("").as_bytes(),
            self.right_f32_base64.as_deref().unwrap_or("").as_bytes(),
            self.wav_base64.as_deref().unwrap_or("").as_bytes(),
        ] {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        for &s in self.samples.iter().take(64) {
            for b in s.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    /// Decodes inline `samples`, `f32_base64`, or `wav_base64` into sanitized `f32` taps.
    pub fn decode_samples(&self) -> Result<Vec<f32>, String> {
        if !self.samples.is_empty() {
            return Ok(self
                .samples
                .iter()
                .copied()
                .take(MAX_BODY_IR_TAPS)
                .map(|s| if s.is_finite() { s.clamp(-2.0, 2.0) } else { 0.0 })
                .collect());
        }
        if let Some(b64) = &self.f32_base64 {
            let bytes = decode_clean_base64(b64)?;
            if bytes.is_empty() {
                return Ok(Vec::new());
            }
            if bytes.len() % 4 != 0 {
                return Err(format!(
                    "Invalid body_ir f32_base64 byte length {} (not a multiple of 4)",
                    bytes.len()
                ));
            }
            let (chunks, _) = bytes.as_chunks::<4>();
            return Ok(chunks
                .iter()
                .take(MAX_BODY_IR_TAPS)
                .map(|&c| {
                    let s = f32::from_le_bytes(c);
                    if s.is_finite() {
                        s.clamp(-2.0, 2.0)
                    } else {
                        0.0
                    }
                })
                .collect());
        }
        if let Some(wav_b64) = &self.wav_base64 {
            let bytes = decode_clean_base64(wav_b64)?;
            if bytes.is_empty() {
                return Ok(Vec::new());
            }
            return decode_minimal_wav_f32(&bytes);
        }
        Ok(Vec::new())
    }

    /// Decodes optional right-channel stereo IR (`right_f32_base64`) into sanitized `f32` taps.
    pub fn decode_right_samples(&self) -> Result<Option<Vec<f32>>, String> {
        let Some(b64) = &self.right_f32_base64 else {
            return Ok(None);
        };
        let bytes = decode_clean_base64(b64)?;
        if bytes.is_empty() {
            return Ok(None);
        }
        if bytes.len() % 4 != 0 {
            return Err(format!(
                "Invalid body_ir right_f32_base64 byte length {} (not a multiple of 4)",
                bytes.len()
            ));
        }
        let (chunks, _) = bytes.as_chunks::<4>();
        Ok(Some(
            chunks
                .iter()
                .take(MAX_BODY_IR_TAPS)
                .map(|&c| {
                    let s = f32::from_le_bytes(c);
                    if s.is_finite() {
                        s.clamp(-2.0, 2.0)
                    } else {
                        0.0
                    }
                })
                .collect(),
        ))
    }

    /// Resamples a decoded mono or stereo IR slice to `target_sample_rate`.
    pub fn resample_slice_to(
        raw: &[f32],
        src_sample_rate: u32,
        target_sample_rate: f32,
        max_taps: usize,
    ) -> Vec<f32> {
        let cap = max_taps.clamp(64, MAX_BODY_IR_TAPS);
        if raw.is_empty() {
            return Vec::new();
        }
        let src_sr = (src_sample_rate.max(8_000)) as f32;
        let dst_sr = target_sample_rate.clamp(8_000.0, 192_000.0);
        if (dst_sr - src_sr).abs() < 1.0 {
            return raw.iter().copied().take(cap).collect();
        }
        let out_len = (((raw.len() as f32) * dst_sr / src_sr).round() as usize).clamp(64, cap);
        let ratio = src_sr / dst_sr;
        let dt_gain = ratio;
        let max_idx = raw.len() - 1;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src_pos = (i as f32) * ratio;
            let i0 = (src_pos.floor() as usize).min(max_idx);
            let i1 = (i0 + 1).min(max_idx);
            let frac = src_pos - (i0 as f32);
            let ym1 = raw[i0.saturating_sub(1)];
            let y0 = raw[i0];
            let y1 = raw[i1];
            let y2 = raw[(i1 + 1).min(max_idx)];
            let c0 = y0;
            let c1 = 0.5 * (y1 - ym1);
            let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
            let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
            let interp = ((c3 * frac + c2) * frac + c1) * frac + c0;
            out.push((interp * dt_gain).clamp(-2.0, 2.0));
        }
        out
    }

    /// Resamples the decoded 3D Body IR to `target_sample_rate` (off-audio-thread!).
    pub fn resampled_to(&self, target_sample_rate: f32, max_taps: usize) -> Result<Vec<f32>, String> {
        let raw = self.decode_samples()?;
        Ok(Self::resample_slice_to(&raw, self.sample_rate, target_sample_rate, max_taps))
    }

    /// Resamples optional right-channel 3D Body IR to `target_sample_rate`.
    pub fn resampled_right_to(
        &self,
        target_sample_rate: f32,
        max_taps: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        let Some(raw) = self.decode_right_samples()? else {
            return Ok(None);
        };
        if raw.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self::resample_slice_to(
            &raw,
            self.sample_rate,
            target_sample_rate,
            max_taps,
        )))
    }
}

/// One physics-captured micro-strike inside a `.meshvst` performance gesture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GestureEventPreset {
    #[serde(default)]
    pub time_sec: f32,
    #[serde(default)]
    pub semitone_offset: f32,
    #[serde(default = "default_one_f32")]
    pub velocity: f32,
    #[serde(default)]
    pub pan: f32,
    #[serde(default)]
    pub is_secondary: bool,
}

/// Named one-shot gesture timeline exported from Mesh (e.g. Mark Tree Run Up / Run Down).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GesturePreset {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub label: String,
    pub articulation: ArticulationMode,
    #[serde(default)]
    pub duration_sec: f32,
    #[serde(default)]
    pub events: Vec<GestureEventPreset>,
}

/// Optional performance block in `.meshvst` v3 (physics-captured gestures + 16-step sequencer).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PerformancePreset {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gestures: Vec<GesturePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequencer: Option<crate::dsp::gesture::SequencerConfig>,
}

/// Complete `.meshvst` / JSON v2 preset exported from a 3D Mesh simulation scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshAcousticPreset {
    #[serde(default = "default_schema_version")]
    pub version: u32,
    #[serde(default = "default_preset_id")]
    pub id: String,
    pub name: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, alias = "sourceMeshNode")]
    pub source_mesh_node: Option<String>,
    /// Base64-encoded RGBA PNG snapshot of the Mesh-exported 3D simulation!
    #[serde(default, alias = "previewPngBase64", alias = "imageBase64")]
    pub preview_png_base64: Option<String>,
    #[serde(alias = "instrumentKind")]
    pub instrument_kind: InstrumentKind,
    #[serde(default)]
    pub wind: Option<WindBorePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bowed: Option<BowedStringPreset>,
    #[serde(default)]
    pub modal: Option<ModalBodyPreset>,
    #[serde(default)]
    pub string: Option<PluckedStringPreset>,
    /// Optional 48 kHz 3D Vibro-Acoustic Impulse Response (`simulate3DVibroAcousticIR`).
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "bodyIr")]
    pub body_ir: Option<BodyIrPayload>,
    // v3 Mesh exporter & VST multi-layer / keyswitch fields
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub membrane: Option<MembranePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonlinear_plate: Option<NonlinearPlatePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rim_singing: Option<RimSingingPreset>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub string_bank: Vec<StringBankEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_admittance: Option<BridgeAdmittancePreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voicing: Option<VoicingPreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_articulation: Option<ArticulationMode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyswitches: Vec<KeyswitchEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub performance: Option<PerformancePreset>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Layer 1 mixer settings (enabled, muted, solo, volume, pan, transpose).
    #[serde(default = "default_true")]
    pub layer1_enabled: bool,
    #[serde(default)]
    pub layer1_muted: bool,
    #[serde(default)]
    pub layer1_solo: bool,
    #[serde(default = "default_one_f32")]
    pub layer1_volume: f32,
    #[serde(default)]
    pub layer1_pan: f32,
    #[serde(default)]
    pub layer1_transpose: i8,
    /// Optional extra stacked layers (Layer 2 & Layer 3; Layer 1 is the root preset).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_layers: Vec<LayerPreset>,
    /// Optional preset-specific Layer 1 macro defaults (reinitialized when loading this preset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_macros: Option<PresetMacroDefaults>,
    /// Optional preset-specific Global FX defaults (reinitialized on load unless FX LOCK is active).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_fx: Option<PresetFxDefaults>,
}

/// Per-preset expressive macro defaults reinitialized when loading a preset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PresetMacroDefaults {
    #[serde(default = "default_one_f32")]
    pub breath_drive: f32,
    #[serde(default)]
    pub embouchure_brightness: f32,
    #[serde(default = "default_one_f32")]
    pub bell_damping: f32,
    #[serde(default = "default_layer_vibrato")]
    pub vibrato_depth: f32,
    #[serde(default = "default_vib_rate")]
    pub vibrato_rate_hz: f32,
    #[serde(default = "default_rev_mix")]
    pub reverb_mix: f32,
    #[serde(default = "default_layer_attack_ms")]
    pub attack_ms: f32,
    #[serde(default = "default_layer_release_ms")]
    pub release_ms: f32,
}

fn default_vib_rate() -> f32 {
    5.5
}

fn default_rev_mix() -> f32 {
    0.13
}

impl Default for PresetMacroDefaults {
    fn default() -> Self {
        Self {
            breath_drive: 1.0,
            embouchure_brightness: 0.0,
            bell_damping: 1.0,
            vibrato_depth: 0.20,
            vibrato_rate_hz: 5.5,
            reverb_mix: 0.13,
            attack_ms: 12.0,
            release_ms: 140.0,
        }
    }
}

/// Serializable Global Master FX defaults stored inside a `.meshvst` preset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PresetFxDefaults {
    #[serde(default)]
    pub dist_on: bool,
    #[serde(default)]
    pub dist_mode: u8,
    #[serde(default = "default_dist_drive")]
    pub dist_drive: f32,
    #[serde(default = "default_dist_tone")]
    pub dist_tone: f32,
    #[serde(default = "default_half_f32")]
    pub dist_mix: f32,
    #[serde(default)]
    pub chorus_on: bool,
    #[serde(default = "default_chorus_rate")]
    pub chorus_rate_hz: f32,
    #[serde(default = "default_half_f32")]
    pub chorus_depth: f32,
    #[serde(default = "default_chorus_mix")]
    pub chorus_mix: f32,
    #[serde(default)]
    pub comp_on: bool,
    #[serde(default = "default_comp_thresh")]
    pub comp_thresh_db: f32,
    #[serde(default = "default_comp_ratio")]
    pub comp_ratio: f32,
    #[serde(default = "default_comp_makeup")]
    pub comp_makeup_db: f32,
    #[serde(default)]
    pub delay_on: bool,
    #[serde(default = "default_delay_ms")]
    pub delay_time_ms: f32,
    #[serde(default = "default_delay_fb")]
    pub delay_feedback: f32,
    #[serde(default = "default_half_f32")]
    pub delay_damping: f32,
    #[serde(default = "default_true")]
    pub delay_ping_pong: bool,
    #[serde(default = "default_delay_mix")]
    pub delay_mix: f32,
    #[serde(default = "default_true")]
    pub reverb_on: bool,
    #[serde(default)]
    pub shimmer_amount: f32,
    #[serde(default)]
    pub shimmer_interval: u8,
    #[serde(default)]
    pub widener_on: bool,
    #[serde(default = "default_widener_width")]
    pub widener_width: f32,
    #[serde(default = "default_bass_mono_hz")]
    pub widener_bass_mono_hz: f32,
}

fn default_dist_drive() -> f32 { 0.35 }
fn default_dist_tone() -> f32 { 0.65 }
fn default_half_f32() -> f32 { 0.50 }
fn default_chorus_rate() -> f32 { 0.85 }
fn default_chorus_mix() -> f32 { 0.32 }
fn default_comp_thresh() -> f32 { -14.0 }
fn default_comp_ratio() -> f32 { 3.0 }
fn default_comp_makeup() -> f32 { 2.0 }
fn default_delay_ms() -> f32 { 340.0 }
fn default_delay_fb() -> f32 { 0.38 }
fn default_delay_mix() -> f32 { 0.24 }
fn default_widener_width() -> f32 { 1.20 }
fn default_bass_mono_hz() -> f32 { 110.0 }

impl Default for PresetFxDefaults {
    fn default() -> Self {
        let f = crate::dsp::FxRackParams::default();
        Self {
            dist_on: f.dist_on,
            dist_mode: f.dist_mode as u8,
            dist_drive: f.dist_drive,
            dist_tone: f.dist_tone,
            dist_mix: f.dist_mix,
            chorus_on: f.chorus_on,
            chorus_rate_hz: f.chorus_rate_hz,
            chorus_depth: f.chorus_depth,
            chorus_mix: f.chorus_mix,
            comp_on: f.comp_on,
            comp_thresh_db: f.comp_thresh_db,
            comp_ratio: f.comp_ratio,
            comp_makeup_db: f.comp_makeup_db,
            delay_on: f.delay_on,
            delay_time_ms: f.delay_time_ms,
            delay_feedback: f.delay_feedback,
            delay_damping: f.delay_damping,
            delay_ping_pong: f.delay_ping_pong,
            delay_mix: f.delay_mix,
            reverb_on: f.reverb_on,
            shimmer_amount: f.shimmer_amount,
            shimmer_interval: f.shimmer_interval as u8,
            widener_on: f.widener_on,
            widener_width: f.widener_width,
            widener_bass_mono_hz: f.widener_bass_mono_hz,
        }
    }
}

impl PresetFxDefaults {
    pub fn to_dsp(&self, reverb_mix: f32) -> crate::dsp::FxRackParams {
        crate::dsp::FxRackParams {
            dist_on: self.dist_on,
            dist_mode: crate::dsp::DistortionMode::from_u8(self.dist_mode),
            dist_drive: self.dist_drive,
            dist_tone: self.dist_tone,
            dist_mix: self.dist_mix,
            chorus_on: self.chorus_on,
            chorus_rate_hz: self.chorus_rate_hz,
            chorus_depth: self.chorus_depth,
            chorus_mix: self.chorus_mix,
            comp_on: self.comp_on,
            comp_thresh_db: self.comp_thresh_db,
            comp_ratio: self.comp_ratio,
            comp_attack_ms: 12.0,
            comp_release_ms: 140.0,
            comp_makeup_db: self.comp_makeup_db,
            delay_on: self.delay_on,
            delay_time_ms: self.delay_time_ms,
            delay_feedback: self.delay_feedback,
            delay_damping: self.delay_damping,
            delay_ping_pong: self.delay_ping_pong,
            delay_mix: self.delay_mix,
            reverb_on: self.reverb_on,
            reverb_mix,
            shimmer_amount: self.shimmer_amount,
            shimmer_interval: crate::dsp::ShimmerInterval::from_u8(self.shimmer_interval),
            widener_on: self.widener_on,
            widener_width: self.widener_width,
            widener_bass_mono_hz: self.widener_bass_mono_hz,
        }
    }
}

impl Default for MeshAcousticPreset {
    fn default() -> Self {
        factory_presets()
            .first()
            .cloned()
            .expect("Built-in factory presets must contain at least one preset")
    }
}

impl MeshAcousticPreset {
    /// Returns effective Layer 1 macro defaults for this preset (explicit or clean neutral defaults).
    pub fn effective_macro_defaults(&self) -> PresetMacroDefaults {
        self.default_macros.unwrap_or_default()
    }

    /// Returns effective Global FX rack defaults for this preset.
    pub fn effective_fx_defaults(&self) -> crate::dsp::FxRackParams {
        let rev = self.effective_macro_defaults().reverb_mix;
        self.default_fx
            .map(|f| f.to_dsp(rev))
            .unwrap_or_else(|| crate::dsp::FxRackParams {
                reverb_mix: rev,
                ..Default::default()
            })
    }

    /// Parses and validates a `.meshvst` / `.json` preset string.
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let preset: Self =
            serde_json::from_str(json).map_err(|e| format!("Invalid .meshvst JSON: {e}"))?;
        preset.validate()?;
        Ok(preset)
    }

    /// Loads and validates a `.meshvst` or `.json` preset file from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read preset '{}': {e}", path.display()))?;
        Self::from_json_str(&content)
    }

    /// Serializes this preset to pretty-printed JSON suitable for `.meshvst` files or DAW state.
    pub fn to_pretty_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize preset JSON: {e}"))
    }

    /// Returns the attached 3D Vibro-Acoustic `BodyIrPayload` if non-empty.
    pub fn effective_body_ir(&self) -> Option<&BodyIrPayload> {
        self.body_ir
            .as_ref()
            .filter(|ir| ir.tap_count_hint() > 0)
    }

    /// Validates acoustic invariants so malformed files fail cleanly before reaching DSP.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("Preset `name` must not be empty".to_string());
        }
        match self.instrument_kind {
            InstrumentKind::WindBore => {
                let w = self.wind.as_ref().ok_or_else(|| {
                    "Preset with `instrument_kind = wind_bore` is missing `wind` parameters"
                        .to_string()
                })?;
                if !w.length_m.is_finite() || w.length_m <= 0.01 {
                    return Err("Wind bore `length_m` must be > 0.01 m".to_string());
                }
                if !w.bell_cutoff_hz.is_finite() || w.bell_cutoff_hz <= 20.0 {
                    return Err("Wind bore `bell_cutoff_hz` must be finite and > 20 Hz".to_string());
                }
            }
            InstrumentKind::BowedString => {
                let b = self.bowed.as_ref().ok_or_else(|| {
                    "Preset with `instrument_kind = bowed_string` is missing `bowed` parameters"
                        .to_string()
                })?;
                if !b.open_fundamental_hz.is_finite() || b.open_fundamental_hz <= 12.0 {
                    return Err(
                        "BowedString `open_fundamental_hz` must be finite and > 12 Hz".to_string(),
                    );
                }
                if !b.wave_impedance_z0.is_finite() || b.wave_impedance_z0 <= 0.005 {
                    return Err(
                        "BowedString `wave_impedance_z0` must be finite and > 0.005 kg/s"
                            .to_string(),
                    );
                }
            }
            InstrumentKind::ModalPercussion | InstrumentKind::PluckedString => {
                if self.modal.is_none() && self.string.is_none() {
                    return Err(
                        "Modal/PluckedString preset requires `modal` or `string` parameters"
                            .to_string(),
                    );
                }
                if let Some(m) = &self.modal {
                    if !m.fundamental_hz.is_finite() || m.fundamental_hz <= 10.0 {
                        return Err("Modal `fundamental_hz` must be > 10 Hz".to_string());
                    }
                }
            }
        }
        if let Some(ir) = &self.body_ir {
            let decoded = ir.decode_samples()?;
            if !decoded.is_empty() && decoded.len() < 16 {
                return Err("Preset `body_ir` must contain at least 16 samples when provided".to_string());
            }
        }
        Ok(())
    }

    /// Decodes `preview_png_base64` (raw Base64 or `data:image/png;base64,...`) into `(width, height, rgba8)`.
    pub fn decode_preview_rgba8(&self) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
        let Some(b64) = self.preview_png_base64.as_deref() else {
            return Ok(None);
        };
        if b64.trim().is_empty() {
            return Ok(None);
        }
        let png_bytes = decode_clean_base64(b64)
            .map_err(|e| format!("Invalid preview_png_base64 encoding: {e}"))?;

        let img = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
            .map_err(|e| format!("Invalid embedded PNG image: {e}"))?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        Ok(Some((w, h, rgba.into_raw())))
    }

    /// Deterministic 64-bit FNV-1a hash of preset identity + image + 3D body IR payload for O(1) UI cache keys.
    pub fn content_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for bytes in [
            self.id.as_bytes(),
            self.name.as_bytes(),
            self.instrument_kind.label().as_bytes(),
            self.preview_png_base64.as_deref().unwrap_or("").as_bytes(),
        ] {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        if let Some(ir) = &self.body_ir {
            h ^= ir.signature_hash();
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Reference fundamental frequency in Hz for UI telemetry badges.
    pub fn summary_pitch_hz(&self) -> f32 {
        match self.instrument_kind {
            InstrumentKind::WindBore => self
                .wind
                .as_ref()
                .map(|w| {
                    let mode0 = w.resonant_modes_hz.first().copied().unwrap_or(261.63);
                    if w.exciter == WindExciter::BrassLip && w.default_embouchure_hz < 0.68 * mode0
                    {
                        w.default_embouchure_hz.max(24.0)
                    } else {
                        mode0
                    }
                })
                .unwrap_or(261.63),
            InstrumentKind::BowedString => self
                .bowed
                .as_ref()
                .map(|b| b.open_fundamental_hz)
                .unwrap_or(146.83),
            InstrumentKind::ModalPercussion | InstrumentKind::PluckedString => self
                .modal
                .as_ref()
                .map(|m| m.fundamental_hz)
                .or_else(|| self.string.as_ref().map(|s| s.fundamental_hz))
                .unwrap_or(261.63),
        }
    }

    /// Converts this preset into a fixed-capacity, zero-allocation `ActiveDspPatch` at 48 kHz.
    pub fn to_active_dsp_patch(&self) -> ActiveDspPatch {
        self.to_active_dsp_patch_for_rate(48_000.0)
    }

    /// Returns the default articulation for this preset (explicit or family default).
    pub fn effective_default_articulation(&self) -> ArticulationMode {
        if let Some(a) = self.default_articulation {
            return a;
        }
        if self.rim_singing.is_some() {
            return ArticulationMode::RimRub;
        }
        let is_hammer = self
            .string
            .as_ref()
            .and_then(|s| s.waveguide.as_ref())
            .is_some_and(|w| w.excitation_type == "hammer");
        ArticulationMode::default_for_kind(
            self.instrument_kind,
            is_hammer,
            self.membrane.is_some(),
        )
    }

    /// Returns active keyswitch bindings (explicit or family defaults).
    pub fn effective_keyswitches(&self) -> Vec<KeyswitchEntry> {
        if !self.keyswitches.is_empty() {
            return self
                .keyswitches
                .iter()
                .copied()
                .take(MAX_KEYSWITCHES)
                .collect();
        }
        if self.rim_singing.is_some() {
            return vec![
                KeyswitchEntry { midi_note: 24, mode: ArticulationMode::RimRub, momentary: false, layer_mask: 0b111 },
                KeyswitchEntry { midi_note: 25, mode: ArticulationMode::PercMallet, momentary: false, layer_mask: 0b111 },
                KeyswitchEntry { midi_note: 26, mode: ArticulationMode::PercHardStick, momentary: false, layer_mask: 0b111 },
                KeyswitchEntry { midi_note: 27, mode: ArticulationMode::PercChoke, momentary: true, layer_mask: 0b111 },
            ];
        }
        KeyswitchEntry::defaults_for_kind(self.instrument_kind, self.membrane.is_some())
    }

    /// Converts a single layer's parameters into a real-time-safe `ActiveLayerPatch`.
    #[allow(clippy::too_many_arguments)]
    fn build_layer_patch(
        enabled: bool,
        muted: bool,
        solo: bool,
        volume: f32,
        pan: f32,
        transpose_semitones: i8,
        detune_cents: f32,
        key_low: u8,
        key_high: u8,
        vel_low: u8,
        vel_high: u8,
        drive: f32,
        brightness: f32,
        damping: f32,
        vibrato: f32,
        attack_ms: f32,
        release_ms: f32,
        articulation: ArticulationMode,
        kind: InstrumentKind,
        wind: Option<&WindBorePreset>,
        bowed: Option<&BowedStringPreset>,
        modal: Option<&ModalBodyPreset>,
        string: Option<&PluckedStringPreset>,
        membrane: Option<&MembranePreset>,
        nonlinear_plate: Option<&NonlinearPlatePreset>,
        rim_singing: Option<&RimSingingPreset>,
        bridge_admittance: Option<&BridgeAdmittancePreset>,
        body_ir: Option<&BodyIrPayload>,
        string_bank: &[StringBankEntry],
        sr: f32,
    ) -> crate::dsp::ActiveLayerPatch {
        let mut base = match kind {
            InstrumentKind::WindBore => {
                if let Some(w) = wind {
                    let toneholes: Vec<DspToneholeSpec> = w
                        .toneholes
                        .iter()
                        .map(|th| DspToneholeSpec {
                            axial_fraction: th.axial_fraction,
                            radius_mm: th.radius_mm,
                            open_amount: th.open_amount,
                        })
                        .collect();
                    let (grid_f_min, grid_f_step, grid_mag_norm): (f32, f32, &[f32]) =
                        if let Some(g) = &w.impedance_grid {
                            (g.f_min, g.f_step, g.mag_norm.as_slice())
                        } else {
                            (55.0, 5.0, &[])
                        };
                    let mut p = ActiveDspPatch::from_wind_params(
                        w.exciter.to_dsp(),
                        w.bore_shape.to_dsp(),
                        w.bell_cutoff_hz,
                        w.mute_factor,
                        w.breach_factor,
                        w.length_m,
                        &w.profile_radii_m,
                        &toneholes,
                        &w.resonant_modes_hz,
                        &w.mode_impedance_peaks,
                        grid_f_min,
                        grid_f_step,
                        grid_mag_norm,
                        w.default_breath_kpa,
                        w.harmonic_lock_mode,
                    )
                    .with_wind_embouchure(w.default_embouchure_hz);
                    if w.brassiness > 0.0 {
                        p.wind.brassiness = w.brassiness.clamp(0.0, 1.0);
                    }
                    if let Some(ll) = w.labium_length_m {
                        p.wind.labium_length_m = ll.clamp(0.003, 0.025);
                    }
                    if w.bore_mode.as_deref() == Some("reflection") {
                        if let Some(b64) = w.reflection_ir_f32_base64.as_deref() {
                            if let Ok(bytes) = decode_clean_base64(b64) {
                                let (chunks, _) = bytes.as_chunks::<4>();
                                let taps: Vec<f32> = chunks
                                    .iter()
                                    .take(crate::dsp::wind::MAX_REFLECTION_IR_TAPS)
                                    .map(|&c| {
                                        let v = f32::from_le_bytes(c);
                                        if v.is_finite() { v.clamp(-1.5, 1.5) } else { 0.0 }
                                    })
                                    .collect();
                                if taps.len() >= 8 {
                                    p.wind.bore_mode = crate::dsp::wind::WindBoreMode::Reflection;
                                    p.wind.reflection_ir = Some(std::sync::Arc::new(taps));
                                    if let Some(&f0) = w.resonant_modes_hz.first() {
                                        if f0.is_finite() && f0 > 40.0 {
                                            p.wind.reference_pitch_hz = f0.clamp(45.0, 3500.0);
                                            p.wind.resonant_modes_hz[0] = f0.clamp(45.0, 3500.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    p
                } else {
                    ActiveDspPatch::clarinet()
                }
            }
            InstrumentKind::BowedString => {
                let b_patch = if let Some(b) = bowed {
                    let sb = b.soundbox.as_ref();
                    BowedStringPatch {
                        open_fundamental_hz: b.open_fundamental_hz.clamp(20.0, 2000.0),
                        scale_length_m: b.length_m.clamp(0.12, 4.0),
                        wave_impedance_z0: b.wave_impedance_z0.clamp(0.02, 5.0),
                        brightness: b.brightness.clamp(0.05, 1.0),
                        default_bow_velocity_mps: b.default_bow_velocity_mps.clamp(0.02, 1.5),
                        default_bow_force_n: b.default_bow_force_n.clamp(0.02, 12.0),
                        bow_beta: b.bow_beta.clamp(0.03, 0.5),
                        bow_ribbon_width_m: b.bow_ribbon_width_m.clamp(0.0015, 0.04),
                        has_soundbox: sb.is_some(),
                        helmholtz_hz: sb.and_then(|s| s.helmholtz_hz).unwrap_or(0.0),
                        helmholtz_q: sb.map(|s| s.helmholtz_q).unwrap_or(10.5),
                        top_plate_hz: sb.map(|s| s.top_plate_hz).unwrap_or(186.5),
                        body_mode_hz: sb.map(|s| s.body_mode_hz).unwrap_or(338.0),
                        dipole_cancel_hz: sb.map(|s| s.dipole_cancel_hz).unwrap_or(768.0),
                        dipole_cancel_db: sb.map(|s| s.dipole_cancel_db).unwrap_or(0.0),
                        bridge_hill_hz: sb.map(|s| s.bridge_hill_hz).unwrap_or(2180.0),
                        bridge_hill_gain_db: sb.map(|s| s.bridge_hill_gain_db).unwrap_or(0.0),
                        radiation_gain: sb.map(|s| s.radiation_gain).unwrap_or(0.85),
                    }
                } else {
                    BowedStringPatch::default()
                };
                // Also derive a realistic pizzicato/mallet modal bank from the bowed string so
                // keyswitches (C#0 Pluck / D0 Mallet) sound physically coupled to the same corpus!
                let f0 = b_patch.open_fundamental_hz;
                let inharm_b = bowed.map(|b| b.inharmonicity_b.max(0.0)).unwrap_or(0.00015);
                let pluck_pos = 0.22_f32;
                let mut modes = Vec::with_capacity(14);
                for n in 1..=12 {
                    let nf = n as f32;
                    let fn_hz = nf * f0 * (1.0 + inharm_b * nf * nf).sqrt();
                    let comb = (nf * std::f32::consts::PI * pluck_pos).sin().abs();
                    if comb >= 0.04 && fn_hz < 17_500.0 {
                        modes.push(ModalModeSpec {
                            freq_hz: fn_hz,
                            gain: (comb / nf.powf(1.28)).min(1.0),
                            decay_sec: (2.1 / nf.powf(0.85)).clamp(0.08, 3.8),
                            fixed_body_mode: false,
                        });
                    }
                }
                if b_patch.has_soundbox && b_patch.helmholtz_hz > 20.0 {
                    modes.push(ModalModeSpec {
                        freq_hz: b_patch.helmholtz_hz,
                        gain: 0.24,
                        decay_sec: 0.09,
                        fixed_body_mode: true,
                    });
                }
                let mut patch = ActiveDspPatch::from_bowed_patch(b_patch);
                let derived_modal = ActiveDspPatch::from_modal_params(
                    true,
                    f0,
                    DspModalRegime::Tube,
                    0.0009,
                    bowed.map(|b| b.brightness).unwrap_or(0.56),
                    bowed.map(|b| b.intrinsic_q).unwrap_or(1150.0),
                    &modes,
                );
                patch.modal = derived_modal.modal;
                patch
            }
            InstrumentKind::ModalPercussion | InstrumentKind::PluckedString => {
                let is_pluck = kind == InstrumentKind::PluckedString
                    || modal.is_some_and(|m| m.is_pluck);
                let mut patch = if let Some(m) = modal {
                    let modes: Vec<ModalModeSpec> = m
                        .modes
                        .iter()
                        .map(|mv| ModalModeSpec {
                            freq_hz: mv.freq_hz,
                            gain: mv.gain,
                            decay_sec: mv.decay_sec,
                            fixed_body_mode: mv.fixed_body_mode,
                        })
                        .collect();
                    ActiveDspPatch::from_modal_params(
                        is_pluck,
                        m.fundamental_hz,
                        m.regime.to_dsp(),
                        m.contact_duration_sec,
                        m.material.brightness,
                        m.material.quality_q,
                        &modes,
                    )
                    .with_modal_spatial(
                        m.strike_xi,
                        m.radiating_width_m,
                        &m.raw_freqs_hz,
                        &m.raw_base_gains,
                        &m.raw_mode_qs,
                        &m.mode_vectors,
                    )
                } else if let Some(s) = string {
                    let f0 = s.fundamental_hz.clamp(20.0, 4000.0);
                    let b = s.inharmonicity_b.max(0.0);
                    let pluck_pos = s.pluck_pos.clamp(0.05, 0.5);
                    let mut modes = Vec::with_capacity(14);
                    for n in 1..=12 {
                        let nf = n as f32;
                        let fn_hz = nf * f0 * (1.0 + b * nf * nf).sqrt();
                        let comb = (nf * std::f32::consts::PI * pluck_pos).sin().abs();
                        if comb >= 0.04 && fn_hz < 17_500.0 {
                            modes.push(ModalModeSpec {
                                freq_hz: fn_hz,
                                gain: (comb / nf.powf(1.32)).min(1.0),
                                decay_sec: (1.8 / nf).clamp(0.05, 3.5),
                                fixed_body_mode: false,
                            });
                        }
                    }
                    if let Some(sb) = &s.soundbox {
                        if let Some(fh) = sb.helmholtz_hz {
                            modes.push(ModalModeSpec {
                                freq_hz: fh,
                                gain: 0.22,
                                decay_sec: 0.08,
                                fixed_body_mode: true,
                            });
                        }
                        modes.push(ModalModeSpec {
                            freq_hz: sb.top_plate_hz,
                            gain: 0.16,
                            decay_sec: 0.05,
                            fixed_body_mode: true,
                        });
                    }
                    ActiveDspPatch::from_modal_params(
                        true,
                        f0,
                        DspModalRegime::Tube,
                        0.00075,
                        s.material.intrinsic_brightness(),
                        1150.0,
                        &modes,
                    )
                } else {
                    ActiveDspPatch::plucked_string()
                };
                // Also populate bowed patch from plucked string so C0 Bow keyswitch works on guitars/lyres!
                if let Some(s) = string {
                    let sb = s.soundbox.as_ref();
                    patch.bowed = BowedStringPatch {
                        open_fundamental_hz: s.fundamental_hz.clamp(20.0, 2000.0),
                        scale_length_m: s.length_m.clamp(0.12, 4.0),
                        wave_impedance_z0: s
                            .waveguide
                            .as_ref()
                            .map(|w| w.wave_impedance_z0)
                            .unwrap_or(0.28)
                            .clamp(0.02, 5.0),
                        brightness: s.material.intrinsic_brightness(),
                        default_bow_velocity_mps: 0.30,
                        default_bow_force_n: 0.85,
                        bow_beta: 0.10,
                        bow_ribbon_width_m: 0.009,
                        has_soundbox: sb.is_some(),
                        helmholtz_hz: sb.and_then(|x| x.helmholtz_hz).unwrap_or(0.0),
                        helmholtz_q: sb.map(|x| x.helmholtz_q).unwrap_or(10.5),
                        top_plate_hz: sb.map(|x| x.top_plate_hz).unwrap_or(186.5),
                        body_mode_hz: sb.map(|x| x.body_mode_hz).unwrap_or(338.0),
                        dipole_cancel_hz: sb.map(|x| x.dipole_cancel_hz).unwrap_or(768.0),
                        dipole_cancel_db: sb.map(|x| x.dipole_cancel_db).unwrap_or(0.0),
                        bridge_hill_hz: sb.map(|x| x.bridge_hill_hz).unwrap_or(2180.0),
                        bridge_hill_gain_db: sb.map(|x| x.bridge_hill_gain_db).unwrap_or(0.0),
                        radiation_gain: sb.map(|x| x.radiation_gain).unwrap_or(0.85),
                    };
                }
                patch
            }
        };

        if let Some(ir) = body_ir.filter(|ir| ir.tap_count_hint() > 0) {
            if let Ok(resampled_l) = ir.resampled_to(sr, MAX_BODY_IR_TAPS) {
                if !resampled_l.is_empty() {
                    let resampled_r = ir.resampled_right_to(sr, MAX_BODY_IR_TAPS).ok().flatten();
                    base = base.with_stereo_body_ir(
                        &resampled_l,
                        resampled_r.as_deref(),
                        sr,
                        ir.radiation_gain,
                        ir.signature_hash(),
                    );
                }
            }
        }

        let mut string_wg = crate::dsp::StringWaveguidePatch::default_cremonese_cello();
        if let Some(b) = bowed {
            string_wg.open_fundamental_hz = b.open_fundamental_hz.clamp(20.0, 2000.0);
            string_wg.scale_length_m = b.length_m.clamp(0.12, 4.0);
            string_wg.wave_impedance_z0 = b.wave_impedance_z0.clamp(0.02, 5.0);
            string_wg.inharmonicity_b = b.inharmonicity_b.clamp(0.0, 0.02);
            string_wg.intrinsic_q = b.intrinsic_q.clamp(60.0, 5000.0);
            string_wg.material_brightness = b.brightness.clamp(0.05, 1.0);
            string_wg.default_bow_velocity_mps = b.default_bow_velocity_mps.clamp(0.02, 1.5);
            string_wg.default_bow_force_n = b.default_bow_force_n.clamp(0.02, 12.0);
            string_wg.bow_beta = b.bow_beta.clamp(0.03, 0.5);
            string_wg.bow_ribbon_width_m = b.bow_ribbon_width_m.clamp(0.0015, 0.04);
        } else if let Some(s) = string {
            string_wg.bridge_mode_count = 0;
            string_wg.open_fundamental_hz = s.fundamental_hz.clamp(20.0, 2000.0);
            string_wg.scale_length_m = s.length_m.clamp(0.12, 4.0);
            string_wg.inharmonicity_b = s.inharmonicity_b.clamp(0.0, 0.02);
            string_wg.pluck_pos = s.pluck_pos.clamp(0.04, 0.48);
            string_wg.material_brightness = s.material.intrinsic_brightness();
            if let Some(wg) = &s.waveguide {
                string_wg.wave_impedance_z0 = wg.wave_impedance_z0.clamp(0.02, 5.0);
                string_wg.intrinsic_q = wg.intrinsic_q.clamp(60.0, 5000.0);
                string_wg.material_brightness = wg.material_brightness.clamp(0.05, 1.0);
                string_wg.bridge_coupling = wg.bridge_coupling.clamp(0.0, 1.0);
                string_wg.polarization_angle_rad =
                    (wg.polarization_angle_deg.clamp(0.0, 90.0)).to_radians();
                string_wg.action_height_mm = wg.action_height_mm.clamp(0.2, 25.0);
                string_wg.pick_width_frac = wg.pick_width_frac.clamp(0.002, 0.12);
                string_wg.pitch_droop_scale = wg.pitch_droop_scale.clamp(0.0, 4.0);
                string_wg.radiation_gain = wg.radiation_gain.clamp(0.45, 1.4);
                string_wg.unison_detune_ratio =
                    (2.0_f32.powf(wg.unison_detune_cents.clamp(0.0, 15.0) / 1200.0) - 1.0)
                        .clamp(0.0, 0.012);
                string_wg.sympathetic_resonance = wg.sympathetic_resonance.clamp(0.0, 1.0);
                if let Some(fh) = wg.felt_hardness {
                    string_wg.felt_hardness = fh.clamp(0.3, 2.2);
                }
                if let Some(fhyst) = wg.felt_hysteresis {
                    string_wg.felt_hysteresis = fhyst.clamp(0.0, 0.003);
                }
                if let Some(bloom) = wg.soundboard_bloom_ms {
                    string_wg.soundboard_bloom_ms = bloom.clamp(2.0, 45.0);
                }
                if let Some(kg) = wg.hammer_knock_gain {
                    string_wg.hammer_knock_gain = kg.clamp(0.0, 0.05);
                }
            }
        }

        if !string_bank.is_empty() {
            // Deduplicate unison strings per MIDI note into sorted physical courses
            // so 88-key playback interpolates & extrapolates real per-note B and Z0!
            let mut by_midi: std::collections::BTreeMap<u8, (f64, f64, f64, f64, usize)> =
                std::collections::BTreeMap::new();
            for entry in string_bank {
                if !entry.fundamental_hz.is_finite() || entry.fundamental_hz < 16.0 {
                    continue;
                }
                let e = by_midi.entry(entry.midi_note).or_insert((0.0, 0.0, 0.0, 0.0, 0));
                e.0 += entry.fundamental_hz as f64;
                e.1 += entry.length_m.max(0.05) as f64;
                e.2 += entry.inharmonicity_b.max(0.0) as f64;
                e.3 += entry.wave_impedance_z0.max(0.02) as f64;
                e.4 += 1;
            }
            let mut courses: Vec<crate::dsp::StringCourseSpec> = by_midi
                .into_values()
                .filter(|v| v.4 > 0)
                .map(|(f, l, b, z, cnt)| {
                    let inv = 1.0 / cnt as f64;
                    crate::dsp::StringCourseSpec {
                        fundamental_hz: (f * inv) as f32,
                        length_m: (l * inv) as f32,
                        inharmonicity_b: (b * inv) as f32,
                        wave_impedance_z0: (z * inv) as f32,
                    }
                })
                .collect();
            courses.sort_by(|a, b| a.fundamental_hz.total_cmp(&b.fundamental_hz));
            let count = courses.len().min(crate::dsp::MAX_STRING_COURSES);
            string_wg.course_count = count;
            for (i, c) in courses.into_iter().take(count).enumerate() {
                string_wg.courses[i] = c;
            }
        }

        if let Some(ba) = bridge_admittance {
            let count = ba.modes.len().min(crate::dsp::MAX_BRIDGE_MODES);
            if count > 0 {
                string_wg.bridge_mode_count = count;
                for (i, m) in ba.modes.iter().take(count).enumerate() {
                    string_wg.bridge_modes[i] = crate::dsp::BridgeModeSpec {
                        freq_hz: m.freq_hz,
                        q: m.q,
                        admittance_gain: m.admittance_gain,
                    };
                }
            }
        }

        let (use_vk_plate, vk_plate) = if let Some(np) = nonlinear_plate {
            let mut vp = crate::dsp::VkPlatePatch::default_b20_crash_cymbal();
            vp.crash_sensitivity = np.crash_sensitivity.clamp(0.2, 3.0);
            vp.bloom_delay_ms = np.bloom_delay_ms.clamp(4.0, 300.0);
            vp.pitch_glide_cents = np.pitch_glide_cents.clamp(0.0, 120.0);
            vp.shimmer_mix = np.shimmer_mix.clamp(0.0, 1.0);
            vp.arch_ratio = np.arch_ratio.clamp(0.0, 0.45);
            vp.wash_decay_sec = np.wash_decay_sec.clamp(0.015, 1.5);
            vp.sizzle_decay_sec = np.sizzle_decay_sec.clamp(0.010, 0.8);
            vp.air_rolloff_hz = np.air_rolloff_hz.clamp(5000.0, 18_000.0);
            vp.stick_attack_gain = np.stick_attack_gain.clamp(0.0, 2.0);
            vp.bronze_damping = np.bronze_damping.clamp(0.4, 25.0);
            if let Some(m) = modal {
                vp.fundamental_hz = m.fundamental_hz.clamp(40.0, 4000.0);
                vp.quality_q = m.material.quality_q.clamp(40.0, 6000.0);
                vp.brightness = m.material.brightness.clamp(0.1, 1.0);
                if !m.raw_freqs_hz.is_empty() && m.fundamental_hz > 10.0 {
                    let count = m.raw_freqs_hz.len().min(crate::dsp::MAX_VK_MODES);
                    for (i, &f) in m.raw_freqs_hz.iter().take(count).enumerate() {
                        vp.mode_ratios[i] = (f / m.fundamental_hz).clamp(0.5, 40.0);
                    }
                    // When Mesh exports the lowest 4-8 Legendre-Rayleigh-Ritz modes, anchor those
                    // real 3D ratios and keep the remaining Chladni overtone basis up to 36 modes
                    // (matching `buildPlateModalBasis` in Mesh `vkModalPlate.ts`).
                    if count < crate::dsp::MAX_VK_MODES {
                        let last_real = vp.mode_ratios[count - 1];
                        let base_next = vp.mode_ratios[count].max(1.0);
                        let scale = if base_next <= last_real * 1.05 {
                            (last_real * 1.12) / base_next
                        } else {
                            1.0
                        };
                        for ratio in vp.mode_ratios.iter_mut().take(crate::dsp::MAX_VK_MODES).skip(count) {
                            *ratio = (*ratio * scale).clamp(0.5, 40.0);
                        }
                        vp.mode_count = crate::dsp::MAX_VK_MODES;
                    } else {
                        vp.mode_count = count;
                    }
                }
            }
            (true, vp)
        } else {
            (false, crate::dsp::VkPlatePatch::default_b20_crash_cymbal())
        };

        let (use_coupled_drum, coupled_drum) = if let Some(mem) = membrane {
            let mut dp = if mem.is_closed_kettle {
                crate::dsp::CoupledDrumPatch::default_timpani()
            } else {
                crate::dsp::CoupledDrumPatch::default_concert_snare()
            };
            if mem.radius_m > 0.03 {
                dp.radius_m = mem.radius_m.clamp(0.04, 1.2);
            }
            if mem.tension_n_per_m > 20.0 {
                dp.tension_n_per_m = mem.tension_n_per_m.clamp(40.0, 55_000.0);
            }
            if mem.areal_density_kg_m2 > 0.02 {
                dp.areal_density_kg_m2 = mem.areal_density_kg_m2.clamp(0.05, 5.0);
            }
            dp.has_shell_cavity = mem.has_shell_cavity;
            dp.is_closed_kettle = mem.is_closed_kettle;
            dp.snare_buzz = mem.snare_strainer_tension.clamp(0.0, 1.0);
            dp.rimshot_sensitivity = mem.rimshot_sensitivity.clamp(0.0, 2.0);
            (true, dp)
        } else {
            (false, crate::dsp::CoupledDrumPatch::default_concert_snare())
        };

        let (use_rim_singing, rim_singing_patch) = if let Some(rs) = rim_singing {
            let mut rp = crate::dsp::RimSingingPatch::default_crystal_bowl();
            rp.rim_radius_m = rs.rim_radius_m.clamp(0.03, 0.35);
            rp.default_normal_force_n = rs.default_normal_force_n.clamp(0.3, 8.0);
            rp.default_slip_speed_mps = rs.default_slip_speed_mps.clamp(0.05, 0.60);
            rp.mu_friction = rs.mu_friction.clamp(0.14, 1.2);
            rp.roughness = rs.roughness.clamp(0.04, 0.85);
            rp.doublet_split_frac = rs.doublet_split_frac.clamp(0.0001, 0.006);
            if !rs.modes.is_empty() {
                let count = rs.modes.len().min(crate::dsp::MAX_RIM_MODES);
                rp.mode_count = count;
                rp.fundamental_hz = rs.modes[0].freq_hz.clamp(40.0, 2400.0);
                for (i, m) in rs.modes.iter().take(count).enumerate() {
                    rp.modes[i] = crate::dsp::RimModeSpec {
                        n: m.n.clamp(2, 6),
                        freq_hz: m.freq_hz.clamp(40.0, 12_000.0),
                        modal_mass_kg: m.modal_mass_kg.clamp(0.04, 4.0),
                        quality_q: m.quality_q.clamp(60.0, 4500.0),
                        gain: m.gain.clamp(0.01, 1.0),
                    };
                }
            } else if let Some(m) = modal {
                rp.fundamental_hz = m.fundamental_hz.clamp(40.0, 2400.0);
            }
            (true, rp)
        } else {
            (false, crate::dsp::RimSingingPatch::default_crystal_bowl())
        };

        crate::dsp::ActiveLayerPatch {
            enabled,
            muted,
            solo,
            volume: volume.clamp(0.0, 2.0),
            pan: pan.clamp(-1.0, 1.0),
            transpose_semitones: transpose_semitones.clamp(-24, 24),
            detune_cents: detune_cents.clamp(-50.0, 50.0),
            key_low: key_low.min(127),
            key_high: key_high.min(127),
            vel_low: vel_low.min(127),
            vel_high: vel_high.min(127),
            drive: drive.clamp(0.15, 2.5),
            brightness: brightness.clamp(-1.0, 1.0),
            damping: damping.clamp(0.2, 3.0),
            vibrato: vibrato.clamp(0.0, 1.5),
            attack_sec: (attack_ms * 0.001).clamp(0.0012, 0.5),
            release_sec: (release_ms * 0.001).clamp(0.008, 3.5),
            articulation,
            kind: base.kind,
            wind: base.wind,
            bowed: base.bowed,
            string_wg,
            modal: base.modal,
            use_vk_plate,
            vk_plate,
            use_coupled_drum,
            coupled_drum,
            use_rim_singing,
            rim_singing: rim_singing_patch,
            body_ir: base.body_ir,
        }
    }

    /// Converts this preset into a fixed-capacity, zero-allocation `ActiveDspPatch`, resampling any
    /// 3D Vibro-Acoustic `body_ir` cleanly off-audio-thread to `host_sample_rate`!
    pub fn to_active_dsp_patch_for_rate(&self, host_sample_rate: f32) -> ActiveDspPatch {
        let sr = host_sample_rate.clamp(8_000.0, 192_000.0);
        let layer0 = Self::build_layer_patch(
            self.layer1_enabled,
            self.layer1_muted,
            self.layer1_solo,
            self.layer1_volume,
            self.layer1_pan,
            self.layer1_transpose,
            0.0,
            0,
            127,
            0,
            127,
            1.0,
            0.0,
            1.0,
            0.20,
            12.0,
            140.0,
            self.effective_default_articulation(),
            self.instrument_kind,
            self.wind.as_ref(),
            self.bowed.as_ref(),
            self.modal.as_ref(),
            self.string.as_ref(),
            self.membrane.as_ref(),
            self.nonlinear_plate.as_ref(),
            self.rim_singing.as_ref(),
            self.bridge_admittance.as_ref(),
            self.effective_body_ir(),
            &self.string_bank,
            sr,
        );

        let mut layers = [
            layer0.clone(),
            crate::dsp::ActiveLayerPatch::disabled(),
            crate::dsp::ActiveLayerPatch::disabled(),
        ];

        for (slot_offset, extra) in self.extra_layers.iter().take(MAX_LAYERS - 1).enumerate() {
            layers[slot_offset + 1] = Self::build_layer_patch(
                extra.enabled,
                extra.muted,
                extra.solo,
                extra.volume,
                extra.pan,
                extra.transpose_semitones,
                extra.detune_cents,
                extra.key_low,
                extra.key_high,
                extra.vel_low,
                extra.vel_high,
                extra.drive,
                extra.brightness,
                extra.damping,
                extra.vibrato,
                extra.attack_ms,
                extra.release_ms,
                extra.articulation.unwrap_or_else(|| {
                    let is_h = extra
                        .string
                        .as_ref()
                        .and_then(|s| s.waveguide.as_ref())
                        .is_some_and(|w| w.excitation_type == "hammer");
                    ArticulationMode::default_for_kind(
                        extra.instrument_kind,
                        is_h,
                        extra.membrane.is_some(),
                    )
                }),
                extra.instrument_kind,
                extra.wind.as_ref(),
                extra.bowed.as_ref(),
                extra.modal.as_ref(),
                extra.string.as_ref(),
                extra.membrane.as_ref(),
                extra.nonlinear_plate.as_ref(),
                extra.rim_singing.as_ref(),
                extra.bridge_admittance.as_ref(),
                extra.body_ir.as_ref(),
                &[],
                sr,
            );
        }

        let ks_vec = self.effective_keyswitches();
        let mut keyswitches = [None; MAX_KEYSWITCHES];
        let mut ks_count = 0usize;
        for ks in ks_vec.into_iter().take(MAX_KEYSWITCHES) {
            keyswitches[ks_count] = Some(ks);
            ks_count += 1;
        }

        let mut performance = crate::dsp::PerformancePatch::default();
        if let Some(perf) = self.performance.as_ref() {
            let mut g_count = 0usize;
            for gp in perf.gestures.iter().take(crate::dsp::MAX_GESTURES) {
                let mut track = crate::dsp::GestureTrack {
                    articulation: gp.articulation,
                    duration_sec: gp.duration_sec.clamp(0.05, 10.0),
                    event_count: 0,
                    events: [crate::dsp::GestureEvent::default(); crate::dsp::MAX_GESTURE_EVENTS],
                };
                for ev in gp.events.iter().take(crate::dsp::MAX_GESTURE_EVENTS) {
                    let time_sec = if ev.time_sec.is_finite() {
                        ev.time_sec.clamp(0.0, 10.0)
                    } else {
                        0.0
                    };
                    let semitone_offset = if ev.semitone_offset.is_finite() {
                        ev.semitone_offset.clamp(-48.0, 48.0)
                    } else {
                        0.0
                    };
                    let velocity = if ev.velocity.is_finite() {
                        ev.velocity.clamp(0.02, 1.0)
                    } else {
                        0.75
                    };
                    let pan = if ev.pan.is_finite() {
                        ev.pan.clamp(-0.9, 0.9)
                    } else {
                        0.0
                    };
                    track.events[track.event_count] = crate::dsp::GestureEvent {
                        time_sec,
                        semitone_offset,
                        velocity,
                        pan,
                        is_secondary: ev.is_secondary,
                    };
                    track.event_count += 1;
                }
                if track.event_count > 1 {
                    track.events[..track.event_count]
                        .sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
                }
                if track.event_count > 0 {
                    performance.gestures[g_count] = track;
                    g_count += 1;
                }
            }
            performance.gesture_count = g_count;
            if let Some(seq) = perf.sequencer.as_ref() {
                let mut sc = seq.clone();
                sc.clamp_in_place();
                performance.default_sequencer = sc;
            }
        }

        ActiveDspPatch {
            kind: layer0.kind,
            wind: layer0.wind,
            bowed: layer0.bowed,
            modal: layer0.modal,
            body_ir: layer0.body_ir,
            layers,
            default_articulation: self.effective_default_articulation(),
            keyswitches,
            keyswitch_count: ks_count,
            performance,
        }
    }
}

const FACTORY_PRESET_JSONS: &[(&str, &str)] = &[
    (
        "01_grenadilla_clarinet.meshvst",
        include_str!("../presets/01_grenadilla_clarinet.meshvst"),
    ),
    (
        "02_spun_brass_cornet.meshvst",
        include_str!("../presets/02_spun_brass_cornet.meshvst"),
    ),
    (
        "03_silver_concert_flute.meshvst",
        include_str!("../presets/03_silver_concert_flute.meshvst"),
    ),
    (
        "04_cremonese_bowed_cello.meshvst",
        include_str!("../presets/04_cremonese_bowed_cello.meshvst"),
    ),
    (
        "05_rosewood_marimba.meshvst",
        include_str!("../presets/05_rosewood_marimba.meshvst"),
    ),
    (
        "06_steel_carillon.meshvst",
        include_str!("../presets/06_steel_carillon.meshvst"),
    ),
    (
        "07_soundbox_bronze_lyre.meshvst",
        include_str!("../presets/07_soundbox_bronze_lyre.meshvst"),
    ),
    (
        "08_whoopee_flatulophone.meshvst",
        include_str!("../presets/08_whoopee_flatulophone.meshvst"),
    ),
    (
        "09_crystal_singing_bowl.meshvst",
        include_str!("../presets/09_crystal_singing_bowl.meshvst"),
    ),
    (
        "10_concert_grand_piano.meshvst",
        include_str!("../presets/10_concert_grand_piano.meshvst"),
    ),
    (
        "11_concert_classical_guitar.meshvst",
        include_str!("../presets/11_concert_classical_guitar.meshvst"),
    ),
    (
        "12_ceramic_ocarina.meshvst",
        include_str!("../presets/12_ceramic_ocarina.meshvst"),
    ),
    (
        "13_vibraphone_resonators.meshvst",
        include_str!("../presets/13_vibraphone_resonators.meshvst"),
    ),
    (
        "14_steel_tuning_fork.meshvst",
        include_str!("../presets/14_steel_tuning_fork.meshvst"),
    ),
    (
        "15_b20_crash_cymbal.meshvst",
        include_str!("../presets/15_b20_crash_cymbal.meshvst"),
    ),
    (
        "16_maple_concert_snare.meshvst",
        include_str!("../presets/16_maple_concert_snare.meshvst"),
    ),
    (
        "17_copper_kettle_timpani.meshvst",
        include_str!("../presets/17_copper_kettle_timpani.meshvst"),
    ),
    (
        "18_b20_closed_hihat.meshvst",
        include_str!("../presets/18_b20_closed_hihat.meshvst"),
    ),
    (
        "19_mark_tree_bar_chimes.meshvst",
        include_str!("../presets/19_mark_tree_bar_chimes.meshvst"),
    ),
];

/// Returns all built-in Mesh v3 factory presets (9 embedded `.meshvst` files + 10 curated v3 showcase presets).
pub fn factory_presets() -> &'static [MeshAcousticPreset] {
    static PRESETS: OnceLock<Vec<MeshAcousticPreset>> = OnceLock::new();
    PRESETS.get_or_init(|| {
        let mut list: Vec<MeshAcousticPreset> = FACTORY_PRESET_JSONS
            .iter()
            .map(|(name, raw)| {
                MeshAcousticPreset::from_json_str(raw)
                    .unwrap_or_else(|e| panic!("Invalid built-in preset {name}: {e}"))
            })
            .collect();
        let showcase = crate::preset_bank::build_v3_showcase_presets(&list);
        list.extend(showcase);
        list
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eight_factory_presets_parse_decode_pngs_and_body_irs() {
        let presets = factory_presets();
        assert_eq!(presets.len(), 21);

        let mut saw_cello = false;
        let mut saw_whoopee = false;
        let mut saw_lyre_ir = false;

        for p in presets {
            p.validate().expect("factory preset should validate");
            if p.preview_png_base64.is_some() {
                let decoded = p
                    .decode_preview_rgba8()
                    .expect("embedded PNG should decode cleanly")
                    .expect("preview_png_base64 present");
                assert!(decoded.0 >= 128 && decoded.1 >= 128);
                assert_eq!(decoded.2.len(), (decoded.0 * decoded.1 * 4) as usize);
            }

            if p.id == "cremonese_bowed_cello" {
                saw_cello = true;
                assert_eq!(p.instrument_kind, InstrumentKind::BowedString);
                let bowed = p.bowed.as_ref().expect("cello bowed block");
                let (_, _, regime) = bowed.schelleng_wedge();
                assert_eq!(regime, "Helmholtz");
                let ir = p.effective_body_ir().expect("cello 3D body_ir");
                let taps48 = ir.resampled_to(48_000.0, MAX_BODY_IR_TAPS).unwrap();
                assert_eq!(taps48.len(), 4096);
                let taps44 = ir.resampled_to(44_100.0, MAX_BODY_IR_TAPS).unwrap();
                assert!((taps44.len() as isize - 3763).abs() <= 2);
                let taps96 = ir.resampled_to(96_000.0, MAX_BODY_IR_TAPS).unwrap();
                assert_eq!(taps96.len(), 8192);
            }
            if p.id == "soundbox_bronze_lyre" {
                let ir = p.effective_body_ir().expect("lyre 3D body_ir");
                assert_eq!(ir.decode_samples().unwrap().len(), 4096);
                saw_lyre_ir = true;
            }
            if p.id == "whoopee_flatulophone" {
                saw_whoopee = true;
                let w = p.wind.as_ref().expect("whoopee wind block");
                assert!(w.default_embouchure_hz < 80.0);
                assert!(w.resonant_modes_hz[0] > 400.0);
            }

            let json = p.to_pretty_json().expect("serialize preset");
            let roundtrip = MeshAcousticPreset::from_json_str(&json).expect("roundtrip parse");
            assert_eq!(roundtrip.name, p.name);
            assert_eq!(roundtrip.instrument_kind, p.instrument_kind);
            let _patch48 = roundtrip.to_active_dsp_patch_for_rate(48_000.0);
            let _patch44 = roundtrip.to_active_dsp_patch_for_rate(44_100.0);
        }

        assert!(saw_cello && saw_whoopee && saw_lyre_ir);
    }

    #[test]
    fn camel_case_mesh_web_export_aliases_and_bowed_preset_parse_cleanly() {
        let ir = BodyIrPayload::encode_from_f32(&[0.25_f32; 64], 48_000, 1.15, "test_ir");
        let b64 = ir.f32_base64.unwrap();
        let web_json = format!(
            r#"{{
                "name": "Web Exported Bowed Viol",
                "previewPngBase64": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                "instrumentKind": "BowedString",
                "bowed": {{
                    "material": "gut",
                    "openFundamentalHz": 196.0,
                    "waveImpedanceZ0": 0.34,
                    "bowVelocityMps": 0.28,
                    "bowForceN": 0.85,
                    "bowBeta": 0.10
                }},
                "bodyIr": {{
                    "sampleRate": 48000,
                    "radiationGain": 1.22,
                    "bodyIrSig": "viol_ir_v1",
                    "bodyIrF32Base64": "{b64}"
                }}
            }}"#
        );
        let parsed = MeshAcousticPreset::from_json_str(&web_json).expect("camelCase bowed export");
        assert_eq!(parsed.instrument_kind, InstrumentKind::BowedString);
        let taps = parsed
            .effective_body_ir()
            .expect("bodyIr present")
            .decode_samples()
            .unwrap();
        assert_eq!(taps.len(), 64);
        assert!((taps[0] - 0.25).abs() < 1e-6);
    }
}
