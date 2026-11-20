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

pub const PRESET_SCHEMA_VERSION: u32 = 2;
pub const DEFAULT_BODY_IR_SAMPLE_RATE: u32 = 48_000;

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
        Self {
            sample_rate: sample_rate.max(8_000),
            radiation_gain: if radiation_gain.is_finite() {
                radiation_gain.clamp(0.1, 4.0)
            } else {
                1.0
            },
            signature: signature.into(),
            f32_base64: Some(base64::engine::general_purpose::STANDARD.encode(&bytes)),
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

    /// Resamples the decoded 3D Body IR to `target_sample_rate` (off-audio-thread!), scaling
    /// amplitude by `src_sr / target_sr` when `target_sample_rate != sample_rate` so discrete
    /// FIR convolution preserves exact `|H(f)|` across 44.1 / 48 / 96 kHz, while leaving 48 kHz
    /// taps bit-exact (`1.0x`).
    pub fn resampled_to(&self, target_sample_rate: f32, max_taps: usize) -> Result<Vec<f32>, String> {
        let raw = self.decode_samples()?;
        let cap = max_taps.clamp(64, MAX_BODY_IR_TAPS);
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        let src_sr = (self.sample_rate.max(8_000)) as f32;
        let dst_sr = target_sample_rate.clamp(8_000.0, 192_000.0);
        if (dst_sr - src_sr).abs() < 1.0 {
            return Ok(raw.into_iter().take(cap).collect());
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
            // Catmull-Rom 4-point cubic interpolation for clean HF preservation at 44.1 / 96 kHz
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
        Ok(out)
    }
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

    /// Converts this preset into a fixed-capacity, zero-allocation `ActiveDspPatch`, resampling any
    /// 3D Vibro-Acoustic `body_ir` cleanly off-audio-thread to `host_sample_rate`!
    pub fn to_active_dsp_patch_for_rate(&self, host_sample_rate: f32) -> ActiveDspPatch {
        let sr = host_sample_rate.clamp(8_000.0, 192_000.0);
        let base_patch = match self.instrument_kind {
            InstrumentKind::WindBore => {
                let Some(w) = &self.wind else {
                    return ActiveDspPatch::clarinet();
                };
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
                ActiveDspPatch::from_wind_params(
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
                .with_wind_embouchure(w.default_embouchure_hz)
            }
            InstrumentKind::BowedString => {
                let Some(b) = &self.bowed else {
                    return ActiveDspPatch::from_bowed_patch(BowedStringPatch::default());
                };
                let sb = b.soundbox.as_ref();
                let bowed_patch = BowedStringPatch {
                    open_fundamental_hz: b.open_fundamental_hz.clamp(20.0, 2000.0),
                    scale_length_m: b.length_m.clamp(0.12, 1.50),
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
                };
                ActiveDspPatch::from_bowed_patch(bowed_patch)
            }
            InstrumentKind::ModalPercussion | InstrumentKind::PluckedString => {
                let is_pluck = self.instrument_kind == InstrumentKind::PluckedString
                    || self.modal.as_ref().is_some_and(|m| m.is_pluck);
                if let Some(m) = &self.modal {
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
                } else if let Some(s) = &self.string {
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
                }
            }
        };

        if let Some(ir) = self.effective_body_ir() {
            if let Ok(resampled) = ir.resampled_to(sr, MAX_BODY_IR_TAPS) {
                if !resampled.is_empty() {
                    return base_patch.with_body_ir(
                        &resampled,
                        sr,
                        ir.radiation_gain,
                        ir.signature_hash(),
                    );
                }
            }
        }
        base_patch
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
];

/// Returns all 8 built-in Mesh v2 factory presets (each with embedded 3D simulation PNG & physical acoustic profile).
pub fn factory_presets() -> &'static [MeshAcousticPreset] {
    static PRESETS: OnceLock<Vec<MeshAcousticPreset>> = OnceLock::new();
    PRESETS.get_or_init(|| {
        FACTORY_PRESET_JSONS
            .iter()
            .map(|(name, raw)| {
                MeshAcousticPreset::from_json_str(raw)
                    .unwrap_or_else(|e| panic!("Invalid built-in preset {name}: {e}"))
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eight_factory_presets_parse_decode_pngs_and_body_irs() {
        let presets = factory_presets();
        assert_eq!(presets.len(), 8);

        let mut saw_cello = false;
        let mut saw_whoopee = false;
        let mut saw_lyre_ir = false;

        for p in presets {
            p.validate().expect("factory preset should validate");
            let decoded = p
                .decode_preview_rgba8()
                .expect("embedded PNG should decode cleanly")
                .expect("factory preset must include preview_png_base64");
            assert_eq!(decoded.0, 384);
            assert_eq!(decoded.1, 224);
            assert_eq!(decoded.2.len(), (384 * 224 * 4) as usize);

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
