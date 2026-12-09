//! `nih_plug` parameters (`MeshPluginParams`), persistent `.meshvst` DAW state,
//! host sample-rate-aware 3D Body IR patch conversion, lock-free DSP <-> GUI telemetry
//! atomics, and GUI/QWERTY audition mini-keyboard queue.

use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;

use nih_plug::params::persist::PersistentField;
use nih_plug::prelude::*;
use nih_plug_egui::EguiState;
use parking_lot::RwLock;

use crate::dsp::{ActiveDspPatch, DspMacroParams, DspTelemetry};
use crate::preset::{factory_presets, MeshAcousticPreset};

const AUDITION_RING_CAP: usize = 64;

/// Event sent lock-free from the on-screen GUI / QWERTY audition keyboard to `Plugin::process()`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AuditionEvent {
    NoteOn { note: u8, velocity: f32 },
    NoteOff { note: u8 },
    AllNotesOff,
}

/// Lock-free single-producer (GUI) / single-consumer (audio thread) ring buffer for MIDI auditioning.
pub struct AuditionQueue {
    buf: [AtomicU32; AUDITION_RING_CAP],
    write_idx: AtomicUsize,
    read_idx: AtomicUsize,
}

impl Default for AuditionQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl AuditionQueue {
    pub fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| AtomicU32::new(0)),
            write_idx: AtomicUsize::new(0),
            read_idx: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn push_raw(&self, packed: u32) -> bool {
        let w = self.write_idx.load(Ordering::Relaxed);
        let r = self.read_idx.load(Ordering::Acquire);
        if w.wrapping_sub(r) >= AUDITION_RING_CAP {
            return false;
        }
        self.buf[w % AUDITION_RING_CAP].store(packed, Ordering::Relaxed);
        self.write_idx.store(w.wrapping_add(1), Ordering::Release);
        true
    }

    pub fn push_note_on(&self, note: u8, velocity: f32) -> bool {
        let vel_u7 = (velocity.clamp(0.01, 1.0) * 127.0).round() as u32;
        let packed = (1_u32 << 16) | (((note.min(127)) as u32) << 8) | vel_u7.clamp(1, 127);
        self.push_raw(packed)
    }

    pub fn push_note_off(&self, note: u8) -> bool {
        let packed = (2_u32 << 16) | (((note.min(127)) as u32) << 8);
        self.push_raw(packed)
    }

    pub fn push_all_notes_off(&self) -> bool {
        self.push_raw(3_u32 << 16)
    }

    #[inline]
    pub fn pop(&self) -> Option<AuditionEvent> {
        let r = self.read_idx.load(Ordering::Relaxed);
        let w = self.write_idx.load(Ordering::Acquire);
        if r == w {
            return None;
        }
        let packed = self.buf[r % AUDITION_RING_CAP].load(Ordering::Relaxed);
        self.read_idx.store(r.wrapping_add(1), Ordering::Release);
        let kind = (packed >> 16) & 0xFF;
        let note = ((packed >> 8) & 0x7F) as u8;
        let vel_u7 = (packed & 0x7F) as f32;
        match kind {
            1 => Some(AuditionEvent::NoteOn {
                note,
                velocity: (vel_u7 / 127.0).clamp(0.01, 1.0),
            }),
            2 => Some(AuditionEvent::NoteOff { note }),
            3 => Some(AuditionEvent::AllNotesOff),
            _ => None,
        }
    }
}

/// Shared state across the Plugin, DAW state persistence, and `nih_plug_egui` Editor.
pub struct SharedPluginState {
    pub current_preset: RwLock<Arc<MeshAcousticPreset>>,
    /// Pre-converted zero-allocation DSP patch (with `body_ir` resampled to `host_sample_rate`)
    /// so `Plugin::process()` never allocates on preset swap!
    pub active_patch: RwLock<ActiveDspPatch>,
    pub preset_json_raw: RwLock<String>,
    pub preset_source: RwLock<String>,
    pub last_preset_error: RwLock<Option<String>>,
    pub preset_revision: AtomicU64,
    pub host_sample_rate_bits: AtomicU32,

    // Lock-free DSP -> GUI telemetry atomics
    pub active_notes_lo: AtomicU64,
    pub active_notes_hi: AtomicU64,
    pub active_voice_count: AtomicU32,
    pub last_note: AtomicU32,
    pub last_velocity_bits: AtomicU32,
    pub breath_kpa_bits: AtomicU32,
    pub peak_l_bits: AtomicU32,
    pub peak_r_bits: AtomicU32,

    // Lock-free GUI / QWERTY -> DSP audition mini-keyboard queue
    pub audition_queue: AuditionQueue,
}

impl Default for SharedPluginState {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedPluginState {
    pub fn new() -> Self {
        let default_sr = 48_000.0_f32;
        let initial = factory_presets().first().cloned().unwrap_or_default();
        let patch = initial.to_active_dsp_patch_for_rate(default_sr);
        let raw_json = initial.to_pretty_json().unwrap_or_default();
        let source = format!("Factory: {}", initial.name);
        Self {
            current_preset: RwLock::new(Arc::new(initial)),
            active_patch: RwLock::new(patch),
            preset_json_raw: RwLock::new(raw_json),
            preset_source: RwLock::new(source),
            last_preset_error: RwLock::new(None),
            preset_revision: AtomicU64::new(1),
            host_sample_rate_bits: AtomicU32::new(default_sr.to_bits()),
            active_notes_lo: AtomicU64::new(0),
            active_notes_hi: AtomicU64::new(0),
            active_voice_count: AtomicU32::new(0),
            last_note: AtomicU32::new(u32::MAX),
            last_velocity_bits: AtomicU32::new(0.0_f32.to_bits()),
            breath_kpa_bits: AtomicU32::new(0.0_f32.to_bits()),
            peak_l_bits: AtomicU32::new(0.0_f32.to_bits()),
            peak_r_bits: AtomicU32::new(0.0_f32.to_bits()),
            audition_queue: AuditionQueue::new(),
        }
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.preset_revision.load(Ordering::Acquire)
    }

    #[inline]
    pub fn host_sample_rate(&self) -> f32 {
        f32::from_bits(self.host_sample_rate_bits.load(Ordering::Acquire)).clamp(8_000.0, 192_000.0)
    }

    /// Updates host sample rate from `Plugin::initialize()` (off-audio-thread) and re-resamples
    /// any active 3D Vibro-Acoustic `body_ir` cleanly for the new host rate.
    pub fn set_host_sample_rate(&self, sample_rate: f32) {
        let sr = sample_rate.clamp(8_000.0, 192_000.0);
        let prev = self.host_sample_rate();
        self.host_sample_rate_bits
            .store(sr.to_bits(), Ordering::Release);
        if (sr - prev).abs() > 0.5 {
            let current = self.preset();
            let rebuilt = current.to_active_dsp_patch_for_rate(sr);
            *self.active_patch.write() = rebuilt;
            self.preset_revision.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub fn preset(&self) -> Arc<MeshAcousticPreset> {
        self.current_preset.read().clone()
    }

    pub fn source_label(&self) -> String {
        self.preset_source.read().clone()
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_preset_error.read().clone()
    }

    pub fn set_error(&self, err: Option<String>) {
        *self.last_preset_error.write() = err;
    }

    /// Installs a new `MeshAcousticPreset`, precomputes its resampled `ActiveDspPatch`,
    /// updates DAW-persisted JSON, and bumps `preset_revision` so both GUI cache and DSP update in O(1).
    pub fn set_preset(&self, preset: MeshAcousticPreset, source_label: Option<String>) -> u64 {
        let sr = self.host_sample_rate();
        let next_patch = preset.to_active_dsp_patch_for_rate(sr);
        let raw_json = preset.to_pretty_json().unwrap_or_default();
        let label = source_label.unwrap_or_else(|| preset.name.clone());
        let arc_preset = Arc::new(preset);

        *self.active_patch.write() = next_patch;
        *self.current_preset.write() = arc_preset;
        *self.preset_json_raw.write() = raw_json;
        *self.preset_source.write() = label;
        *self.last_preset_error.write() = None;

        self.preset_revision.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Mutates the currently loaded `MeshAcousticPreset` in place (e.g. from Lab physics
    /// controls or draggable acoustic graph curves), rebuilds the active DSP patch off the audio
    /// thread, and bumps `preset_revision` so both the synth engine and UI plots update live.
    pub fn mutate_preset(&self, mutator: impl FnOnce(&mut MeshAcousticPreset)) -> u64 {
        let mut edited = (*self.preset()).clone();
        mutator(&mut edited);
        let sr = self.host_sample_rate();
        let next_patch = edited.to_active_dsp_patch_for_rate(sr);
        let raw_json = edited.to_pretty_json().unwrap_or_default();
        let arc_preset = Arc::new(edited);

        *self.active_patch.write() = next_patch;
        *self.current_preset.write() = arc_preset;
        *self.preset_json_raw.write() = raw_json;
        *self.last_preset_error.write() = None;

        self.preset_revision.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn select_factory_preset(&self, index: usize) -> Option<Arc<MeshAcousticPreset>> {
        let preset = factory_presets().get(index)?.clone();
        let label = format!("Factory: {}", preset.name);
        self.set_preset(preset, Some(label));
        Some(self.preset())
    }

    pub fn load_preset_from_json(
        &self,
        json: &str,
        source_label: Option<String>,
    ) -> Result<Arc<MeshAcousticPreset>, String> {
        match MeshAcousticPreset::from_json_str(json) {
            Ok(preset) => {
                self.set_preset(preset, source_label);
                Ok(self.preset())
            }
            Err(e) => {
                self.set_error(Some(e.clone()));
                Err(e)
            }
        }
    }

    pub fn load_preset_from_path(&self, path: &Path) -> Result<Arc<MeshAcousticPreset>, String> {
        match MeshAcousticPreset::from_file(path) {
            Ok(preset) => {
                let label = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                self.set_preset(preset, Some(label));
                Ok(self.preset())
            }
            Err(e) => {
                self.set_error(Some(e.clone()));
                Err(e)
            }
        }
    }

    /// Publishes DSP telemetry atomics from the audio thread (`Ordering::Relaxed`, zero locks!).
    #[inline]
    pub fn publish_telemetry(&self, tel: &DspTelemetry) {
        self.active_notes_lo
            .store(tel.active_notes_lo, Ordering::Relaxed);
        self.active_notes_hi
            .store(tel.active_notes_hi, Ordering::Relaxed);
        self.active_voice_count
            .store(tel.active_voice_count, Ordering::Relaxed);
        self.last_note.store(tel.last_note, Ordering::Relaxed);
        self.last_velocity_bits
            .store(tel.last_velocity.to_bits(), Ordering::Relaxed);
        self.breath_kpa_bits
            .store(tel.current_breath_kpa.to_bits(), Ordering::Relaxed);
        self.peak_l_bits
            .store(tel.peak_l.to_bits(), Ordering::Relaxed);
        self.peak_r_bits
            .store(tel.peak_r.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn active_notes_mask(&self) -> (u64, u64) {
        (
            self.active_notes_lo.load(Ordering::Relaxed),
            self.active_notes_hi.load(Ordering::Relaxed),
        )
    }

    #[inline]
    pub fn is_note_active(&self, note: u8) -> bool {
        if note < 64 {
            (self.active_notes_lo.load(Ordering::Relaxed) & (1_u64 << note)) != 0
        } else if note < 128 {
            (self.active_notes_hi.load(Ordering::Relaxed) & (1_u64 << (note - 64))) != 0
        } else {
            false
        }
    }

    #[inline]
    pub fn last_velocity(&self) -> f32 {
        f32::from_bits(self.last_velocity_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn breath_kpa(&self) -> f32 {
        f32::from_bits(self.breath_kpa_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn peak_levels(&self) -> (f32, f32) {
        (
            f32::from_bits(self.peak_l_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.peak_r_bits.load(Ordering::Relaxed)),
        )
    }
}

/// Custom `nih_plug` `PersistentField` so DAW project save/restore persists the full `.meshvst` JSON
/// (including embedded Mesh 3D simulation PNG + 3D Body IR!) and refreshes `SharedPluginState`.
pub struct PersistedPresetField {
    shared: Arc<SharedPluginState>,
}

impl PersistedPresetField {
    pub fn new(shared: Arc<SharedPluginState>) -> Self {
        Self { shared }
    }
}

impl<'a> PersistentField<'a, String> for PersistedPresetField {
    fn set(&self, new_value: String) {
        if new_value.trim().is_empty() {
            return;
        }
        let _ = self
            .shared
            .load_preset_from_json(&new_value, Some("DAW Session State".to_string()));
    }

    fn map<F, R>(&self, f: F) -> R
    where
        F: Fn(&String) -> R,
    {
        let guard = self.shared.preset_json_raw.read();
        f(&guard)
    }
}

#[derive(Params)]
pub struct MeshPluginParams {
    #[persist = "editor-state"]
    pub editor_state: Arc<EguiState>,

    #[persist = "preset_json"]
    pub preset_json: PersistedPresetField,

    #[id = "master_gain"]
    pub master_gain: FloatParam,

    #[id = "breath_drive"]
    pub breath_drive: FloatParam,

    #[id = "embouchure_brightness"]
    pub embouchure_brightness: FloatParam,

    #[id = "bell_damping"]
    pub bell_damping: FloatParam,

    #[id = "vibrato_depth"]
    pub vibrato_depth: FloatParam,

    #[id = "reverb_mix"]
    pub reverb_mix: FloatParam,

    #[id = "attack_ms"]
    pub attack_ms: FloatParam,

    #[id = "release_ms"]
    pub release_ms: FloatParam,

    #[id = "key_noise"]
    pub key_noise: BoolParam,

    /// Standalone-host normalized overrides (NaN bits = unset). Not a DAW parameter.
    host_norm: [AtomicU32; 8],
    /// Standalone-host override for `key_noise` (`0 = unset, 1 = false, 2 = true`).
    host_key_noise: AtomicU8,
}

impl MeshPluginParams {
    pub fn new(shared: Arc<SharedPluginState>, editor_state: Arc<EguiState>) -> Self {
        Self {
            editor_state,
            preset_json: PersistedPresetField::new(shared),
            host_norm: std::array::from_fn(|_| AtomicU32::new(f32::NAN.to_bits())),
            host_key_noise: AtomicU8::new(0),

            master_gain: FloatParam::new(
                "Master Gain",
                util::db_to_gain(-1.0),
                FloatRange::Skewed {
                    min: util::db_to_gain(-36.0),
                    max: util::db_to_gain(12.0),
                    factor: FloatRange::gain_skew_factor(-36.0, 12.0),
                },
            )
            .with_smoother(SmoothingStyle::Logarithmic(25.0))
            .with_unit(" dB")
            .with_value_to_string(formatters::v2s_f32_gain_to_db(1))
            .with_string_to_value(formatters::s2v_f32_gain_to_db()),

            breath_drive: FloatParam::new(
                "Breath / Drive",
                1.0,
                FloatRange::Linear { min: 0.2, max: 2.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0))
            .with_step_size(0.01)
            .with_unit("x"),

            embouchure_brightness: FloatParam::new(
                "Embouchure / Tone",
                0.0,
                FloatRange::Linear {
                    min: -1.0,
                    max: 1.0,
                },
            )
            .with_smoother(SmoothingStyle::Linear(15.0))
            .with_step_size(0.01),

            bell_damping: FloatParam::new(
                "Bell / Sustain",
                1.0,
                FloatRange::Skewed {
                    min: 0.25,
                    max: 2.5,
                    factor: FloatRange::skew_factor(-0.6),
                },
            )
            .with_smoother(SmoothingStyle::Linear(15.0))
            .with_step_size(0.01)
            .with_unit("x"),

            vibrato_depth: FloatParam::new(
                "Vibrato",
                0.20,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(20.0))
            .with_unit(" %")
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),

            reverb_mix: FloatParam::new(
                "Studio Room",
                0.14,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(20.0))
            .with_unit(" %")
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),

            attack_ms: FloatParam::new(
                "Attack",
                12.0,
                FloatRange::Skewed {
                    min: 1.0,
                    max: 500.0,
                    factor: FloatRange::skew_factor(-1.5),
                },
            )
            .with_smoother(SmoothingStyle::Linear(10.0))
            .with_step_size(0.5)
            .with_unit(" ms"),

            release_ms: FloatParam::new(
                "Release",
                350.0,
                FloatRange::Skewed {
                    min: 8.0,
                    max: 5000.0,
                    factor: FloatRange::skew_factor(-1.4),
                },
            )
            .with_smoother(SmoothingStyle::Linear(10.0))
            .with_step_size(1.0)
            .with_unit(" ms"),

            key_noise: BoolParam::new("Key / Mech Noise", false),
        }
    }

    fn float_params(&self) -> [&FloatParam; 8] {
        [
            &self.master_gain,
            &self.breath_drive,
            &self.embouchure_brightness,
            &self.bell_damping,
            &self.vibrato_depth,
            &self.reverb_mix,
            &self.attack_ms,
            &self.release_ms,
        ]
    }

    /// Standalone-host parameter write path. `nih_plug` keeps its param setters crate-private (the
    /// VST3/CLAP wrappers call them internally), so the standalone window stores the normalized
    /// value in `host_norm` and retargets the public smoother instead.
    pub fn host_set_normalized(&self, ptr: ParamPtr, normalized: f32, sample_rate: f32) -> bool {
        for (idx, p) in self.float_params().into_iter().enumerate() {
            if p.as_ptr() == ptr {
                let n = normalized.clamp(0.0, 1.0);
                self.host_norm[idx].store(n.to_bits(), Ordering::Relaxed);
                p.smoothed.set_target(sample_rate, p.preview_plain(n));
                return true;
            }
        }
        if self.key_noise.as_ptr() == ptr {
            let on = normalized >= 0.5;
            self.host_key_noise
                .store(if on { 2 } else { 1 }, Ordering::Relaxed);
            return true;
        }
        false
    }

    pub fn host_set_key_noise(&self, on: bool) {
        self.host_key_noise
            .store(if on { 2 } else { 1 }, Ordering::Relaxed);
    }

    #[inline]
    pub fn current_key_noise(&self) -> bool {
        match self.host_key_noise.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => self.key_noise.value(),
        }
    }

    /// Standalone-host value override for display (`None` in VST3/CLAP or before first edit).
    pub fn host_norm(&self, param: &FloatParam) -> Option<f32> {
        for (idx, p) in self.float_params().into_iter().enumerate() {
            if std::ptr::eq(p, param) {
                let v = f32::from_bits(self.host_norm[idx].load(Ordering::Relaxed));
                return (!v.is_nan()).then_some(v);
            }
        }
        None
    }

    #[inline]
    fn current_plain(&self, idx: usize) -> f32 {
        let p = self.float_params()[idx];
        let v = f32::from_bits(self.host_norm[idx].load(Ordering::Relaxed));
        if v.is_nan() {
            p.value()
        } else {
            p.preview_plain(v)
        }
    }

    /// Snaps every smoother to its current value (call once when a standalone audio stream starts).
    pub fn reset_smoothers(&self) {
        for (idx, p) in self.float_params().into_iter().enumerate() {
            p.smoothed.reset(self.current_plain(idx));
        }
    }

    /// Reads current smoothed macro parameter values into `DspMacroParams` (zero allocs).
    #[inline]
    pub fn snapshot_macros(&self) -> DspMacroParams {
        DspMacroParams {
            master_gain: self.master_gain.smoothed.next(),
            breath_drive: self.breath_drive.smoothed.next(),
            embouchure_brightness: self.embouchure_brightness.smoothed.next(),
            bell_damping_scale: self.bell_damping.smoothed.next(),
            vibrato_depth: self.vibrato_depth.smoothed.next(),
            reverb_mix: self.reverb_mix.smoothed.next(),
            attack_sec: self.attack_ms.smoothed.next() * 0.001,
            release_sec: self.release_ms.smoothed.next() * 0.001,
            pitch_bend_range_semitones: 2.0,
            key_noise: self.current_key_noise(),
        }
    }

    #[inline]
    pub fn unsmoothed_macros(&self) -> DspMacroParams {
        DspMacroParams {
            master_gain: self.current_plain(0),
            breath_drive: self.current_plain(1),
            embouchure_brightness: self.current_plain(2),
            bell_damping_scale: self.current_plain(3),
            vibrato_depth: self.current_plain(4),
            reverb_mix: self.current_plain(5),
            attack_sec: self.current_plain(6) * 0.001,
            release_sec: self.current_plain(7) * 0.001,
            pitch_bend_range_semitones: 2.0,
            key_noise: self.current_key_noise(),
        }
    }
}
