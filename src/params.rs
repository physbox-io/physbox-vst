//! `nih_plug` parameters (`MeshPluginParams`), persistent `.meshvst` DAW state,
//! host sample-rate-aware 3D Body IR patch conversion, lock-free DSP <-> GUI telemetry
//! atomics, and GUI/QWERTY audition mini-keyboard queue.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;

use nih_plug::params::persist::PersistentField;
use nih_plug::prelude::*;
use nih_plug_egui::EguiState;
use parking_lot::RwLock;

use crate::dsp::{ActiveDspPatch, DspMacroParams, DspTelemetry, FxRackParams, SequencerConfig};
use crate::preset::{factory_presets, ArticulationMode, LayerPreset, MeshAcousticPreset};

const AUDITION_RING_CAP: usize = 64;

/// Keyswitch base octave selector (Scientific pitch C4 = 60: C0 = 12, C1 = 24, C2 = 36).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Enum)]
pub enum KeyswitchOctave {
    #[name = "Off"]
    Off,
    #[name = "C0 (12)"]
    CMinus1,
    #[name = "C1 (24)"]
    C0,
    #[name = "C2 (36)"]
    C1,
}

impl KeyswitchOctave {
    /// Returns the MIDI semitone offset relative to base C1 (24), or `None` when disabled.
    #[inline]
    pub fn semitone_offset(self) -> Option<i16> {
        match self {
            Self::Off => None,
            Self::CMinus1 => Some(-12),
            Self::C0 => Some(0),
            Self::C1 => Some(12),
        }
    }

    pub fn base_note(self) -> Option<u8> {
        match self {
            Self::Off => None,
            Self::CMinus1 => Some(12),
            Self::C0 => Some(24),
            Self::C1 => Some(36),
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::CMinus1 => "C0",
            Self::C0 => "C1",
            Self::C1 => "C2",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::CMinus1,
            2 => Self::C0,
            3 => Self::C1,
            _ => Self::C0,
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::CMinus1 => 1,
            Self::C0 => 2,
            Self::C1 => 3,
        }
    }
}

/// Event sent lock-free from the on-screen GUI / QWERTY audition keyboard to `Plugin::process()`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AuditionEvent {
    NoteOn { note: u8, velocity: f32 },
    NoteOff { note: u8 },
    AllNotesOff,
    SetArticulation { mode: u8 },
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

    pub fn push_set_articulation(&self, mode: ArticulationMode) -> bool {
        let packed = (4_u32 << 16) | ((mode.to_u8() as u32) << 8);
        self.push_raw(packed)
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
            4 => Some(AuditionEvent::SetArticulation { mode: note }),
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
    /// Bounded retirement ring keeping recently replaced patches' `Arc<BodyIrPatch>` alive off
    /// the audio thread so `DspEngine::set_patch()` never deallocates on the audio thread even
    /// during rapid GUI slider drags.
    pub retired_patches: RwLock<VecDeque<ActiveDspPatch>>,
    pub preset_json_raw: RwLock<String>,
    pub preset_source: RwLock<String>,
    pub last_preset_error: RwLock<Option<String>>,
    pub preset_revision: AtomicU64,
    /// Bumped ONLY on full preset loads (`set_preset`), signaling the editor/host to reinitialize
    /// macro knobs (`Bow Force`, `Embouchure`, `Damping`, `Vibrato`, `Attack`, `Release`, `Reverb`)
    /// to the newly loaded preset's defaults.
    pub macro_reset_rev: AtomicU64,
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
    pub active_articulation: AtomicU8,
    pub comp_gr_db_bits: AtomicU32,

    // Global FX rack state + FX LOCK toggle (read non-blocking on audio thread!)
    pub fx_params: RwLock<FxRackParams>,
    pub fx_lock: AtomicBool,

    // 16-step 303/ReBirth groove sequencer state (read non-blocking on audio thread!)
    pub sequencer: RwLock<SequencerConfig>,
    pub sequencer_revision: AtomicU64,
    pub sequencer_playhead: AtomicI8,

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
        let default_art = patch.default_articulation.to_u8();
        let default_seq = patch.performance.default_sequencer.clone();
        let raw_json = initial.to_pretty_json().unwrap_or_default();
        let source = format!("Factory: {}", initial.name);
        Self {
            current_preset: RwLock::new(Arc::new(initial)),
            active_patch: RwLock::new(patch),
            retired_patches: RwLock::new(VecDeque::with_capacity(16)),
            preset_json_raw: RwLock::new(raw_json),
            preset_source: RwLock::new(source),
            last_preset_error: RwLock::new(None),
            preset_revision: AtomicU64::new(1),
            macro_reset_rev: AtomicU64::new(1),
            host_sample_rate_bits: AtomicU32::new(default_sr.to_bits()),
            active_notes_lo: AtomicU64::new(0),
            active_notes_hi: AtomicU64::new(0),
            active_voice_count: AtomicU32::new(0),
            last_note: AtomicU32::new(u32::MAX),
            last_velocity_bits: AtomicU32::new(0.0_f32.to_bits()),
            breath_kpa_bits: AtomicU32::new(0.0_f32.to_bits()),
            peak_l_bits: AtomicU32::new(0.0_f32.to_bits()),
            peak_r_bits: AtomicU32::new(0.0_f32.to_bits()),
            active_articulation: AtomicU8::new(default_art),
            comp_gr_db_bits: AtomicU32::new(0.0_f32.to_bits()),
            fx_params: RwLock::new(FxRackParams::default()),
            fx_lock: AtomicBool::new(false),
            sequencer: RwLock::new(default_seq),
            sequencer_revision: AtomicU64::new(1),
            sequencer_playhead: AtomicI8::new(-1),
            audition_queue: AuditionQueue::new(),
        }
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.preset_revision.load(Ordering::Acquire)
    }

    #[inline]
    pub fn macro_reset_rev(&self) -> u64 {
        self.macro_reset_rev.load(Ordering::Acquire)
    }

    #[inline]
    pub fn host_sample_rate(&self) -> f32 {
        f32::from_bits(self.host_sample_rate_bits.load(Ordering::Acquire)).clamp(8_000.0, 192_000.0)
    }

    fn retire_patch(&self, old: ActiveDspPatch) {
        let mut ring = self.retired_patches.write();
        if ring.len() >= 16 {
            ring.pop_front();
        }
        ring.push_back(old);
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
            let old = std::mem::replace(&mut *self.active_patch.write(), rebuilt);
            self.retire_patch(old);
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
        let next_fx = preset.effective_fx_defaults();
        let arc_preset = Arc::new(preset);

        self.active_articulation
            .store(next_patch.default_articulation.to_u8(), Ordering::Relaxed);
        if !self.is_fx_locked() {
            *self.fx_params.write() = next_fx;
        }
        let has_preset_seq = arc_preset
            .performance
            .as_ref()
            .and_then(|p| p.sequencer.as_ref())
            .is_some();
        if has_preset_seq {
            *self.sequencer.write() = next_patch.performance.default_sequencer.clone();
            self.sequencer_revision.fetch_add(1, Ordering::AcqRel);
        }

        let old = std::mem::replace(&mut *self.active_patch.write(), next_patch);
        self.retire_patch(old);
        *self.current_preset.write() = arc_preset;
        *self.preset_json_raw.write() = raw_json;
        *self.preset_source.write() = label;
        *self.last_preset_error.write() = None;

        self.macro_reset_rev.fetch_add(1, Ordering::AcqRel);
        self.preset_revision.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Mutates the currently loaded `MeshAcousticPreset` in place (e.g. from Lab physics
    /// controls or draggable acoustic graph curves), rebuilds the active DSP patch off the audio
    /// thread, and bumps `preset_revision` so both the synth engine and UI plots update live.
    pub fn mutate_preset(&self, mutator: impl FnOnce(&mut MeshAcousticPreset)) -> u64 {
        let mut edited = (*self.preset()).clone();
        let prev_kind = edited.instrument_kind;
        mutator(&mut edited);
        let kind_changed = prev_kind != edited.instrument_kind;
        let sr = self.host_sample_rate();
        let next_patch = edited.to_active_dsp_patch_for_rate(sr);
        let raw_json = edited.to_pretty_json().unwrap_or_default();
        let arc_preset = Arc::new(edited);

        if kind_changed {
            self.active_articulation
                .store(next_patch.default_articulation.to_u8(), Ordering::Relaxed);
        }

        let old = std::mem::replace(&mut *self.active_patch.write(), next_patch);
        self.retire_patch(old);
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
        self.active_articulation
            .store(tel.active_articulation.to_u8(), Ordering::Relaxed);
        self.comp_gr_db_bits
            .store(tel.comp_gr_db.to_bits(), Ordering::Relaxed);
        self.sequencer_playhead
            .store(tel.sequencer_playhead, Ordering::Relaxed);
    }

    #[inline]
    pub fn sequencer_revision(&self) -> u64 {
        self.sequencer_revision.load(Ordering::Acquire)
    }

    #[inline]
    pub fn sequencer_playhead(&self) -> i8 {
        self.sequencer_playhead.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn sequencer_config(&self) -> SequencerConfig {
        self.sequencer.read().clone()
    }

    #[inline]
    pub fn mutate_sequencer(&self, f: impl FnOnce(&mut SequencerConfig)) {
        {
            let mut guard = self.sequencer.write();
            f(&mut guard);
            guard.clamp_in_place();
        }
        self.sequencer_revision.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    pub fn comp_gr_db(&self) -> f32 {
        f32::from_bits(self.comp_gr_db_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn fx_snapshot_nonblocking(&self) -> FxRackParams {
        self.fx_params
            .try_read()
            .map(|g| *g)
            .unwrap_or_default()
    }

    #[inline]
    pub fn fx_params(&self) -> FxRackParams {
        *self.fx_params.read()
    }

    #[inline]
    pub fn mutate_fx(&self, f: impl FnOnce(&mut FxRackParams)) {
        let mut guard = self.fx_params.write();
        f(&mut guard);
    }

    #[inline]
    pub fn is_fx_locked(&self) -> bool {
        self.fx_lock.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_fx_locked(&self, locked: bool) {
        self.fx_lock.store(locked, Ordering::Relaxed);
    }

    #[inline]
    pub fn active_articulation(&self) -> ArticulationMode {
        ArticulationMode::from_u8(self.active_articulation.load(Ordering::Relaxed))
    }

    /// Loads any preset into Layer 2 (`layer_idx == 1`) or Layer 3 (`layer_idx == 2`),
    /// or replaces Layer 1 (`layer_idx == 0`) while keeping existing extra layers intact!
    pub fn load_preset_into_layer(&self, layer_idx: usize, source: &MeshAcousticPreset) -> u64 {
        self.mutate_preset(|cur| {
            if layer_idx == 0 {
                let extra = cur.extra_layers.clone();
                let mut next = source.clone();
                next.extra_layers = extra;
                *cur = next;
            } else if layer_idx <= 2 {
                let slot = layer_idx - 1;
                while cur.extra_layers.len() <= slot {
                    let mut blank = LayerPreset::from_preset(source, 0.65, 0.0, 0);
                    blank.enabled = false;
                    cur.extra_layers.push(blank);
                }
                let pan = if layer_idx == 1 { -0.18 } else { 0.22 };
                let vol = if layer_idx == 1 { 0.62 } else { 0.45 };
                cur.extra_layers[slot] = LayerPreset::from_preset(source, vol, pan, 0);
            }
        })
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

    #[id = "vibrato_rate_hz"]
    pub vibrato_rate_hz: FloatParam,

    #[id = "reverb_mix"]
    pub reverb_mix: FloatParam,

    #[id = "attack_ms"]
    pub attack_ms: FloatParam,

    #[id = "release_ms"]
    pub release_ms: FloatParam,

    #[id = "key_noise"]
    pub key_noise: BoolParam,

    #[id = "keyswitch_octave"]
    pub keyswitch_octave: EnumParam<KeyswitchOctave>,

    #[id = "layer_1_vol"]
    pub layer_1_vol: FloatParam,

    #[id = "layer_2_vol"]
    pub layer_2_vol: FloatParam,

    #[id = "layer_3_vol"]
    pub layer_3_vol: FloatParam,

    /// Standalone-host normalized overrides (NaN bits = unset). Not a DAW parameter.
    host_norm: [AtomicU32; 12],
    /// Standalone-host override for `key_noise` (`0 = unset, 1 = false, 2 = true`).
    host_key_noise: AtomicU8,
    /// Standalone-host override for `keyswitch_octave` (`0 = unset, 1..=4 = variant + 1`).
    host_keyswitch_octave: AtomicU8,
}

impl MeshPluginParams {
    pub fn new(shared: Arc<SharedPluginState>, editor_state: Arc<EguiState>) -> Self {
        Self {
            editor_state,
            preset_json: PersistedPresetField::new(shared),
            host_norm: std::array::from_fn(|_| AtomicU32::new(f32::NAN.to_bits())),
            host_key_noise: AtomicU8::new(0),
            host_keyswitch_octave: AtomicU8::new(0),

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

            vibrato_rate_hz: FloatParam::new(
                "Vibrato Rate",
                5.5,
                FloatRange::Skewed {
                    min: 0.5,
                    max: 14.0,
                    factor: FloatRange::skew_factor(-0.6),
                },
            )
            .with_smoother(SmoothingStyle::Linear(20.0))
            .with_step_size(0.1)
            .with_unit(" Hz"),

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

            keyswitch_octave: EnumParam::new("Keyswitch Octave", KeyswitchOctave::C0),

            layer_1_vol: FloatParam::new(
                "Layer 1 Volume",
                1.0,
                FloatRange::Linear { min: 0.0, max: 2.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0))
            .with_unit(" %")
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),

            layer_2_vol: FloatParam::new(
                "Layer 2 Volume",
                1.0,
                FloatRange::Linear { min: 0.0, max: 2.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0))
            .with_unit(" %")
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),

            layer_3_vol: FloatParam::new(
                "Layer 3 Volume",
                1.0,
                FloatRange::Linear { min: 0.0, max: 2.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0))
            .with_unit(" %")
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),
        }
    }

    fn float_params(&self) -> [&FloatParam; 12] {
        [
            &self.master_gain,
            &self.breath_drive,
            &self.embouchure_brightness,
            &self.bell_damping,
            &self.vibrato_depth,
            &self.reverb_mix,
            &self.attack_ms,
            &self.release_ms,
            &self.vibrato_rate_hz,
            &self.layer_1_vol,
            &self.layer_2_vol,
            &self.layer_3_vol,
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
        if self.keyswitch_octave.as_ptr() == ptr {
            let oct = self.keyswitch_octave.preview_plain(normalized.clamp(0.0, 1.0));
            self.host_keyswitch_octave
                .store(oct.to_u8() + 1, Ordering::Relaxed);
            return true;
        }
        false
    }

    pub fn host_set_key_noise(&self, on: bool) {
        self.host_key_noise
            .store(if on { 2 } else { 1 }, Ordering::Relaxed);
    }

    pub fn host_set_keyswitch_octave(&self, oct: KeyswitchOctave) {
        self.host_keyswitch_octave
            .store(oct.to_u8() + 1, Ordering::Relaxed);
    }

    #[inline]
    pub fn current_keyswitch_octave(&self) -> KeyswitchOctave {
        let raw = self.host_keyswitch_octave.load(Ordering::Relaxed);
        if raw >= 1 {
            KeyswitchOctave::from_u8(raw - 1)
        } else {
            self.keyswitch_octave.value()
        }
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
            vibrato_rate_hz: self.vibrato_rate_hz.smoothed.next(),
            reverb_mix: self.reverb_mix.smoothed.next(),
            attack_sec: self.attack_ms.smoothed.next() * 0.001,
            release_sec: self.release_ms.smoothed.next() * 0.001,
            pitch_bend_range_semitones: 2.0,
            key_noise: self.current_key_noise(),
            keyswitch_offset: self.current_keyswitch_octave().semitone_offset(),
            layer_vols: [
                self.layer_1_vol.smoothed.next(),
                self.layer_2_vol.smoothed.next(),
                self.layer_3_vol.smoothed.next(),
            ],
            fx: self.preset_json.shared.fx_snapshot_nonblocking(),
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
            vibrato_rate_hz: self.current_plain(8),
            reverb_mix: self.current_plain(5),
            attack_sec: self.current_plain(6) * 0.001,
            release_sec: self.current_plain(7) * 0.001,
            pitch_bend_range_semitones: 2.0,
            key_noise: self.current_key_noise(),
            keyswitch_offset: self.current_keyswitch_octave().semitone_offset(),
            layer_vols: [
                self.current_plain(9),
                self.current_plain(10),
                self.current_plain(11),
            ],
            fx: self.preset_json.shared.fx_snapshot_nonblocking(),
        }
    }
}
