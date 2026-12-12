// ---------------------------------------------------------------------------
// Zero-Allocation Polyphonic MIDI Physical Acoustics v2 DSP Engine (`vst/src/dsp/mod.rs`)
// ---------------------------------------------------------------------------
//
// Unifies Mesh's four physical acoustic synthesis engines + shared 3D Vibro-Acoustic
// Body FIR Convolver under a sample-accurate, zero-allocation 16-voice polyphonic
// MIDI synthesizer:
//   - `WindBore` (`wind.rs`): 1D Conical Transfer-Matrix (TMM) input-impedance
//     bore harmonics `H_1..H_28`, Fletcher sub-resonant autonomous flap-valve +
//     Rosenberg mucosal saw-pulse & sweeping vowel-formant squelch, nonlinear
//     waveshaper, dual-stage 24 dB/oct Risset bell lowpass, and puff-gated noise.
//   - `BowedString` (`bowed.rs`): Helmholtz / Schelleng bow-force wedge (`flautando`,
//     `helmholtz`, `raucous`), 24 Cremer corner-rounded & bow-comb harmonics across
//     a 3-ribbon detuned ensemble + Schumacher stochastic rosin flyback jitter,
//     delayed vibrato bloom, rosin whisper, and Bessel `Q = 0.52` viscoelastic rolloff.
//   - `ModalPercussion` (`modal.rs`): Rayleigh–Ritz / Timoshenko variable-section
//     modal resonators with 12-basis Legendre spatial strike coordinate `strike_xi`,
//     two-body Hertzian `v_rel^-0.2` contact scaling, and dipole `radiation_scale`.
//   - `PluckedString` (`modal.rs`): Mersenne + Fletcher stiff-string dispersed
//     partial bank with pluck-position comb filtering and coupled 3D soundbox FIR.
//   - `BodyConvolver` (`convolver.rs`): Shared zero-latency stereo Uniform Partitioned
//     Overlap-Save (UPOLS) 3D FDTD / Kirchhoff shell-and-cavity FIR convolver with
//     click-free A/B preset crossfading.
//
// Zero-allocation guarantee (`nih_plug` `assert_process_allocs` clean!):
//   - All voice pools, 3D body convolver FDL partitions, and studio chamber reverb
//     delay lines are pre-allocated once in `DspEngine::new()`.
//   - `initialize`, `reset`, `set_patch`, `note_on`, `note_off`, `control_change`,
//     `set_pitch_bend`, and `process_block` perform ZERO heap allocations!
// ---------------------------------------------------------------------------

pub mod biquad;
pub mod bowed;
pub mod convolver;
pub mod coupled_drum;
pub mod fx;
pub mod gesture;
pub mod modal;
pub mod reverb;
pub mod rim_singing;
pub mod string_waveguide;
pub mod vk_plate;
pub mod wind;

pub use self::bowed::{BowedRegime, BowedStringPatch, MAX_BOWED_HARMONICS};
pub use self::convolver::{BodyConvolver, BodyIrPatch, MAX_BODY_IR_TAPS};
pub use self::coupled_drum::{CoupledDrumPatch, CoupledDrumVoice};
pub use self::fx::{DistortionMode, FxRackParams, GlobalFxRack, ShimmerInterval};
pub use self::gesture::{
    GestureEvent, GestureScheduler, GestureTrack, PerformancePatch, ScheduledTrigger, SeqStep,
    SeqSubdivision, SequencerConfig, MAX_GESTURES, MAX_GESTURE_EVENTS, SEQ_STEPS,
};
pub use self::string_waveguide::{
    BridgeModeSpec, SharedBridgeBus, StringCourseSpec, StringExcitationMode, StringWaveguidePatch,
    StringWaveguideVoice, MAX_BRIDGE_MODES, MAX_STRING_COURSES,
};
pub use self::vk_plate::{VkPlatePatch, VkPlateVoice, MAX_VK_MODES};
pub use self::rim_singing::{RimModeSpec, RimSingingPatch, RimSingingVoice, MAX_RIM_MODES, MAX_RIM_VOICES};

pub const MAX_VK_VOICES: usize = 8;
pub const MAX_DRUM_VOICES: usize = 4;

use self::biquad::OnePoleSmoother;
use self::bowed::{map_drive_to_bow_force, map_macro_to_bow_beta};
use self::modal::{ModalModeSpec, ModalPatch, ModalRegime, ModalSynthVoice, MAX_MODAL_PARTIALS};
use self::wind::{
    solve_conical_bore_tmm, BoreShape, ToneholeSpec, WindBorePatch, WindExciter, WindVoice,
    MAX_IMPEDANCE_BINS,
};

use std::sync::Arc;
use crate::preset::{ArticulationMode, KeyswitchEntry, MAX_KEYSWITCHES, MAX_LAYERS};

pub const MAX_POLYPHONY: usize = 36;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DspInstrumentKind {
    WindBore,
    BowedString,
    ModalPercussion,
    PluckedString,
}

/// Real-time-safe single sound layer stored inside `ActiveDspPatch` (zero `Vec`s!).
#[derive(Clone)]
pub struct ActiveLayerPatch {
    pub enabled: bool,
    pub muted: bool,
    pub solo: bool,
    pub volume: f32,
    pub pan: f32,
    pub transpose_semitones: i8,
    pub detune_cents: f32,
    pub key_low: u8,
    pub key_high: u8,
    pub vel_low: u8,
    pub vel_high: u8,
    pub drive: f32,
    pub brightness: f32,
    pub damping: f32,
    pub vibrato: f32,
    pub attack_sec: f32,
    pub release_sec: f32,
    pub articulation: ArticulationMode,
    pub kind: DspInstrumentKind,
    pub wind: WindBorePatch,
    pub bowed: BowedStringPatch,
    pub string_wg: StringWaveguidePatch,
    pub modal: ModalPatch,
    pub use_vk_plate: bool,
    pub vk_plate: VkPlatePatch,
    pub use_coupled_drum: bool,
    pub coupled_drum: CoupledDrumPatch,
    pub use_rim_singing: bool,
    pub rim_singing: RimSingingPatch,
    pub body_ir: Option<Arc<BodyIrPatch>>,
}

impl ActiveLayerPatch {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            muted: false,
            solo: false,
            volume: 1.0,
            pan: 0.0,
            transpose_semitones: 0,
            detune_cents: 0.0,
            key_low: 0,
            key_high: 127,
            vel_low: 0,
            vel_high: 127,
            drive: 1.0,
            brightness: 0.0,
            damping: 1.0,
            vibrato: 0.20,
            attack_sec: 0.012,
            release_sec: 0.14,
            articulation: ArticulationMode::PercMallet,
            kind: DspInstrumentKind::ModalPercussion,
            wind: WindBorePatch::default_clarinet(),
            bowed: BowedStringPatch::default_cremonese_cello(),
            string_wg: StringWaveguidePatch::default_cremonese_cello(),
            modal: ModalPatch::default_marimba(),
            use_vk_plate: false,
            vk_plate: VkPlatePatch::default_b20_crash_cymbal(),
            use_coupled_drum: false,
            coupled_drum: CoupledDrumPatch::default_concert_snare(),
            use_rim_singing: false,
            rim_singing: RimSingingPatch::default_crystal_bowl(),
            body_ir: None,
        }
    }

    pub fn from_single(
        kind: DspInstrumentKind,
        wind: WindBorePatch,
        bowed: BowedStringPatch,
        modal: ModalPatch,
        body_ir: Option<Arc<BodyIrPatch>>,
    ) -> Self {
        let mut string_wg = StringWaveguidePatch::default_cremonese_cello();
        string_wg.open_fundamental_hz = bowed.open_fundamental_hz;
        string_wg.scale_length_m = bowed.scale_length_m;
        string_wg.wave_impedance_z0 = bowed.wave_impedance_z0;
        string_wg.material_brightness = bowed.brightness;
        string_wg.default_bow_velocity_mps = bowed.default_bow_velocity_mps;
        string_wg.default_bow_force_n = bowed.default_bow_force_n;
        string_wg.bow_beta = bowed.bow_beta;
        string_wg.bow_ribbon_width_m = bowed.bow_ribbon_width_m;
        if kind == DspInstrumentKind::PluckedString {
            string_wg.bridge_mode_count = 0;
        }
        Self {
            enabled: true,
            muted: false,
            solo: false,
            volume: 1.0,
            pan: 0.0,
            transpose_semitones: 0,
            detune_cents: 0.0,
            key_low: 0,
            key_high: 127,
            vel_low: 0,
            vel_high: 127,
            drive: 1.0,
            brightness: 0.0,
            damping: 1.0,
            vibrato: 0.20,
            attack_sec: 0.012,
            release_sec: 0.14,
            articulation: match kind {
                DspInstrumentKind::WindBore => ArticulationMode::WindNormal,
                DspInstrumentKind::BowedString => ArticulationMode::Bow,
                DspInstrumentKind::PluckedString => ArticulationMode::Pluck,
                DspInstrumentKind::ModalPercussion => ArticulationMode::PercMallet,
            },
            kind,
            wind,
            bowed,
            string_wg,
            modal,
            use_vk_plate: false,
            vk_plate: VkPlatePatch::default_b20_crash_cymbal(),
            use_coupled_drum: false,
            coupled_drum: CoupledDrumPatch::default_concert_snare(),
            use_rim_singing: false,
            rim_singing: RimSingingPatch::default_crystal_bowl(),
            body_ir,
        }
    }

    #[inline]
    pub fn has_body_ir(&self) -> bool {
        self.body_ir.as_ref().is_some_and(|ir| ir.enabled)
    }

    #[inline]
    pub fn body_ir_radiation_gain(&self) -> Option<f32> {
        self.body_ir
            .as_ref()
            .filter(|ir| ir.enabled)
            .map(|ir| ir.radiation_gain)
    }
}

/// Real-time-safe active acoustic patch stored inside `DspEngine` (zero `Vec`s!).
#[derive(Clone)]
pub struct ActiveDspPatch {
    pub kind: DspInstrumentKind,
    pub wind: WindBorePatch,
    pub bowed: BowedStringPatch,
    pub modal: ModalPatch,
    pub body_ir: Option<Arc<BodyIrPatch>>,
    pub layers: [ActiveLayerPatch; MAX_LAYERS],
    pub default_articulation: ArticulationMode,
    pub keyswitches: [Option<KeyswitchEntry>; MAX_KEYSWITCHES],
    pub keyswitch_count: usize,
    pub performance: PerformancePatch,
}

impl Default for ActiveDspPatch {
    fn default() -> Self {
        Self::clarinet()
    }
}

impl ActiveDspPatch {
    fn single_layer(
        kind: DspInstrumentKind,
        wind: WindBorePatch,
        bowed: BowedStringPatch,
        modal: ModalPatch,
        body_ir: Option<Arc<BodyIrPatch>>,
    ) -> Self {
        let l0 = ActiveLayerPatch::from_single(
            kind,
            wind.clone(),
            bowed.clone(),
            modal.clone(),
            body_ir.clone(),
        );
        let default_art = match kind {
            DspInstrumentKind::WindBore => ArticulationMode::WindNormal,
            DspInstrumentKind::BowedString => ArticulationMode::Bow,
            DspInstrumentKind::PluckedString => ArticulationMode::Pluck,
            DspInstrumentKind::ModalPercussion => ArticulationMode::PercMallet,
        };
        let preset_kind = match kind {
            DspInstrumentKind::WindBore => crate::preset::InstrumentKind::WindBore,
            DspInstrumentKind::BowedString => crate::preset::InstrumentKind::BowedString,
            DspInstrumentKind::PluckedString => crate::preset::InstrumentKind::PluckedString,
            DspInstrumentKind::ModalPercussion => crate::preset::InstrumentKind::ModalPercussion,
        };
        let mut ks_arr = [None; MAX_KEYSWITCHES];
        let defaults = KeyswitchEntry::defaults_for_kind(preset_kind, false);
        let ks_count = defaults.len().min(MAX_KEYSWITCHES);
        for (i, ks) in defaults.into_iter().take(ks_count).enumerate() {
            ks_arr[i] = Some(ks);
        }
        Self {
            kind,
            wind,
            bowed,
            modal,
            body_ir,
            layers: [l0, ActiveLayerPatch::disabled(), ActiveLayerPatch::disabled()],
            default_articulation: default_art,
            keyswitches: ks_arr,
            keyswitch_count: ks_count,
            performance: PerformancePatch::default(),
        }
    }

    pub fn clarinet() -> Self {
        Self::single_layer(
            DspInstrumentKind::WindBore,
            WindBorePatch::default_clarinet(),
            BowedStringPatch::default_cremonese_cello(),
            ModalPatch::default_marimba(),
            None,
        )
    }

    pub fn brass_cornet() -> Self {
        let mut radii = [0.0056_f32; 36];
        for (k, r) in radii.iter_mut().enumerate() {
            let u = k as f32 / 35.0;
            let lead = 0.0056 + (0.060 - 0.0056) * 0.08 * u;
            *r = lead + (0.060 - lead) * u.powf(3.2);
        }
        let mut wind = WindBorePatch::from_physical_geometry(
            WindExciter::BrassLip,
            BoreShape::FlaredHorn,
            &radii,
            1.34,
            &[],
            0.0,
            0.0,
        );
        if wind.mode_count >= 3 {
            wind.reference_pitch_hz = wind.resonant_modes_hz[2].max(220.0);
        }
        wind.default_breath_kpa = 3.0;
        Self::single_layer(
            DspInstrumentKind::WindBore,
            wind,
            BowedStringPatch::default_cremonese_cello(),
            ModalPatch::default_marimba(),
            None,
        )
    }

    pub fn concert_flute() -> Self {
        let radii = [0.0095_f32; 36];
        let mut wind = WindBorePatch::from_physical_geometry(
            WindExciter::FluteJet,
            BoreShape::Cylindrical,
            &radii,
            0.60,
            &[],
            0.0,
            0.0,
        );
        wind.default_breath_kpa = 2.2;
        Self::single_layer(
            DspInstrumentKind::WindBore,
            wind,
            BowedStringPatch::default_cremonese_cello(),
            ModalPatch::default_marimba(),
            None,
        )
    }

    pub fn cremonese_cello() -> Self {
        Self::from_bowed_patch(BowedStringPatch::default_cremonese_cello())
    }

    pub fn marimba() -> Self {
        Self::single_layer(
            DspInstrumentKind::ModalPercussion,
            WindBorePatch::default_clarinet(),
            BowedStringPatch::default_cremonese_cello(),
            ModalPatch::default_marimba(),
            None,
        )
    }

    pub fn metallophone_plate() -> Self {
        Self::single_layer(
            DspInstrumentKind::ModalPercussion,
            WindBorePatch::default_clarinet(),
            BowedStringPatch::default_cremonese_cello(),
            ModalPatch::default_metallophone_plate(),
            None,
        )
    }

    pub fn plucked_string() -> Self {
        Self::single_layer(
            DspInstrumentKind::PluckedString,
            WindBorePatch::default_clarinet(),
            BowedStringPatch::default_cremonese_cello(),
            ModalPatch::default_plucked_string(),
            None,
        )
    }

    pub fn whoopee_flatulophone() -> Self {
        Self::single_layer(
            DspInstrumentKind::WindBore,
            WindBorePatch::default_whoopee_flatulophone(),
            BowedStringPatch::default_cremonese_cello(),
            ModalPatch::default_marimba(),
            None,
        )
    }

    /// Builds a real-time-safe `ActiveDspPatch` for a bowed-string instrument (`InstrumentKind::BowedString`).
    pub fn from_bowed_patch(bowed: BowedStringPatch) -> Self {
        Self::single_layer(
            DspInstrumentKind::BowedString,
            WindBorePatch::default_clarinet(),
            bowed,
            ModalPatch::default_plucked_string(),
            None,
        )
    }

    /// Builds a real-time-safe `ActiveDspPatch` from raw Wind parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_wind_params(
        exciter: WindExciter,
        bore_shape: BoreShape,
        bell_cutoff_hz: f32,
        mute_factor: f32,
        breach_factor: f32,
        length_m: f32,
        profile_radii_m: &[f32],
        toneholes: &[ToneholeSpec],
        resonant_modes_hz: &[f32],
        mode_impedance_peaks: &[f32],
        grid_f_min: f32,
        grid_f_step: f32,
        grid_mag_norm: &[f32],
        default_breath_kpa: f32,
        harmonic_lock_mode: bool,
    ) -> Self {
        let mut wind = if grid_mag_norm.is_empty() && profile_radii_m.len() >= 2 {
            let tmm = solve_conical_bore_tmm(
                profile_radii_m,
                length_m.max(0.06),
                toneholes,
                exciter == WindExciter::FluteJet,
                mute_factor,
            );
            let mut w = WindBorePatch::default_clarinet();
            w.exciter = exciter;
            w.bore_shape = bore_shape;
            w.bell_cutoff_hz = bell_cutoff_hz.clamp(380.0, 12_000.0);
            w.mute_factor = mute_factor.clamp(0.0, 1.0);
            w.breach_factor = breach_factor.clamp(0.0, 1.0);
            let mc = if !resonant_modes_hz.is_empty() {
                resonant_modes_hz.len().min(8)
            } else {
                tmm.peaks_hz.len().min(8)
            };
            w.mode_count = mc.max(1);
            for i in 0..mc {
                w.resonant_modes_hz[i] = resonant_modes_hz
                    .get(i)
                    .copied()
                    .or_else(|| tmm.peaks_hz.get(i).copied())
                    .unwrap_or(261.63);
                w.mode_impedance_peaks[i] = mode_impedance_peaks
                    .get(i)
                    .copied()
                    .or_else(|| tmm.peaks_mag.get(i).copied())
                    .unwrap_or(8.0);
            }
            w.reference_pitch_hz = if exciter == WindExciter::BrassLip && mc >= 2 {
                w.resonant_modes_hz[1].clamp(45.0, 3500.0)
            } else {
                w.resonant_modes_hz[0].clamp(45.0, 3500.0)
            };
            w.has_impedance_grid = !tmm.mag_norm.is_empty();
            w.grid_f_min = tmm.f_min;
            w.grid_f_step = tmm.f_step;
            w.grid_len = tmm.mag_norm.len().min(MAX_IMPEDANCE_BINS);
            w.grid_mag_norm[..w.grid_len].copy_from_slice(&tmm.mag_norm[..tmm.mag_norm.len().min(MAX_IMPEDANCE_BINS)]);
            w
        } else {
            let mut w = WindBorePatch::default_clarinet();
            w.exciter = exciter;
            w.bore_shape = bore_shape;
            w.bell_cutoff_hz = bell_cutoff_hz.clamp(380.0, 12_000.0);
            w.mute_factor = mute_factor.clamp(0.0, 1.0);
            w.breach_factor = breach_factor.clamp(0.0, 1.0);
            if !resonant_modes_hz.is_empty() {
                let mc = resonant_modes_hz.len().min(8);
                w.mode_count = mc;
                for i in 0..mc {
                    w.resonant_modes_hz[i] = resonant_modes_hz[i].clamp(30.0, 8000.0);
                    w.mode_impedance_peaks[i] =
                        mode_impedance_peaks.get(i).copied().unwrap_or(8.0);
                }
                w.reference_pitch_hz = if exciter == WindExciter::BrassLip && mc >= 2 {
                    w.resonant_modes_hz[1].clamp(45.0, 3500.0)
                } else {
                    w.resonant_modes_hz[0].clamp(45.0, 3500.0)
                };
            }
            if !grid_mag_norm.is_empty() && grid_f_step > 0.0 {
                w.has_impedance_grid = true;
                w.grid_f_min = grid_f_min;
                w.grid_f_step = grid_f_step;
                w.grid_len = grid_mag_norm.len().min(MAX_IMPEDANCE_BINS);
                w.grid_mag_norm[..w.grid_len].copy_from_slice(&grid_mag_norm[..w.grid_len]);
            } else {
                w.has_impedance_grid = false;
                w.grid_len = 0;
            }
            w
        };
        wind.default_breath_kpa = default_breath_kpa.clamp(0.6, 5.5);
        wind.harmonic_lock_mode = harmonic_lock_mode;
        Self::single_layer(
            DspInstrumentKind::WindBore,
            wind,
            BowedStringPatch::default_cremonese_cello(),
            ModalPatch::default_marimba(),
            None,
        )
    }

    /// Sets the preset's default embouchure frequency (e.g. `46.0` Hz on `Whoopee Flatulophone`).
    pub fn with_wind_embouchure(mut self, default_embouchure_hz: f32) -> Self {
        if default_embouchure_hz.is_finite() && default_embouchure_hz > 10.0 {
            let clamped = default_embouchure_hz.clamp(16.0, 4000.0);
            self.wind.default_embouchure_hz = clamped;
            self.layers[0].wind.default_embouchure_hz = clamped;
        }
        self
    }

    /// Builds a real-time-safe `ActiveDspPatch` for Modal Percussion or Plucked String presets.
    #[allow(clippy::too_many_arguments)]
    pub fn from_modal_params(
        is_plucked_string: bool,
        fundamental_hz: f32,
        regime: ModalRegime,
        contact_duration_sec: f32,
        brightness: f32,
        quality_q: f32,
        modes: &[ModalModeSpec],
    ) -> Self {
        let mut m = if is_plucked_string {
            ModalPatch::default_plucked_string()
        } else {
            let mut base = ModalPatch::default_marimba();
            // Clear marimba's default Legendre vectors unless supplied via `with_modal_spatial`!
            base.has_spatial_modes = false;
            base.spatial_mode_count = 0;
            base
        };
        m.is_pluck = is_plucked_string;
        m.fundamental_hz = fundamental_hz.clamp(16.0, 8000.0);
        m.regime = regime;
        m.contact_duration_sec = contact_duration_sec.clamp(0.0002, 0.008);
        m.brightness = brightness.clamp(0.05, 1.0);
        m.quality_q = quality_q.clamp(10.0, 5000.0);
        if !modes.is_empty() {
            let mc = modes.len().min(MAX_MODAL_PARTIALS);
            m.mode_count = mc;
            for (i, src) in modes.iter().take(mc).enumerate() {
                m.modes[i] = *src;
            }
        }
        Self::single_layer(
            if is_plucked_string {
                DspInstrumentKind::PluckedString
            } else {
                DspInstrumentKind::ModalPercussion
            },
            WindBorePatch::default_clarinet(),
            BowedStringPatch::default_cremonese_cello(),
            m,
            None,
        )
    }

    /// Attaches 12-basis Legendre Rayleigh–Ritz spatial mode shapes, strike coordinate `strike_xi`,
    /// and dipole `radiating_width_m` to a modal patch.
    pub fn with_modal_spatial(
        mut self,
        strike_xi: f32,
        radiating_width_m: f32,
        raw_freqs_hz: &[f32],
        raw_base_gains: &[f32],
        raw_mode_qs: &[f32],
        mode_vectors: &[Vec<f32>],
    ) -> Self {
        self.modal.apply_spatial_modes(
            strike_xi,
            radiating_width_m,
            raw_freqs_hz,
            raw_base_gains,
            raw_mode_qs,
            mode_vectors,
        );
        self.layers[0].modal = self.modal.clone();
        self
    }

    /// Attaches a mono 3D Vibro-Acoustic Body Impulse Response (`BodyIrPatch`) to any `ActiveDspPatch`.
    pub fn with_body_ir(
        self,
        samples: &[f32],
        sample_rate: f32,
        radiation_gain: f32,
        signature_hash: u64,
    ) -> Self {
        self.with_stereo_body_ir(samples, None, sample_rate, radiation_gain, signature_hash)
    }

    /// Attaches a mono or true-stereo 3D Vibro-Acoustic Body Impulse Response (`BodyIrPatch`).
    pub fn with_stereo_body_ir(
        mut self,
        samples_l: &[f32],
        samples_r: Option<&[f32]>,
        sample_rate: f32,
        radiation_gain: f32,
        signature_hash: u64,
    ) -> Self {
        let ir = BodyIrPatch::from_stereo_slices(
            samples_l,
            samples_r,
            sample_rate,
            radiation_gain,
            signature_hash,
        );
        let arc_ir = if ir.enabled { Some(Arc::new(ir)) } else { None };
        self.layers[0].body_ir = arc_ir.clone();
        self.body_ir = arc_ir;
        self
    }
}

/// Real-time macro parameters passed from `nih_plug` `Params` per block / sub-block.
#[derive(Clone, Copy, Debug)]
pub struct DspMacroParams {
    pub master_gain: f32,
    pub breath_drive: f32,
    pub embouchure_brightness: f32,
    pub bell_damping_scale: f32,
    pub vibrato_depth: f32,
    pub vibrato_rate_hz: f32,
    pub reverb_mix: f32,
    pub attack_sec: f32,
    pub release_sec: f32,
    pub pitch_bend_range_semitones: f32,
    /// Toggles mechanical key-pad / brass piston / fingerboard click transients on note-on.
    pub key_noise: bool,
    /// MIDI semitone offset for keyswitches relative to base C0 (24), or `None` when disabled.
    pub keyswitch_offset: Option<i16>,
    /// DAW-automatable volume multipliers for Layers 1..3.
    pub layer_vols: [f32; MAX_LAYERS],
    /// Global master FX rack parameters (Distortion, Chorus, Compressor, Delay, Reverb+Shimmer, Widener).
    pub fx: FxRackParams,
}

impl Default for DspMacroParams {
    fn default() -> Self {
        Self {
            master_gain: 0.90,
            breath_drive: 1.0,
            embouchure_brightness: 0.0,
            bell_damping_scale: 1.0,
            vibrato_depth: 0.20,
            vibrato_rate_hz: 5.5,
            reverb_mix: 0.13,
            attack_sec: 0.012,
            release_sec: 0.12,
            pitch_bend_range_semitones: 2.0,
            key_noise: false,
            keyswitch_offset: Some(0),
            layer_vols: [1.0, 1.0, 1.0],
            fx: FxRackParams::default(),
        }
    }
}

/// Zero-allocation mechanical key-pad / piston-valve / fingerboard click synthesizer.
#[derive(Clone, Copy, Debug)]
struct MechClickSynth {
    active: bool,
    step: u32,
    total_steps: u32,
    env: f32,
    env_decay: f32,
    y1: f32,
    y2: f32,
    c1: f32,
    c2: f32,
    rng: u32,
}

impl MechClickSynth {
    fn new() -> Self {
        Self {
            active: false,
            step: 0,
            total_steps: 0,
            env: 0.0,
            env_decay: 0.99,
            y1: 0.0,
            y2: 0.0,
            c1: 0.0,
            c2: 0.0,
            rng: 0x3a91_c7d5,
        }
    }

    fn trigger(&mut self, sr: f32, freq_hz: f32, decay_sec: f32, gain: f32) {
        let f = freq_hz.clamp(120.0, (sr * 0.42).max(200.0));
        let dur = decay_sec.clamp(0.004, 0.040);
        let r = (-6.907_755_f32 / (dur * sr)).exp();
        let w = std::f32::consts::TAU * f / sr;
        self.c1 = 2.0 * r * w.cos();
        self.c2 = r * r;
        self.y1 = gain * r * w.sin();
        self.y2 = 0.0;
        self.env = gain * 0.45;
        self.env_decay = (-4.6 / (dur * 0.65 * sr)).exp();
        self.step = 0;
        self.total_steps = (dur * 1.4 * sr) as u32;
        self.active = true;
    }

    #[inline]
    fn render_sample(&mut self) -> f32 {
        if !self.active {
            return 0.0;
        }
        let y0 = self.c1 * self.y1 - self.c2 * self.y2;
        self.y2 = self.y1;
        self.y1 = y0;
        let mut x = self.rng;
        if x == 0 {
            x = 0x3a91_c7d5;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        let noise = ((x as i32) as f32) * (1.0 / 2_147_483_648.0);
        let s = y0 + noise * self.env;
        self.env *= self.env_decay;
        self.step += 1;
        if self.step >= self.total_steps {
            self.active = false;
        }
        s
    }
}

/// Lock-free telemetry snapshot exported from `DspEngine` to atomic UI meters after each block.
#[derive(Clone, Copy, Debug)]
pub struct DspTelemetry {
    pub active_notes_lo: u64,
    pub active_notes_hi: u64,
    pub active_voice_count: u32,
    pub last_note: u32,
    pub last_velocity: f32,
    pub current_breath_kpa: f32,
    pub peak_l: f32,
    pub peak_r: f32,
    pub active_articulation: ArticulationMode,
    pub comp_gr_db: f32,
    pub sequencer_playhead: i8,
}

impl Default for DspTelemetry {
    fn default() -> Self {
        Self {
            active_notes_lo: 0,
            active_notes_hi: 0,
            active_voice_count: 0,
            last_note: u32::MAX,
            last_velocity: 0.0,
            current_breath_kpa: 0.0,
            peak_l: 0.0,
            peak_r: 0.0,
            active_articulation: ArticulationMode::Bow,
            comp_gr_db: 0.0,
            sequencer_playhead: -1,
        }
    }
}

/// Converts MIDI note (`0..=127`) + pitch bend semitones to exact concert frequency in Hz (`A4 = 69 -> 440.0 Hz`).
#[inline]
pub fn midi_note_to_hz(note: u8, bend_semitones: f32) -> f32 {
    let semis = (note as f32 - 69.0) + bend_semitones;
    440.0 * 2.0_f32.powf(semis * (1.0 / 12.0))
}

/// Sample-accurate, zero-allocation 24-voice polyphonic 3-layer physical acoustics v3 DSP engine.
pub struct DspEngine {
    sample_rate: f32,
    patch: Box<ActiveDspPatch>,

    wind_voices: Box<[WindVoice]>,
    wind_voice_layer: [u8; MAX_POLYPHONY],
    wind_voice_art: [ArticulationMode; MAX_POLYPHONY],

    bowed_voices: Box<[StringWaveguideVoice]>,
    bowed_voice_layer: [u8; MAX_POLYPHONY],
    bowed_voice_art: [ArticulationMode; MAX_POLYPHONY],
    bridge_buses: Box<[SharedBridgeBus; MAX_LAYERS]>,

    modal_voices: Box<[ModalSynthVoice]>,
    modal_voice_layer: [u8; MAX_POLYPHONY],
    modal_voice_art: [ArticulationMode; MAX_POLYPHONY],

    vk_plate_voices: Box<[VkPlateVoice; MAX_VK_VOICES]>,
    vk_plate_voice_layer: [u8; MAX_VK_VOICES],

    drum_voices: Box<[CoupledDrumVoice; MAX_DRUM_VOICES]>,
    drum_voice_layer: [u8; MAX_DRUM_VOICES],

    rim_voices: Box<[RimSingingVoice; MAX_RIM_VOICES]>,
    rim_voice_layer: [u8; MAX_RIM_VOICES],

    body_convolvers: Box<[BodyConvolver; MAX_LAYERS]>,
    fx_rack: GlobalFxRack,
    master_gain_smoother: OnePoleSmoother,

    active_articulation: ArticulationMode,
    choke_held: bool,

    // MIDI continuous controller state
    pitch_bend_norm: f32,
    cc1_mod_wheel: f32,
    cc2_breath: Option<f32>,
    cc11_expression: f32,
    sustain_pedal: bool,

    held_keys_lo: u64,
    held_keys_hi: u64,

    last_note: u32,
    last_velocity: f32,
    last_breath_kpa: f32,
    last_peak_l: f32,
    last_peak_r: f32,
    mech_click: MechClickSynth,
    gesture_scheduler: GestureScheduler,
    sequencer_cfg: SequencerConfig,
    host_bpm: Option<f64>,
}

impl Default for DspEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DspEngine {
    pub fn new() -> Self {
        let sr = 48_000.0;
        let wind_voices = (0..MAX_POLYPHONY)
            .map(|i| WindVoice::new(i, sr))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let bowed_voices = (0..MAX_POLYPHONY)
            .map(|i| StringWaveguideVoice::new(i, sr))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let modal_voices = (0..MAX_POLYPHONY)
            .map(|i| ModalSynthVoice::new(i, sr))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let vk_plate_voices = Box::new(std::array::from_fn(|i| VkPlateVoice::new(i, sr)));
        let drum_voices = Box::new(std::array::from_fn(|i| CoupledDrumVoice::new(i, sr)));
        let rim_voices = Box::new(std::array::from_fn(|i| RimSingingVoice::new(i, sr)));
        let body_convolvers = Box::new(std::array::from_fn(|_| BodyConvolver::new()));
        let bridge_buses = Box::new(std::array::from_fn(|_| SharedBridgeBus::new()));
        let default_patch = ActiveDspPatch::default();
        let default_art = default_patch.default_articulation;

        Self {
            sample_rate: sr,
            patch: Box::new(default_patch),
            wind_voices,
            wind_voice_layer: [0; MAX_POLYPHONY],
            wind_voice_art: [ArticulationMode::WindNormal; MAX_POLYPHONY],
            bowed_voices,
            bowed_voice_layer: [0; MAX_POLYPHONY],
            bowed_voice_art: [ArticulationMode::Bow; MAX_POLYPHONY],
            bridge_buses,
            modal_voices,
            modal_voice_layer: [0; MAX_POLYPHONY],
            modal_voice_art: [ArticulationMode::PercMallet; MAX_POLYPHONY],
            vk_plate_voices,
            vk_plate_voice_layer: [0; MAX_VK_VOICES],
            drum_voices,
            drum_voice_layer: [0; MAX_DRUM_VOICES],
            rim_voices,
            rim_voice_layer: [0; MAX_RIM_VOICES],
            body_convolvers,
            fx_rack: GlobalFxRack::new(),
            master_gain_smoother: OnePoleSmoother::new(0.90),
            active_articulation: default_art,
            choke_held: false,
            pitch_bend_norm: 0.0,
            cc1_mod_wheel: 0.0,
            cc2_breath: None,
            cc11_expression: 1.0,
            sustain_pedal: false,
            held_keys_lo: 0,
            held_keys_hi: 0,
            last_note: u32::MAX,
            last_velocity: 0.0,
            last_breath_kpa: 0.0,
            last_peak_l: 0.0,
            last_peak_r: 0.0,
            mech_click: MechClickSynth::new(),
            gesture_scheduler: GestureScheduler::new(),
            sequencer_cfg: SequencerConfig::default(),
            host_bpm: None,
        }
    }

    /// Initializes sample-rate-dependent buffers (`44100`, `48000`, `96000`, `192000`).
    /// Performs ZERO heap allocations.
    pub fn initialize(&mut self, sample_rate: f32) {
        let sr = sample_rate.clamp(8_000.0, 192_000.0);
        self.sample_rate = sr;
        for v in self.wind_voices.iter_mut() {
            v.set_sample_rate(sr);
        }
        for v in self.bowed_voices.iter_mut() {
            v.set_sample_rate(sr);
        }
        for v in self.modal_voices.iter_mut() {
            v.set_sample_rate(sr);
        }
        for v in self.vk_plate_voices.iter_mut() {
            v.set_sample_rate(sr);
        }
        for v in self.drum_voices.iter_mut() {
            v.set_sample_rate(sr);
        }
        for v in self.rim_voices.iter_mut() {
            v.set_sample_rate(sr);
        }
        let disabled_ir = BodyIrPatch::disabled();
        for (idx, conv) in self.body_convolvers.iter_mut().enumerate() {
            conv.initialize(sr);
            let ir_ref = self.patch.layers[idx]
                .body_ir
                .as_deref()
                .unwrap_or(&disabled_ir);
            conv.set_ir(ir_ref, sr);
        }
        self.fx_rack.initialize(sr);
        self.reset_controllers();
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    fn reset_controllers(&mut self) {
        self.pitch_bend_norm = 0.0;
        self.cc1_mod_wheel = 0.0;
        self.cc2_breath = None;
        self.cc11_expression = 1.0;
        self.sustain_pedal = false;
        self.held_keys_lo = 0;
        self.held_keys_hi = 0;
        self.last_peak_l = 0.0;
        self.last_peak_r = 0.0;
    }

    /// Resets all voices, MIDI controllers, body convolver, and reverb tails cleanly without allocating.
    pub fn reset(&mut self) {
        for v in self.wind_voices.iter_mut() {
            v.reset();
        }
        for v in self.bowed_voices.iter_mut() {
            v.reset();
        }
        for v in self.modal_voices.iter_mut() {
            v.reset();
        }
        for v in self.vk_plate_voices.iter_mut() {
            v.reset();
        }
        for v in self.drum_voices.iter_mut() {
            v.reset();
        }
        for v in self.rim_voices.iter_mut() {
            v.reset();
        }
        for bus in self.bridge_buses.iter_mut() {
            bus.clear();
        }
        for conv in self.body_convolvers.iter_mut() {
            conv.reset();
        }
        self.fx_rack.reset();
        self.gesture_scheduler.reset();
        self.choke_held = false;
        self.reset_controllers();
    }

    /// Updates the live 16-step groove sequencer configuration (zero audio-thread allocations).
    pub fn set_sequencer_config(&mut self, mut cfg: SequencerConfig) {
        cfg.clamp_in_place();
        self.sequencer_cfg = cfg;
    }

    /// Supplies the DAW host transport tempo in BPM (used when `sequencer_cfg.tempo_sync` is true).
    #[inline]
    pub fn set_host_bpm(&mut self, bpm: Option<f64>) {
        self.host_bpm = bpm.filter(|b| b.is_finite() && *b >= 30.0 && *b <= 300.0);
    }

    #[inline]
    fn effective_bpm(&self) -> f64 {
        if self.sequencer_cfg.tempo_sync {
            if let Some(hb) = self.host_bpm {
                return hb;
            }
        }
        self.sequencer_cfg.bpm as f64
    }

    /// Sets the active physical articulation / excitation mode (without cutting ringing tails).
    /// Momentary `PercChoke` immediately damps active percussion/cymbal voices instead of latching.
    pub fn set_articulation(&mut self, mode: ArticulationMode) {
        if mode == ArticulationMode::PercChoke {
            for v in self.modal_voices.iter_mut() {
                if v.active {
                    v.release(0.025);
                }
            }
            for v in self.vk_plate_voices.iter_mut() {
                if v.active {
                    v.set_choke(true);
                }
            }
            for v in self.rim_voices.iter_mut() {
                if v.active {
                    v.set_choke(true);
                }
            }
            return;
        }
        self.active_articulation = mode;
    }

    pub fn active_articulation(&self) -> ArticulationMode {
        self.active_articulation
    }

    /// Swaps the active DSP patch cleanly on the audio thread (ZERO heap allocations!).
    /// Smoothly releases voices of any layer whose instrument family changed and crossfades `BodyConvolver`s.
    pub fn set_patch(&mut self, next_patch: ActiveDspPatch) {
        let prev_kind = self.patch.kind;
        let prev_default_art = self.patch.default_articulation;
        let prev_layer_kinds = [
            (self.patch.layers[0].kind, self.patch.layers[0].use_vk_plate, self.patch.layers[0].use_coupled_drum, self.patch.layers[0].use_rim_singing),
            (self.patch.layers[1].kind, self.patch.layers[1].use_vk_plate, self.patch.layers[1].use_coupled_drum, self.patch.layers[1].use_rim_singing),
            (self.patch.layers[2].kind, self.patch.layers[2].use_vk_plate, self.patch.layers[2].use_coupled_drum, self.patch.layers[2].use_rim_singing),
        ];
        let kind_changed = prev_kind != next_patch.kind;
        let art_default_changed = prev_default_art != next_patch.default_articulation;
        *self.patch = next_patch;
        self.gesture_scheduler.clear_runs();
        let disabled_ir = BodyIrPatch::disabled();
        for (idx, conv) in self.body_convolvers.iter_mut().enumerate() {
            let ir_ref = self.patch.layers[idx]
                .body_ir
                .as_deref()
                .unwrap_or(&disabled_ir);
            conv.set_ir(ir_ref, self.sample_rate);
        }
        if kind_changed || art_default_changed {
            self.active_articulation = self.patch.default_articulation;
        }
        for li in 0..MAX_LAYERS {
            let cur = (
                self.patch.layers[li].kind,
                self.patch.layers[li].use_vk_plate,
                self.patch.layers[li].use_coupled_drum,
                self.patch.layers[li].use_rim_singing,
            );
            if prev_layer_kinds[li] != cur {
                let li_u8 = li as u8;
                for (i, v) in self.wind_voices.iter_mut().enumerate() {
                    if v.active && self.wind_voice_layer[i] == li_u8 {
                        v.release(0.025);
                    }
                }
                for (i, v) in self.bowed_voices.iter_mut().enumerate() {
                    if v.active && self.bowed_voice_layer[i] == li_u8 {
                        v.release(0.035);
                    }
                }
                for (i, v) in self.modal_voices.iter_mut().enumerate() {
                    if v.active && self.modal_voice_layer[i] == li_u8 {
                        v.release(0.035);
                    }
                }
                for (i, v) in self.vk_plate_voices.iter_mut().enumerate() {
                    if v.active && self.vk_plate_voice_layer[i] == li_u8 {
                        v.set_choke(true);
                    }
                }
                for (i, v) in self.drum_voices.iter_mut().enumerate() {
                    if v.active && self.drum_voice_layer[i] == li_u8 {
                        v.release(0.035);
                    }
                }
                for (i, v) in self.rim_voices.iter_mut().enumerate() {
                    if v.active && self.rim_voice_layer[i] == li_u8 {
                        v.set_choke(true);
                    }
                }
            }
        }
    }

    pub fn active_patch(&self) -> &ActiveDspPatch {
        &self.patch
    }

    #[inline]
    fn mark_key_down(&mut self, note: u8) {
        if note < 64 {
            self.held_keys_lo |= 1_u64 << note;
        } else if note < 128 {
            self.held_keys_hi |= 1_u64 << (note - 64);
        }
    }

    #[inline]
    fn mark_key_up(&mut self, note: u8) {
        if note < 64 {
            self.held_keys_lo &= !(1_u64 << note);
        } else if note < 128 {
            self.held_keys_hi &= !(1_u64 << (note - 64));
        }
    }

    #[inline]
    fn is_key_down(&self, note: u8) -> bool {
        if note < 64 {
            (self.held_keys_lo & (1_u64 << note)) != 0
        } else if note < 128 {
            (self.held_keys_hi & (1_u64 << (note - 64))) != 0
        } else {
            false
        }
    }

    #[inline]
    fn find_keyswitch(&self, note: u8, offset: Option<i16>) -> Option<KeyswitchEntry> {
        let off = offset?;
        let count = self.patch.keyswitch_count.min(MAX_KEYSWITCHES);
        for ks in self.patch.keyswitches[..count].iter().flatten().copied() {
            let mapped = ks.midi_note as i16 + off;
            if (0..=127).contains(&mapped) && mapped as u8 == note {
                return Some(ks);
            }
        }
        None
    }

    #[inline]
    fn layer_is_audible(&self, layer_idx: usize) -> bool {
        let l = &self.patch.layers[layer_idx];
        if !l.enabled || l.muted {
            return false;
        }
        let any_solo = self.patch.layers.iter().any(|x| x.enabled && x.solo);
        !(any_solo && !l.solo)
    }

    #[inline]
    fn effective_wind_breath_kpa_for(
        &self,
        wind: &WindBorePatch,
        velocity: f32,
        drive: f32,
    ) -> f32 {
        let base_kpa = wind.default_breath_kpa.max(1.2);
        let vel_kpa = base_kpa * (0.42 + 0.83 * velocity.clamp(0.02, 1.0).powf(0.75));
        let expr = self.cc11_expression.clamp(0.0, 1.0);
        let raw = if let Some(cc2) = self.cc2_breath {
            (0.15 + 4.2 * cc2.clamp(0.0, 1.0)) * (0.55 + 0.45 * velocity)
        } else {
            vel_kpa * (0.18 + 0.82 * expr)
        };
        (raw * drive.clamp(0.15, 2.5)).clamp(0.0, 6.5)
    }

    #[inline]
    fn layer_macros(
        &self,
        layer_idx: usize,
        macros: &DspMacroParams,
    ) -> (f32, f32, f32, f32, f32, f32, ArticulationMode) {
        if layer_idx == 0 {
            (
                macros.breath_drive,
                macros.embouchure_brightness,
                macros.bell_damping_scale,
                (macros.vibrato_depth + 0.75 * self.cc1_mod_wheel).clamp(0.0, 1.5),
                macros.attack_sec,
                macros.release_sec,
                self.active_articulation,
            )
        } else {
            let l = &self.patch.layers[layer_idx.min(MAX_LAYERS - 1)];
            (
                l.drive,
                l.brightness,
                l.damping,
                (l.vibrato + 0.75 * self.cc1_mod_wheel).clamp(0.0, 1.5),
                l.attack_sec,
                l.release_sec,
                l.articulation,
            )
        }
    }

    #[inline]
    fn effective_bow_velocity_mps_for(&self, bowed: &BowedStringPatch, velocity: f32) -> f32 {
        let base_v = bowed.default_bow_velocity_mps.clamp(0.06, 1.2);
        let vel_v = base_v * (0.32 + 0.82 * velocity.clamp(0.02, 1.0).powf(0.75));
        let expr = self.cc11_expression.clamp(0.0, 1.0);
        if let Some(cc2) = self.cc2_breath {
            (base_v * (0.02 + 1.65 * cc2.clamp(0.0, 1.0)) * (0.55 + 0.45 * velocity))
                .clamp(0.0, 1.4)
        } else {
            (vel_v * (0.18 + 0.82 * expr)).clamp(0.0, 1.4)
        }
    }

    /// Triggers a MIDI NoteOn (`note: 0..=127`, `velocity: 0.0..=1.0`). Zero heap allocations!
    pub fn note_on(&mut self, note: u8, velocity: f32, macros: &DspMacroParams) {
        let note = note.min(127);
        if velocity <= 0.0001 {
            self.note_off(note, macros);
            return;
        }

        // Intercept MIDI keyswitches before triggering any pitched voice!
        if let Some(ks) = self.find_keyswitch(note, macros.keyswitch_offset) {
            if ks.momentary && ks.mode == ArticulationMode::PercChoke {
                self.choke_held = true;
                for v in self.modal_voices.iter_mut() {
                    if v.active {
                        v.release(0.025);
                    }
                }
                for v in self.vk_plate_voices.iter_mut() {
                    if v.active {
                        v.set_choke(true);
                    }
                }
            } else {
                self.active_articulation = ks.mode;
            }
            return;
        }

        let vel = velocity.clamp(0.01, 1.0);
        self.mark_key_down(note);
        self.last_note = note as u32;
        self.last_velocity = vel;

        // 1. 16-Step 303/ReBirth Groove Sequencer (when enabled, held key drives & transposes pattern)
        if self.sequencer_cfg.enabled {
            let eff_bpm = self.effective_bpm();
            if let Some(trig) = self.gesture_scheduler.seq_note_on(
                note,
                vel,
                &self.sequencer_cfg,
                eff_bpm,
                self.sample_rate as f64,
            ) {
                self.trigger_note_layers(
                    trig.note,
                    trig.midi_pitch,
                    trig.velocity,
                    trig.pan_override,
                    trig.accented,
                    macros,
                );
            }
            return;
        }

        // 2. One-shot physics-captured gesture (e.g. Mark Tree Run Up / Run Down starting from `note`)
        let gesture_idx = self.patch.performance.gestures
            [..self.patch.performance.gesture_count.min(MAX_GESTURES)]
            .iter()
            .position(|g| g.articulation == self.active_articulation && g.event_count > 0);
        if let Some(g_idx) = gesture_idx {
            let mut trigs = [ScheduledTrigger {
                note: 0,
                midi_pitch: 0.0,
                velocity: 0.0,
                pan_override: None,
                accented: false,
            }; 8];
            // Velocity gently scales sweep speed (soft brush = leisurely, brisk swipe = faster)
            let speed_scale = 0.78 + 0.44 * vel;
            let n_imm = self.gesture_scheduler.launch_gesture(
                &self.patch.performance.gestures[g_idx],
                note,
                vel,
                speed_scale,
                &mut trigs,
            );
            for trig in &trigs[..n_imm] {
                self.trigger_note_layers(
                    trig.note,
                    trig.midi_pitch,
                    trig.velocity,
                    trig.pan_override,
                    trig.accented,
                    macros,
                );
            }
            return;
        }

        self.trigger_note_layers(note, note as f32, vel, None, false, macros);
    }

    fn trigger_note_layers(
        &mut self,
        note: u8,
        midi_pitch: f32,
        vel: f32,
        pan_override: Option<f32>,
        accented: bool,
        macros: &DspMacroParams,
    ) {
        let vel_u7 = (vel * 127.0).round() as u8;
        let frac_semis = midi_pitch - note as f32;

        let bend_semis =
            self.pitch_bend_norm * macros.pitch_bend_range_semitones.clamp(0.0, 24.0) + frac_semis;

        if macros.key_noise {
            let (click_hz, click_dur, click_gain) = match self.patch.kind {
                DspInstrumentKind::WindBore => match self.patch.wind.exciter {
                    WindExciter::BrassLip => (2250.0, 0.009, 0.095 * (0.55 + 0.45 * vel)),
                    WindExciter::Reed | WindExciter::FluteJet => {
                        (660.0, 0.014, 0.105 * (0.55 + 0.45 * vel))
                    }
                },
                DspInstrumentKind::BowedString => (440.0, 0.013, 0.085 * (0.5 + 0.5 * vel)),
                DspInstrumentKind::PluckedString | DspInstrumentKind::ModalPercussion => {
                    (1150.0, 0.010, 0.080 * (0.5 + 0.5 * vel))
                }
            };
            self.mech_click
                .trigger(self.sample_rate, click_hz, click_dur, click_gain);
        }

        for layer_idx in 0..MAX_LAYERS {
            if !self.layer_is_audible(layer_idx) {
                continue;
            }
            let (key_lo, key_hi, vel_lo, vel_hi, transpose, detune_c, kind, has_ir, _ir_rad) = {
                let l = &self.patch.layers[layer_idx];
                (
                    l.key_low,
                    l.key_high,
                    l.vel_low,
                    l.vel_high,
                    l.transpose_semitones,
                    l.detune_cents,
                    l.kind,
                    l.has_body_ir(),
                    l.body_ir_radiation_gain(),
                )
            };
            if note < key_lo || note > key_hi || vel_u7 < vel_lo || vel_u7 > vel_hi {
                continue;
            }
            let layer_semis = transpose as f32 + detune_c * 0.01;
            let (l_drive, l_bright, l_damp, l_vib, l_atk, l_rel, art) =
                self.layer_macros(layer_idx, macros);

            // All string layers (BowedString & PluckedString) run on the unified 2x-oversampled
            // time-domain string waveguide (Bow / SulPonticello / SulTasto / Pluck / Hammer-Mallet)!
            let is_string_layer = matches!(
                kind,
                DspInstrumentKind::BowedString | DspInstrumentKind::PluckedString
            );

            if kind == DspInstrumentKind::WindBore {
                let slot_idx = self.select_wind_voice_slot(note, layer_idx as u8);
                let target_hz = midi_note_to_hz(note, bend_semis + layer_semis);
                let mut breath_kpa = self.effective_wind_breath_kpa_for(
                    &self.patch.layers[layer_idx].wind,
                    vel,
                    l_drive,
                );
                if art == ArticulationMode::WindSoft {
                    breath_kpa *= 0.62;
                } else if art == ArticulationMode::WindOverblow {
                    breath_kpa = (breath_kpa * 1.38).min(6.5);
                }
                self.last_breath_kpa = breath_kpa;
                let mut emb_offset = (l_bright
                    + 0.25 * self.cc1_mod_wheel
                    + if accented { 0.30 } else { 0.0 })
                .clamp(-1.0, 1.25);
                if art == ArticulationMode::WindMuted {
                    emb_offset = (emb_offset - 0.55).clamp(-1.0, 1.25);
                } else if art == ArticulationMode::WindOverblow {
                    emb_offset = (emb_offset + 0.48).clamp(-1.0, 1.25);
                }
                let atk = l_atk.clamp(0.003, 0.5);
                self.wind_voice_layer[slot_idx] = layer_idx as u8;
                self.wind_voice_art[slot_idx] = art;
                self.wind_voices[slot_idx].trigger(
                    note,
                    vel,
                    target_hz,
                    breath_kpa,
                    emb_offset,
                    l_damp,
                    l_vib,
                    atk,
                    has_ir,
                    &self.patch.layers[layer_idx].wind,
                );
            } else if is_string_layer {
                let target_hz = midi_note_to_hz(note, bend_semis + layer_semis);
                let string_mode = match art {
                    ArticulationMode::Pluck => StringExcitationMode::Pluck,
                    ArticulationMode::MalletStrike => StringExcitationMode::Hammer,
                    ArticulationMode::Bow
                    | ArticulationMode::SulPonticello
                    | ArticulationMode::SulTasto => StringExcitationMode::Bow,
                    _ => {
                        if kind == DspInstrumentKind::BowedString {
                            StringExcitationMode::Bow
                        } else {
                            StringExcitationMode::Pluck
                        }
                    }
                };
                let v_bow = self.effective_bow_velocity_mps_for(
                    &self.patch.layers[layer_idx].bowed,
                    vel,
                );
                let f_bow = map_drive_to_bow_force(
                    self.patch.layers[layer_idx].bowed.default_bow_force_n,
                    l_drive,
                );
                self.last_breath_kpa = f_bow;
                let emb_offset =
                    (l_bright + 0.20 * self.cc1_mod_wheel).clamp(-1.0, 1.25);
                let mut beta = map_macro_to_bow_beta(
                    self.patch.layers[layer_idx].bowed.bow_beta,
                    emb_offset,
                );
                if art == ArticulationMode::SulPonticello {
                    beta = (beta * 0.45).clamp(0.04, 0.065);
                } else if art == ArticulationMode::SulTasto {
                    beta = (beta * 2.2).clamp(0.18, 0.34);
                }

                // True 3-string trichord unison course for hammered pianos (matching Mesh `grand_piano`!)
                let detune_r = self.patch.layers[layer_idx].string_wg.unison_detune_ratio;
                let use_trichord = string_mode == StringExcitationMode::Hammer && detune_r > 0.0001;
                let unison_count = if use_trichord { 3usize } else { 1usize };
                let detune_mults = if use_trichord {
                    [1.0 - detune_r, 1.0, 1.0 + detune_r]
                } else {
                    [1.0, 1.0, 1.0]
                };
                let gain_scale = if use_trichord { 0.52_f32 } else { 1.0_f32 };

                // Collect existing slots for same (note, layer) first for seamless re-strike!
                let mut existing_slots = [usize::MAX; 3];
                let mut existing_found = 0usize;
                for (i, v) in self.bowed_voices.iter().enumerate() {
                    if v.active
                        && v.note == note
                        && self.bowed_voice_layer[i] == layer_idx as u8
                        && existing_found < unison_count
                    {
                        existing_slots[existing_found] = i;
                        existing_found += 1;
                    }
                }

                for u in 0..unison_count {
                    let slot_idx = if existing_slots[u] != usize::MAX {
                        existing_slots[u]
                    } else if u == 0 {
                        self.select_bowed_voice_slot(note, layer_idx as u8)
                    } else {
                        self.select_bowed_voice_slot_excluding(note, layer_idx as u8, &existing_slots[..u])
                    };
                    existing_slots[u] = slot_idx;
                    self.bowed_voice_layer[slot_idx] = layer_idx as u8;
                    self.bowed_voice_art[slot_idx] = art;
                    self.bowed_voices[slot_idx].unison_gain_scale = gain_scale;
                    self.bowed_voices[slot_idx].unison_pitch_mult = detune_mults[u];
                    self.bowed_voices[slot_idx].trigger(
                        note,
                        vel,
                        target_hz * detune_mults[u],
                        string_mode,
                        v_bow,
                        f_bow,
                        beta,
                        l_damp,
                        l_vib,
                        has_ir,
                        &self.patch.layers[layer_idx].string_wg,
                    );
                }
            } else if self.patch.layers[layer_idx].use_rim_singing
                && matches!(art, ArticulationMode::RimRub)
            {
                let slot_idx = self.select_rim_voice_slot(note, layer_idx as u8);
                let target_hz = midi_note_to_hz(note, bend_semis + layer_semis);
                let expr_drive = l_drive * (0.35 + 0.65 * self.cc11_expression);
                self.rim_voice_layer[slot_idx] = layer_idx as u8;
                self.rim_voices[slot_idx].trigger(
                    note,
                    target_hz,
                    vel,
                    expr_drive,
                    l_damp,
                    &self.patch.layers[layer_idx].rim_singing,
                );
                if self.choke_held {
                    self.rim_voices[slot_idx].set_choke(true);
                }
            } else if self.patch.layers[layer_idx].use_vk_plate {
                let slot_idx = self.select_vk_plate_voice_slot(note, layer_idx as u8);
                let target_hz = midi_note_to_hz(note, bend_semis + layer_semis);
                let hard_stick = accented
                    || matches!(
                        art,
                        ArticulationMode::PercHardStick | ArticulationMode::DrumRimshot
                    );
                let mut damp_scale = l_damp;
                if self.choke_held {
                    damp_scale *= 0.12;
                }
                self.vk_plate_voice_layer[slot_idx] = layer_idx as u8;
                self.vk_plate_voices[slot_idx].trigger(
                    note,
                    vel,
                    target_hz,
                    hard_stick,
                    damp_scale,
                    &self.patch.layers[layer_idx].vk_plate,
                );
                if self.choke_held {
                    self.vk_plate_voices[slot_idx].set_choke(true);
                }
            } else if self.patch.layers[layer_idx].use_coupled_drum {
                let slot_idx = self.select_drum_voice_slot(note, layer_idx as u8);
                let target_hz = midi_note_to_hz(note, bend_semis + layer_semis);
                let strike_r = match art {
                    ArticulationMode::DrumCenter => if accented { 0.34 } else { 0.14 },
                    ArticulationMode::DrumEdge => 0.72,
                    ArticulationMode::DrumRimshot => 0.82,
                    _ => (0.28 + 0.35 * l_bright + if accented { 0.22 } else { 0.0 })
                        .clamp(0.08, 0.85),
                };
                let is_rimshot = art == ArticulationMode::DrumRimshot;
                self.drum_voice_layer[slot_idx] = layer_idx as u8;
                self.drum_voices[slot_idx].trigger(
                    note,
                    vel,
                    target_hz,
                    strike_r,
                    is_rimshot,
                    l_damp,
                    &self.patch.layers[layer_idx].coupled_drum,
                );
            } else {
                let slot_idx = self.select_modal_voice_slot(note, layer_idx as u8);
                let unbent_hz = midi_note_to_hz(note, layer_semis + frac_semis);
                let bend_mult = 2.0_f32.powf((bend_semis - frac_semis) * (1.0 / 12.0));
                let expr_drive = l_drive * (0.30 + 0.70 * self.cc11_expression);
                let mut bright_off =
                    (l_bright + 0.30 * self.cc1_mod_wheel + if accented { 0.35 } else { 0.0 })
                        .clamp(-1.0, 1.0);
                let mut atk = l_atk.clamp(0.0012, 0.35);
                let mut damp_scale = l_damp;
                match art {
                    ArticulationMode::MalletStrike => {
                        // Softer felt/wood mallet strike on string (col legno / piano hammer feel)
                        bright_off = (bright_off - 0.38).clamp(-1.0, 1.0);
                        atk = atk.max(0.0035);
                    }
                    ArticulationMode::PercHardStick => {
                        bright_off = (bright_off + 0.45).clamp(-1.0, 1.0);
                        atk = atk.min(0.0015);
                    }
                    ArticulationMode::DrumEdge => {
                        bright_off = (bright_off + 0.35).clamp(-1.0, 1.0);
                    }
                    ArticulationMode::DrumRimshot => {
                        bright_off = (bright_off + 0.65).clamp(-1.0, 1.0);
                        self.mech_click.trigger(
                            self.sample_rate,
                            2850.0,
                            0.012,
                            0.18 * (0.5 + 0.5 * vel),
                        );
                    }
                    _ => {}
                }
                if self.choke_held {
                    damp_scale *= 0.12;
                }
                let rel = l_rel.clamp(0.012, 3.0);
                self.modal_voice_layer[slot_idx] = layer_idx as u8;
                self.modal_voice_art[slot_idx] = art;
                self.modal_voices[slot_idx].trigger(
                    note,
                    vel,
                    unbent_hz,
                    bend_mult,
                    expr_drive,
                    bright_off,
                    damp_scale,
                    atk,
                    rel,
                    has_ir,
                    &self.patch.layers[layer_idx].modal,
                );
                if let Some(pan) = pan_override {
                    self.modal_voices[slot_idx].set_pan(pan);
                }
            }
        }
    }

    /// Releases a MIDI note (`note: 0..=127`), respecting CC64 Sustain Pedal. Zero heap allocations!
    pub fn note_off(&mut self, note: u8, macros: &DspMacroParams) {
        let note = note.min(127);
        if let Some(ks) = self.find_keyswitch(note, macros.keyswitch_offset) {
            if ks.momentary && ks.mode == ArticulationMode::PercChoke {
                self.choke_held = false;
                for v in self.vk_plate_voices.iter_mut() {
                    if v.active {
                        v.set_choke(false);
                    }
                }
                for v in self.rim_voices.iter_mut() {
                    if v.active {
                        v.set_choke(false);
                    }
                }
            }
            return;
        }
        self.mark_key_up(note);

        if self.sequencer_cfg.enabled {
            let fallback_held = if self.held_keys_hi != 0 {
                Some(64 + (63 - self.held_keys_hi.leading_zeros()) as u8)
            } else if self.held_keys_lo != 0 {
                Some((63 - self.held_keys_lo.leading_zeros()) as u8)
            } else {
                None
            };
            let mut offs = [0u8; 8];
            let n_off = self
                .gesture_scheduler
                .seq_note_off(note, fallback_held, &mut offs);
            for &o in &offs[..n_off] {
                self.release_note_layers(o, macros);
            }
        }
        self.release_note_layers(note, macros);
    }

    fn release_note_layers(&mut self, note: u8, macros: &DspMacroParams) {
        let rel = macros.release_sec.clamp(0.008, 5.5);
        for v in self.wind_voices.iter_mut() {
            if v.active && !v.releasing && v.note == note {
                if self.sustain_pedal {
                    v.sustained_by_pedal = true;
                } else {
                    v.release(rel);
                }
            }
        }
        for v in self.bowed_voices.iter_mut() {
            if v.active && !v.releasing && v.note == note {
                if self.sustain_pedal {
                    v.sustained_by_pedal = true;
                } else {
                    v.release(rel);
                }
            }
        }
        for v in self.modal_voices.iter_mut() {
            if v.active && !v.releasing && v.note == note {
                if self.sustain_pedal {
                    v.sustained_by_pedal = true;
                } else {
                    v.release(rel);
                }
            }
        }
        for v in self.rim_voices.iter_mut() {
            if v.active && v.held && v.note == note && !self.sustain_pedal {
                v.release();
            }
        }
    }

    /// Sets normalized MIDI pitch bend in `[-1.0, +1.0]`.
    pub fn set_pitch_bend(&mut self, bend_norm: f32) {
        if bend_norm.is_finite() {
            self.pitch_bend_norm = bend_norm.clamp(-1.0, 1.0);
        }
    }

    /// Handles MIDI Control Change (`cc: 0..=127`, `value_norm: 0.0..=1.0`). Zero heap allocations!
    pub fn control_change(&mut self, cc: u8, value_norm: f32, macros: &DspMacroParams) {
        let val = if value_norm.is_finite() {
            value_norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match cc {
            1 => {
                self.cc1_mod_wheel = val;
                let expr = (0.5 + val * 0.85) * (0.35 + 0.65 * self.cc11_expression);
                for v in self.rim_voices.iter_mut() {
                    if v.active && v.held {
                        v.set_expression(expr);
                    }
                }
            }
            2 => {
                self.cc2_breath = Some(val);
            }
            11 => {
                self.cc11_expression = val;
                let expr = (0.5 + self.cc1_mod_wheel * 0.85) * (0.35 + 0.65 * val);
                for v in self.rim_voices.iter_mut() {
                    if v.active && v.held {
                        v.set_expression(expr);
                    }
                }
            }
            64 => {
                let down = val >= 0.5;
                let was_down = self.sustain_pedal;
                self.sustain_pedal = down;
                if was_down && !down {
                    let rel = macros.release_sec.clamp(0.008, 5.5);
                    for i in 0..MAX_POLYPHONY {
                        let note_w = self.wind_voices[i].note;
                        if self.wind_voices[i].active
                            && self.wind_voices[i].sustained_by_pedal
                            && !self.is_key_down(note_w)
                        {
                            self.wind_voices[i].sustained_by_pedal = false;
                            self.wind_voices[i].release(rel);
                        }
                        let note_b = self.bowed_voices[i].note;
                        if self.bowed_voices[i].active
                            && self.bowed_voices[i].sustained_by_pedal
                            && !self.is_key_down(note_b)
                        {
                            self.bowed_voices[i].sustained_by_pedal = false;
                            self.bowed_voices[i].release(rel);
                        }
                        let note_m = self.modal_voices[i].note;
                        if self.modal_voices[i].active
                            && self.modal_voices[i].sustained_by_pedal
                            && !self.is_key_down(note_m)
                        {
                            self.modal_voices[i].sustained_by_pedal = false;
                            self.modal_voices[i].release(rel);
                        }
                    }
                }
            }
            120 => {
                for v in self.wind_voices.iter_mut() {
                    v.reset();
                }
                for v in self.bowed_voices.iter_mut() {
                    v.reset();
                }
                for v in self.modal_voices.iter_mut() {
                    v.reset();
                }
                for v in self.vk_plate_voices.iter_mut() {
                    v.reset();
                }
                for v in self.drum_voices.iter_mut() {
                    v.reset();
                }
                for v in self.rim_voices.iter_mut() {
                    v.reset();
                }
                for bus in self.bridge_buses.iter_mut() {
                    bus.clear();
                }
                for conv in self.body_convolvers.iter_mut() {
                    conv.reset();
                }
                self.gesture_scheduler.reset();
                self.choke_held = false;
                self.held_keys_lo = 0;
                self.held_keys_hi = 0;
                self.sustain_pedal = false;
            }
            123 => {
                self.gesture_scheduler.reset();
                self.held_keys_lo = 0;
                self.held_keys_hi = 0;
                self.sustain_pedal = false;
                let rel = macros.release_sec.clamp(0.010, 0.25);
                for v in self.wind_voices.iter_mut() {
                    if v.active {
                        v.sustained_by_pedal = false;
                        v.release(rel);
                    }
                }
                for v in self.bowed_voices.iter_mut() {
                    if v.active {
                        v.sustained_by_pedal = false;
                        v.release(rel);
                    }
                }
                for v in self.modal_voices.iter_mut() {
                    if v.active {
                        v.sustained_by_pedal = false;
                        v.release(rel);
                    }
                }
                for v in self.vk_plate_voices.iter_mut() {
                    if v.active {
                        v.set_choke(true);
                    }
                }
                for v in self.drum_voices.iter_mut() {
                    if v.active {
                        v.release(rel);
                    }
                }
                for v in self.rim_voices.iter_mut() {
                    if v.active {
                        v.release();
                    }
                }
            }
            _ => {}
        }
    }

    fn select_wind_voice_slot(&self, note: u8, layer_idx: u8) -> usize {
        for (i, v) in self.wind_voices.iter().enumerate() {
            if v.active && v.note == note && self.wind_voice_layer[i] == layer_idx {
                return i;
            }
        }
        for (i, v) in self.wind_voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        let mut best_releasing: Option<(usize, f32)> = None;
        for (i, v) in self.wind_voices.iter().enumerate() {
            if v.releasing {
                let lvl = v.current_envelope_level();
                if best_releasing.is_none_or(|(_, b)| lvl < b) {
                    best_releasing = Some((i, lvl));
                }
            }
        }
        if let Some((idx, _)) = best_releasing {
            return idx;
        }
        self.wind_voices
            .iter()
            .enumerate()
            .max_by_key(|(_, v)| v.age_samples)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn select_bowed_voice_slot(&self, note: u8, layer_idx: u8) -> usize {
        for (i, v) in self.bowed_voices.iter().enumerate() {
            if v.active && v.note == note && self.bowed_voice_layer[i] == layer_idx {
                return i;
            }
        }
        for (i, v) in self.bowed_voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        let mut best_releasing: Option<(usize, f32)> = None;
        for (i, v) in self.bowed_voices.iter().enumerate() {
            if v.releasing {
                let lvl = v.current_envelope_level();
                if best_releasing.is_none_or(|(_, b)| lvl < b) {
                    best_releasing = Some((i, lvl));
                }
            }
        }
        if let Some((idx, _)) = best_releasing {
            return idx;
        }
        self.bowed_voices
            .iter()
            .enumerate()
            .max_by_key(|(_, v)| v.age_samples)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn select_bowed_voice_slot_excluding(&self, _note: u8, _layer_idx: u8, exclude: &[usize]) -> usize {
        for (i, v) in self.bowed_voices.iter().enumerate() {
            if !v.active && !exclude.contains(&i) {
                return i;
            }
        }
        let mut best_releasing: Option<(usize, f32)> = None;
        for (i, v) in self.bowed_voices.iter().enumerate() {
            if v.releasing && !exclude.contains(&i) {
                let lvl = v.current_envelope_level();
                if best_releasing.is_none_or(|(_, b)| lvl < b) {
                    best_releasing = Some((i, lvl));
                }
            }
        }
        if let Some((idx, _)) = best_releasing {
            return idx;
        }
        self.bowed_voices
            .iter()
            .enumerate()
            .filter(|(i, _)| !exclude.contains(i))
            .max_by_key(|(_, v)| v.age_samples)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn select_modal_voice_slot(&self, note: u8, layer_idx: u8) -> usize {
        for (i, v) in self.modal_voices.iter().enumerate() {
            if v.active && v.note == note && self.modal_voice_layer[i] == layer_idx {
                return i;
            }
        }
        for (i, v) in self.modal_voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        let mut best_releasing: Option<(usize, f32)> = None;
        for (i, v) in self.modal_voices.iter().enumerate() {
            if v.releasing {
                let lvl = v.current_envelope_level();
                if best_releasing.is_none_or(|(_, b)| lvl < b) {
                    best_releasing = Some((i, lvl));
                }
            }
        }
        if let Some((idx, _)) = best_releasing {
            return idx;
        }
        self.modal_voices
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.current_envelope_level()
                    .partial_cmp(&b.current_envelope_level())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn select_vk_plate_voice_slot(&self, note: u8, layer_idx: u8) -> usize {
        for (i, v) in self.vk_plate_voices.iter().enumerate() {
            if v.active && v.note == note && self.vk_plate_voice_layer[i] == layer_idx {
                return i;
            }
        }
        for (i, v) in self.vk_plate_voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        self.vk_plate_voices
            .iter()
            .enumerate()
            .max_by_key(|(_, v)| v.age_samples)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn select_drum_voice_slot(&self, note: u8, layer_idx: u8) -> usize {
        for (i, v) in self.drum_voices.iter().enumerate() {
            if v.active && v.note == note && self.drum_voice_layer[i] == layer_idx {
                return i;
            }
        }
        for (i, v) in self.drum_voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        self.drum_voices
            .iter()
            .enumerate()
            .max_by_key(|(_, v)| v.age_samples)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn select_rim_voice_slot(&self, note: u8, layer_idx: u8) -> usize {
        for (i, v) in self.rim_voices.iter().enumerate() {
            if v.active && v.note == note && self.rim_voice_layer[i] == layer_idx {
                return i;
            }
        }
        for (i, v) in self.rim_voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        self.rim_voices
            .iter()
            .enumerate()
            .max_by_key(|(_, v)| v.age_samples)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Renders `out_l.len()` stereo samples into `out_l` and `out_r` (overwriting them).
    /// Performs ZERO heap allocations.
    pub fn process_block(
        &mut self,
        out_l: &mut [f32],
        out_r: &mut [f32],
        macros: &DspMacroParams,
    ) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }

        if macros.keyswitch_offset.is_none() && self.choke_held {
            self.choke_held = false;
            for v in self.vk_plate_voices.iter_mut() {
                if v.active {
                    v.set_choke(false);
                }
            }
        }

        let sr = self.sample_rate;
        self.master_gain_smoother
            .set_target(macros.master_gain.clamp(0.0, 2.5), 0.008, sr);

        let bend_semis =
            self.pitch_bend_norm * macros.pitch_bend_range_semitones.clamp(0.0, 24.0);
        let bend_mult = 2.0_f32.powf(bend_semis * (1.0 / 12.0));
        let eff_vibrato = (macros.vibrato_depth + 0.75 * self.cc1_mod_wheel).clamp(0.0, 1.5);
        let vib_rate = macros.vibrato_rate_hz.clamp(0.5, 14.0);

        let mut max_drive_metric = 0.0_f32;
        for i in 0..MAX_POLYPHONY {
            if self.wind_voices[i].active {
                let li = (self.wind_voice_layer[i] as usize).min(MAX_LAYERS - 1);
                let (l_drive, l_bright, l_damp, l_vib, _, _, _) = self.layer_macros(li, macros);
                let l = &self.patch.layers[li];
                let art = self.wind_voice_art[i];
                let note = self.wind_voices[i].note;
                let vel = self.wind_voices[i].velocity;
                let layer_semis = l.transpose_semitones as f32 + l.detune_cents * 0.01;
                let target_hz = midi_note_to_hz(note, bend_semis + layer_semis);
                let mut breath_kpa = self.effective_wind_breath_kpa_for(&l.wind, vel, l_drive);
                if art == ArticulationMode::WindSoft {
                    breath_kpa *= 0.62;
                } else if art == ArticulationMode::WindOverblow {
                    breath_kpa = (breath_kpa * 1.38).min(6.5);
                }
                if !self.wind_voices[i].releasing && breath_kpa > max_drive_metric {
                    max_drive_metric = breath_kpa;
                }
                let mut eff_emb = (l_bright + 0.25 * self.cc1_mod_wheel).clamp(-1.0, 1.25);
                if art == ArticulationMode::WindMuted {
                    eff_emb = (eff_emb - 0.55).clamp(-1.0, 1.25);
                } else if art == ArticulationMode::WindOverblow {
                    eff_emb = (eff_emb + 0.48).clamp(-1.0, 1.25);
                }
                self.wind_voices[i].set_vibrato_rate(vib_rate);
                self.wind_voices[i].update_continuous(
                    target_hz,
                    breath_kpa,
                    eff_emb,
                    l_damp,
                    l_vib,
                    l.has_body_ir(),
                    &l.wind,
                );
            }
            if self.bowed_voices[i].active {
                let li = (self.bowed_voice_layer[i] as usize).min(MAX_LAYERS - 1);
                let (l_drive, l_bright, l_damp, l_vib, _, _, _) = self.layer_macros(li, macros);
                let l = &self.patch.layers[li];
                let art = self.bowed_voice_art[i];
                let note = self.bowed_voices[i].note;
                let vel = self.bowed_voices[i].velocity;
                let layer_semis = l.transpose_semitones as f32 + l.detune_cents * 0.01;
                let target_hz = midi_note_to_hz(note, bend_semis + layer_semis)
                    * self.bowed_voices[i].unison_pitch_mult;
                let v_bow = self.effective_bow_velocity_mps_for(&l.bowed, vel);
                let f_bow = map_drive_to_bow_force(l.bowed.default_bow_force_n, l_drive);
                let bow_emb = (l_bright + 0.20 * self.cc1_mod_wheel).clamp(-1.0, 1.25);
                let mut beta = map_macro_to_bow_beta(l.bowed.bow_beta, bow_emb);
                if art == ArticulationMode::SulPonticello {
                    beta = (beta * 0.45).clamp(0.032, 0.065);
                } else if art == ArticulationMode::SulTasto {
                    beta = (beta * 2.2).clamp(0.18, 0.34);
                }
                if !self.bowed_voices[i].releasing && f_bow > max_drive_metric {
                    max_drive_metric = f_bow;
                }
                self.bowed_voices[i].set_vibrato_rate(vib_rate);
                self.bowed_voices[i].update_continuous(
                    target_hz,
                    v_bow,
                    f_bow,
                    beta,
                    l_damp,
                    l_vib,
                    l.has_body_ir(),
                );
            }
            if self.modal_voices[i].active {
                self.modal_voices[i].set_vibrato_rate(vib_rate);
            }
        }
        self.last_breath_kpa = max_drive_metric;

        // Precompute constant-power pan & gain per layer once per block
        let mut layer_gain_l = [0.0_f32; MAX_LAYERS];
        let mut layer_gain_r = [0.0_f32; MAX_LAYERS];
        let mut layer_has_ir = [false; MAX_LAYERS];
        for li in 0..MAX_LAYERS {
            let l = &self.patch.layers[li];
            let vol = if self.layer_is_audible(li) {
                (l.volume * macros.layer_vols[li]).clamp(0.0, 2.5)
            } else {
                0.0
            };
            let pan_rad = (l.pan.clamp(-1.0, 1.0) * 0.5 + 0.5) * std::f32::consts::FRAC_PI_2;
            layer_gain_l[li] = vol * pan_rad.cos() * std::f32::consts::SQRT_2;
            layer_gain_r[li] = vol * pan_rad.sin() * std::f32::consts::SQRT_2;
            layer_has_ir[li] = l.has_body_ir();
        }

        let mut fx_params = macros.fx;
        fx_params.reverb_mix = macros.reverb_mix.clamp(0.0, 1.0);
        let mut peak_l = 0.0_f32;
        let mut peak_r = 0.0_f32;

        let eff_bpm = self.effective_bpm();
        let mut sched_trigs = [ScheduledTrigger {
            note: 0,
            midi_pitch: 0.0,
            velocity: 0.0,
            pan_override: None,
            accented: false,
        }; 8];
        let mut sched_offs = [0u8; 8];

        for n in 0..frames {
            if self.gesture_scheduler.has_active_work() {
                let (nt, no) = self.gesture_scheduler.tick_sample(
                    sr as f64,
                    eff_bpm,
                    &self.sequencer_cfg,
                    &mut sched_trigs,
                    &mut sched_offs,
                );
                for &o in &sched_offs[..no] {
                    self.release_note_layers(o, macros);
                }
                for trig in &sched_trigs[..nt] {
                    self.trigger_note_layers(
                        trig.note,
                        trig.midi_pitch,
                        trig.velocity,
                        trig.pan_override,
                        trig.accented,
                        macros,
                    );
                }
            }

            let mut dry_l = [0.0_f32; MAX_LAYERS];
            let mut dry_r = [0.0_f32; MAX_LAYERS];
            let mut send_l = [0.0_f32; MAX_LAYERS];
            let mut send_r = [0.0_f32; MAX_LAYERS];

            for bus in self.bridge_buses.iter_mut() {
                bus.advance_sample();
            }

            for i in 0..MAX_POLYPHONY {
                if self.wind_voices[i].active {
                    let li = (self.wind_voice_layer[i] as usize).min(MAX_LAYERS - 1);
                    let (dl, dr, sl, sr_s) = self.wind_voices[i].render_sample();
                    dry_l[li] += dl;
                    dry_r[li] += dr;
                    send_l[li] += sl;
                    send_r[li] += sr_s;
                }
                if self.bowed_voices[i].active {
                    let li = (self.bowed_voice_layer[i] as usize).min(MAX_LAYERS - 1);
                    let (dl, dr, sl, sr_s) =
                        self.bowed_voices[i].render_sample(0, &mut self.bridge_buses[li]);
                    dry_l[li] += dl;
                    dry_r[li] += dr;
                    send_l[li] += sl;
                    send_r[li] += sr_s;
                }
                if self.modal_voices[i].active {
                    let li = (self.modal_voice_layer[i] as usize).min(MAX_LAYERS - 1);
                    let (dl, dr, sl, sr_s) =
                        self.modal_voices[i].render_sample(bend_mult, eff_vibrato);
                    dry_l[li] += dl;
                    dry_r[li] += dr;
                    send_l[li] += sl;
                    send_r[li] += sr_s;
                }
            }
            for i in 0..MAX_VK_VOICES {
                if self.vk_plate_voices[i].active {
                    let li = (self.vk_plate_voice_layer[i] as usize).min(MAX_LAYERS - 1);
                    let (dl, dr) = self.vk_plate_voices[i].render_sample();
                    dry_l[li] += dl;
                    dry_r[li] += dr;
                    if layer_has_ir[li] {
                        send_l[li] += dl * 0.35;
                        send_r[li] += dr * 0.35;
                    }
                }
            }
            for i in 0..MAX_DRUM_VOICES {
                if self.drum_voices[i].active {
                    let li = (self.drum_voice_layer[i] as usize).min(MAX_LAYERS - 1);
                    let (dl, dr) = self.drum_voices[i].render_sample();
                    dry_l[li] += dl;
                    dry_r[li] += dr;
                    if layer_has_ir[li] {
                        send_l[li] += dl * 0.35;
                        send_r[li] += dr * 0.35;
                    }
                }
            }
            for i in 0..MAX_RIM_VOICES {
                if self.rim_voices[i].active {
                    let li = (self.rim_voice_layer[i] as usize).min(MAX_LAYERS - 1);
                    let (dl, dr) = self.rim_voices[i].render_sample();
                    dry_l[li] += dl;
                    dry_r[li] += dr;
                    if layer_has_ir[li] {
                        send_l[li] += dl * 0.45;
                        send_r[li] += dr * 0.45;
                    }
                }
            }

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            for li in 0..MAX_LAYERS {
                // Always tick BodyConvolver so 12ms fade-outs complete cleanly when switching to a non-IR preset!
                let (cl, cr) = self.body_convolvers[li].process_stereo(send_l[li], send_r[li]);
                sum_l += (dry_l[li] + cl) * layer_gain_l[li];
                sum_r += (dry_r[li] + cr) * layer_gain_r[li];
            }
            if self.mech_click.active {
                let mc = self.mech_click.render_sample();
                sum_l += mc;
                sum_r += mc;
            }

            // Mesh shared master presence shelf (+2.4 dB @ 1850 Hz, Q = 0.85) before Global FX Rack
            let (pres_l, pres_r) = self.fx_rack.process_master_presence(sum_l, sum_r);

            // Global Master FX Rack (Distortion -> Chorus -> Compressor -> Delay -> Reverb+Shimmer -> Widener)
            let (wet_l, wet_r) = self.fx_rack.process_stereo(pres_l, pres_r, &fx_params);

            let g = self.master_gain_smoother.next_sample();
            let final_l = soft_master_limit(wet_l * g);
            let final_r = soft_master_limit(wet_r * g);

            out_l[n] = final_l;
            out_r[n] = final_r;

            peak_l = peak_l.max(final_l.abs());
            peak_r = peak_r.max(final_r.abs());
        }

        self.last_peak_l = peak_l.max(self.last_peak_l * 0.85);
        self.last_peak_r = peak_r.max(self.last_peak_r * 0.85);
    }

    /// Returns a lock-free telemetry snapshot for UI meters & active keyboard display.
    pub fn telemetry(&self) -> DspTelemetry {
        let mut lo = 0_u64;
        let mut hi = 0_u64;
        let mut active_count = 0_u32;

        for v in self.wind_voices.iter() {
            if v.active {
                active_count += 1;
                if !v.releasing {
                    if v.note < 64 {
                        lo |= 1_u64 << v.note;
                    } else if v.note < 128 {
                        hi |= 1_u64 << (v.note - 64);
                    }
                }
            }
        }
        for v in self.bowed_voices.iter() {
            if v.active {
                active_count += 1;
                if !v.releasing {
                    if v.note < 64 {
                        lo |= 1_u64 << v.note;
                    } else if v.note < 128 {
                        hi |= 1_u64 << (v.note - 64);
                    }
                }
            }
        }
        for v in self.modal_voices.iter() {
            if v.active {
                active_count += 1;
                if !v.releasing && v.current_envelope_level() > 1.0e-3 {
                    if v.note < 64 {
                        lo |= 1_u64 << v.note;
                    } else if v.note < 128 {
                        hi |= 1_u64 << (v.note - 64);
                    }
                }
            }
        }
        for v in self.vk_plate_voices.iter() {
            if v.active {
                active_count += 1;
                if !v.releasing {
                    if v.note < 64 {
                        lo |= 1_u64 << v.note;
                    } else if v.note < 128 {
                        hi |= 1_u64 << (v.note - 64);
                    }
                }
            }
        }
        for v in self.drum_voices.iter() {
            if v.active {
                active_count += 1;
                if !v.releasing {
                    if v.note < 64 {
                        lo |= 1_u64 << v.note;
                    } else if v.note < 128 {
                        hi |= 1_u64 << (v.note - 64);
                    }
                }
            }
        }
        for v in self.rim_voices.iter() {
            if v.active {
                active_count += 1;
                if v.held {
                    if v.note < 64 {
                        lo |= 1_u64 << v.note;
                    } else if v.note < 128 {
                        hi |= 1_u64 << (v.note - 64);
                    }
                }
            }
        }

        DspTelemetry {
            active_notes_lo: lo,
            active_notes_hi: hi,
            active_voice_count: active_count,
            last_note: self.last_note,
            last_velocity: self.last_velocity,
            current_breath_kpa: self.last_breath_kpa,
            peak_l: self.last_peak_l,
            peak_r: self.last_peak_r,
            active_articulation: self.active_articulation,
            comp_gr_db: self.fx_rack.comp_gain_reduction_db(),
            sequencer_playhead: self.gesture_scheduler.current_playhead(),
        }
    }
}

#[inline(always)]
fn soft_master_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        let excess = ax - 0.85;
        let compressed = 0.85 + 0.15 * (excess / 0.15).tanh();
        compressed.copysign(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn dtft_magnitude_at(signal: &[f32], freq_hz: f32, sample_rate: f32) -> f32 {
        let n = signal.len();
        if n < 8 {
            return 0.0;
        }
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let sr = sample_rate as f64;
        let f = freq_hz as f64;
        let n_minus_1 = (n - 1) as f64;
        for (i, &s) in signal.iter().enumerate() {
            let hann =
                0.5 * (1.0 - (2.0 * std::f64::consts::PI * (i as f64) / n_minus_1).cos());
            let w = (s as f64) * hann;
            let phase = 2.0 * std::f64::consts::PI * f * (i as f64) / sr;
            re += w * phase.cos();
            im -= w * phase.sin();
        }
        ((re * re + im * im).sqrt() / (n as f64)) as f32
    }

    fn find_peak_frequency(signal: &[f32], sample_rate: f32, f_lo: f32, f_hi: f32) -> f32 {
        let mut best_f = f_lo;
        let mut best_mag = -1.0_f32;
        let mut f = f_lo;
        while f <= f_hi {
            let mag = dtft_magnitude_at(signal, f, sample_rate);
            if mag > best_mag {
                best_mag = mag;
                best_f = f;
            }
            f += 0.25;
        }
        best_f
    }

    fn synthesize_cello_body_ir_48k() -> Vec<f32> {
        let mut ir = vec![0.0_f32; 4096];
        for (i, s) in ir.iter_mut().enumerate() {
            let t = i as f32 / 48_000.0;
            let env_air = (-t / 0.026).exp() * (1.0 - (-t / 0.0012).exp());
            let env_wood = (-t / 0.016).exp();
            let env_bh = (-t / 0.0065).exp();
            let tail_win = if i >= 3712 {
                let u = (i - 3712) as f32 / 384.0;
                0.5 * (1.0 + (std::f32::consts::PI * u).cos())
            } else {
                1.0
            };
            let raw = 0.055 * env_air * (TAU * 98.0 * t).sin()
                + 0.042 * env_wood * (TAU * 192.0 * t + 0.3).sin()
                + 0.026 * env_wood * (TAU * 310.0 * t + 1.1).sin()
                + 0.022 * env_bh * (TAU * 2150.0 * t).sin();
            *s = raw * tail_win;
        }
        ir
    }

    fn render_seconds(
        engine: &mut DspEngine,
        seconds: f32,
        macros: &DspMacroParams,
    ) -> (Vec<f32>, Vec<f32>) {
        let total_frames = (seconds * engine.sample_rate()).round() as usize;
        let mut out_l = vec![0.0_f32; total_frames];
        let mut out_r = vec![0.0_f32; total_frames];
        let block = 128;
        let mut offset = 0;
        while offset < total_frames {
            let end = (offset + block).min(total_frames);
            engine.process_block(&mut out_l[offset..end], &mut out_r[offset..end], macros);
            offset = end;
        }
        (out_l, out_r)
    }

    #[test]
    fn all_instrument_families_including_bowed_and_whoopee_produce_clean_click_free_audio() {
        let cello_ir = synthesize_cello_body_ir_48k();
        let patches = [
            ("clarinet_reed", ActiveDspPatch::clarinet()),
            ("brass_lip", ActiveDspPatch::brass_cornet()),
            ("flute_jet", ActiveDspPatch::concert_flute()),
            (
                "cremonese_cello_ir",
                ActiveDspPatch::cremonese_cello().with_body_ir(&cello_ir, 48_000.0, 1.22, 0xCE110),
            ),
            ("arched_bar", ActiveDspPatch::marimba()),
            ("plate", ActiveDspPatch::metallophone_plate()),
            (
                "plucked_string_ir",
                ActiveDspPatch::plucked_string().with_body_ir(&cello_ir, 48_000.0, 1.15, 0x17FE),
            ),
            ("whoopee_flatulophone", ActiveDspPatch::whoopee_flatulophone()),
        ];

        for &(label, ref patch) in &patches {
            for &sr in &[44_100.0_f32, 48_000.0, 96_000.0] {
                let mut engine = DspEngine::new();
                engine.initialize(sr);
                engine.set_patch(patch.clone());

                let macros = DspMacroParams {
                    release_sec: 0.08,
                    ..DspMacroParams::default()
                };

                let test_note = if label.starts_with("whoopee") || label.starts_with("cremonese") {
                    45 // A2 = 110 Hz (idiomatic cello/whoopee baritone register)
                } else {
                    69 // A4 = 440 Hz
                };

                engine.note_on(test_note, 0.85, &macros);
                let (sustain_l, sustain_r) = render_seconds(&mut engine, 0.35, &macros);

                let mut max_amp = 0.0_f32;
                let mut max_step_delta = 0.0_f32;
                let mut prev = 0.0_f32;
                for i in 0..sustain_l.len() {
                    let l = sustain_l[i];
                    let r = sustain_r[i];
                    assert!(l.is_finite() && r.is_finite(), "{label} NaN/Inf at sr={sr}");
                    max_amp = max_amp.max(l.abs()).max(r.abs());
                    let step = (l - prev).abs();
                    if step > max_step_delta {
                        max_step_delta = step;
                    }
                    prev = l;
                }
                assert!(
                    max_amp > 0.015,
                    "{label} at sr={sr} was too quiet: max_amp={max_amp}"
                );
                assert!(
                    sustain_l[0].abs() < 0.05 && max_step_delta < 0.45,
                    "{label} at sr={sr} had click step: s0={}, max_step={max_step_delta}",
                    sustain_l[0]
                );

                engine.note_off(test_note, &macros);
                let (rel_l, rel_r) = render_seconds(&mut engine, 2.2, &macros);
                let tail_window = 512.min(rel_l.len());
                let mut tail_peak = 0.0_f32;
                for i in (rel_l.len() - tail_window)..rel_l.len() {
                    assert!(rel_l[i].is_finite() && rel_r[i].is_finite());
                    tail_peak = tail_peak.max(rel_l[i].abs()).max(rel_r[i].abs());
                }
                assert!(
                    tail_peak < 5.0e-4,
                    "{label} at sr={sr} did not decay after NoteOff: tail_peak={tail_peak}"
                );
            }
        }
    }

    #[test]
    fn bowed_cello_open_strings_c2_g2_a3_pitch_accuracy_and_schelleng_regimes() {
        let sr = 48_000.0;
        let cello_ir = synthesize_cello_body_ir_48k();
        let cello_patch =
            ActiveDspPatch::cremonese_cello().with_body_ir(&cello_ir, 48_000.0, 1.22, 0x0CE1_1044);

        let macros = DspMacroParams {
            vibrato_depth: 0.0,
            reverb_mix: 0.0,
            ..DspMacroParams::default()
        };

        // Verify concert cello open strings: C2 (MIDI 36 = 65.41 Hz), G2 (MIDI 43 = 98.00 Hz), A3 (MIDI 57 = 220.00 Hz), A4 (MIDI 69 = 440.00 Hz)
        for &(note, expected_hz) in &[(36_u8, 65.41_f32), (43, 98.00), (57, 220.00), (69, 440.00)] {
            let mut engine = DspEngine::new();
            engine.initialize(sr);
            engine.set_patch(cello_patch.clone());
            engine.note_on(note, 0.85, &macros);
            let (buf, _) = render_seconds(&mut engine, 0.55, &macros);
            let steady = &buf[(0.08 * sr) as usize..(0.52 * sr) as usize];
            let pk = find_peak_frequency(steady, sr, expected_hz - 6.0, expected_hz + 6.0);
            assert!(
                (pk - expected_hz).abs() <= 1.2,
                "Bowed Cello MIDI {note} expected {expected_hz:.2} Hz, got {pk:.2} Hz"
            );
        }

        // Verify Schelleng bow-force regimes (`Flautando` -> `Helmholtz` -> `Raucous`) via `breath_drive` macro!
        let mut engine = DspEngine::new();
        engine.initialize(sr);
        engine.set_patch(cello_patch);

        let flaut_macros = DspMacroParams {
            breath_drive: 0.24,
            ..macros
        };
        engine.note_on(43, 0.85, &flaut_macros);
        assert_eq!(engine.bowed_voices[0].last_regime, BowedRegime::Flautando);

        let helm_macros = DspMacroParams {
            breath_drive: 1.0,
            ..macros
        };
        engine.note_on(43, 0.85, &helm_macros);
        assert_eq!(engine.bowed_voices[0].last_regime, BowedRegime::Helmholtz);

        let rauc_macros = DspMacroParams {
            breath_drive: 1.95,
            ..macros
        };
        engine.note_on(43, 0.85, &rauc_macros);
        assert_eq!(engine.bowed_voices[0].last_regime, BowedRegime::Raucous);
    }

    #[test]
    fn whoopee_flatulophone_plays_pitched_rosenberg_squelch_melodies() {
        let sr = 48_000.0;
        let mut engine = DspEngine::new();
        engine.initialize(sr);
        engine.set_patch(ActiveDspPatch::whoopee_flatulophone());

        // 1. With vibrato/flutter at 0.0, MIDI notes lock to exact concert pitch (`C2 = 65.41 Hz`, `C3 = 130.81 Hz`, `C4 = 261.63 Hz`)
        let steady_macros = DspMacroParams {
            vibrato_depth: 0.0,
            reverb_mix: 0.0,
            ..DspMacroParams::default()
        };
        for &(note, expected_hz) in &[(36_u8, 65.41_f32), (48, 130.81), (60, 261.63)] {
            engine.reset();
            engine.note_on(note, 0.90, &steady_macros);
            let (buf, _) = render_seconds(&mut engine, 0.50, &steady_macros);
            let steady = &buf[(0.06 * sr) as usize..(0.46 * sr) as usize];
            let pk = find_peak_frequency(steady, sr, expected_hz - 5.0, expected_hz + 5.0);
            assert!(
                (pk - expected_hz).abs() <= 1.2,
                "Whoopee MIDI {note} expected {expected_hz:.2} Hz, got {pk:.2} Hz"
            );
            // Rich Rosenberg saw-pulse harmonics: H2 & H3 must carry substantial energy!
            let h1 = dtft_magnitude_at(steady, expected_hz, sr);
            let h2 = dtft_magnitude_at(steady, expected_hz * 2.0, sr);
            let h3 = dtft_magnitude_at(steady, expected_hz * 3.0, sr);
            assert!(
                h2 > h1 * 0.25 && h3 > h1 * 0.15,
                "Whoopee Rosenberg saw-pulse should have strong H2/H3 buzz (h1={h1}, h2={h2}, h3={h3})"
            );
        }

        // 2. With default `vibrato_depth = 0.20`, lip flutter + formant squelch produces lively modulation without clipping
        engine.reset();
        let live_macros = DspMacroParams::default();
        engine.note_on(40, 0.92, &live_macros);
        let (l, r) = render_seconds(&mut engine, 0.40, &live_macros);
        assert!(l.iter().chain(r.iter()).all(|x| x.is_finite() && x.abs() <= 1.0));
    }

    #[test]
    fn concert_pitch_accuracy_a4_440hz_and_c4_261_63hz_across_all_families() {
        let patches = [
            ("clarinet_reed", ActiveDspPatch::clarinet()),
            ("brass_lip", ActiveDspPatch::brass_cornet()),
            ("flute_jet", ActiveDspPatch::concert_flute()),
            ("bowed_cello", ActiveDspPatch::cremonese_cello()),
            ("marimba", ActiveDspPatch::marimba()),
            ("plucked_string", ActiveDspPatch::plucked_string()),
            ("whoopee_flatulophone", ActiveDspPatch::whoopee_flatulophone()),
        ];

        let sr = 48_000.0;
        let macros = DspMacroParams {
            vibrato_depth: 0.0,
            reverb_mix: 0.0,
            ..DspMacroParams::default()
        };

        for &(label, ref patch) in &patches {
            let mut engine = DspEngine::new();
            engine.initialize(sr);
            engine.set_patch(patch.clone());
            engine.note_on(69, 0.85, &macros);
            let (buf_a4, _) = render_seconds(&mut engine, 0.45, &macros);
            let steady_a4 = &buf_a4[(0.05 * sr) as usize..(0.42 * sr) as usize];
            let peak_a4 = find_peak_frequency(steady_a4, sr, 430.0, 450.0);
            assert!(
                (peak_a4 - 440.0).abs() <= 1.5,
                "{label} A4 (MIDI 69) expected ~440.0 Hz, got {peak_a4:.2} Hz"
            );

            engine.reset();
            engine.note_on(60, 0.85, &macros);
            let (buf_c4, _) = render_seconds(&mut engine, 0.45, &macros);
            let steady_c4 = &buf_c4[(0.05 * sr) as usize..(0.42 * sr) as usize];
            let peak_c4 = find_peak_frequency(steady_c4, sr, 254.0, 270.0);
            assert!(
                (peak_c4 - 261.63).abs() <= 1.5,
                "{label} C4 (MIDI 60) expected ~261.63 Hz, got {peak_c4:.2} Hz"
            );
        }
    }

    #[test]
    fn nyquist_safety_high_midi_note_108_has_zero_aliasing_above_0_48_sr() {
        let patches = [
            ("clarinet_reed", ActiveDspPatch::clarinet()),
            ("brass_lip", ActiveDspPatch::brass_cornet()),
            ("bowed_cello", ActiveDspPatch::cremonese_cello()),
            ("metallophone_plate", ActiveDspPatch::metallophone_plate()),
            ("plucked_string", ActiveDspPatch::plucked_string()),
            ("whoopee_flatulophone", ActiveDspPatch::whoopee_flatulophone()),
        ];

        for &sr in &[44_100.0_f32, 48_000.0] {
            let macros = DspMacroParams {
                vibrato_depth: 0.0,
                reverb_mix: 0.0,
                ..DspMacroParams::default()
            };

            for &(label, ref patch) in &patches {
                let mut engine = DspEngine::new();
                engine.initialize(sr);
                engine.set_patch(patch.clone());

                engine.note_on(108, 0.90, &macros);
                let (buf, _) = render_seconds(&mut engine, 0.28, &macros);
                let steady = &buf[(0.04 * sr) as usize..(0.26 * sr) as usize];

                let fund_peak_hz = find_peak_frequency(steady, sr, 4150.0, 4225.0);
                let fund_mag = dtft_magnitude_at(steady, fund_peak_hz, sr);
                assert!(
                    fund_mag > 5.0e-4,
                    "{label} MIDI 108 missing ~4186 Hz fundamental at sr={sr} (peak={fund_peak_hz:.1} Hz, mag={fund_mag})"
                );

                let f_start = 0.482 * sr;
                let f_end = 0.498 * sr;
                let mut max_hi = 0.0_f32;
                let mut f = f_start;
                while f <= f_end {
                    let m = dtft_magnitude_at(steady, f, sr);
                    max_hi = max_hi.max(m);
                    f += 25.0;
                }
                assert!(
                    max_hi < fund_mag * 0.02 && max_hi < 2.5e-4,
                    "{label} at sr={sr} leaked energy above 0.48*sr: max_hi={max_hi}, fund={fund_mag}"
                );
            }
        }
    }

    #[test]
    fn midi_pitch_bend_cc1_cc2_cc11_cc64_and_24_note_voice_stealing_are_clean() {
        let sr = 48_000.0;
        let cello_ir = synthesize_cello_body_ir_48k();
        let mut engine = DspEngine::new();
        engine.initialize(sr);
        engine.set_patch(
            ActiveDspPatch::cremonese_cello().with_body_ir(&cello_ir, 48_000.0, 1.22, 0xCE110),
        );

        let macros = DspMacroParams {
            vibrato_depth: 0.0,
            reverb_mix: 0.12,
            ..DspMacroParams::default()
        };

        // 1. Pitch bend +1.0 (+2 semitones): MIDI 57 (A3 = 220 Hz) -> B3 (~246.94 Hz)
        engine.set_pitch_bend(1.0);
        engine.note_on(57, 0.85, &macros);
        let (bent_l, _) = render_seconds(&mut engine, 0.40, &macros);
        let bent_peak = find_peak_frequency(&bent_l[3200..18000], sr, 238.0, 256.0);
        assert!(
            (bent_peak - 246.94).abs() < 1.5,
            "Pitch-bent Cello A3 (+2 st -> B3) expected ~246.94 Hz, got {bent_peak:.2} Hz"
        );
        engine.set_pitch_bend(0.0);

        // 2. CC1, CC2, CC11, CC64 sustain pedal on BowedString
        engine.control_change(1, 0.85, &macros);
        engine.control_change(2, 0.90, &macros);
        engine.control_change(11, 0.75, &macros);
        engine.control_change(64, 1.0, &macros);

        engine.note_off(57, &macros);
        let (ped_l, ped_r) = render_seconds(&mut engine, 0.25, &macros);
        let ped_rms = (ped_l.iter().map(|x| x * x).sum::<f32>() / ped_l.len() as f32).sqrt();
        assert!(
            ped_rms > 0.01,
            "CC64 sustain pedal failed to hold bowed note (rms={ped_rms})"
        );
        assert!(ped_r.iter().all(|x| x.is_finite()));

        engine.control_change(64, 0.0, &macros);
        let _ = render_seconds(&mut engine, 1.6, &macros);
        assert_eq!(engine.telemetry().active_voice_count, 0);

        // 3. Stress-test 24-note rapid arpeggio (> MAX_POLYPHONY = 16) across Wind, Bowed+IR, and Modal
        for patch in [
            ActiveDspPatch::whoopee_flatulophone(),
            ActiveDspPatch::cremonese_cello().with_body_ir(&cello_ir, 48_000.0, 1.22, 0xCE110),
            ActiveDspPatch::plucked_string().with_body_ir(&cello_ir, 48_000.0, 1.15, 0x17FE),
        ] {
            engine.reset();
            engine.set_patch(patch);
            for step in 0..24_u8 {
                let note = 40 + step;
                engine.note_on(note, 0.75, &macros);
                let (blk_l, blk_r) = render_seconds(&mut engine, 0.015, &macros);
                for (&l, &r) in blk_l.iter().zip(blk_r.iter()) {
                    assert!(l.is_finite() && r.is_finite(), "Voice stealing produced NaN/Inf");
                    assert!(
                        l.abs() <= 1.05 && r.abs() <= 1.05,
                        "Voice stealing clipped: {l}, {r}"
                    );
                }
            }
            assert!(engine.telemetry().active_voice_count <= MAX_POLYPHONY as u32);
            engine.control_change(123, 0.0, &macros);
            let (end_l, _) = render_seconds(&mut engine, 1.8, &macros);
            assert!(end_l.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn tmm_cylindrical_clarinet_muted_brass_and_all_factory_presets_synthesize_cleanly() {
        let clar = WindBorePatch::default_clarinet();
        assert!(clar.mode_count >= 2);
        let ratio_2_1 = clar.resonant_modes_hz[1] / clar.resonant_modes_hz[0];
        assert!(ratio_2_1 > 2.5 && ratio_2_1 < 3.4);

        let solved_clar = self::wind::solve_playable_wind_voice(&clar, 2.8, 261.63, 0.0, 1.0);
        assert!(solved_clar.active);
        assert!(solved_clar.harmonic_weights[2] > solved_clar.harmonic_weights[1] * 1.25);

        let mut cornet_open = ActiveDspPatch::brass_cornet().wind;
        cornet_open.mute_factor = 0.0;
        let mut cornet_muted = cornet_open.clone();
        cornet_muted.mute_factor = 0.80;

        let s_open = self::wind::solve_playable_wind_voice(&cornet_open, 3.0, 392.0, 0.0, 1.0);
        let s_mute = self::wind::solve_playable_wind_voice(&cornet_muted, 3.0, 392.0, 0.0, 1.0);
        assert!(s_mute.formant_hz > s_open.formant_hz * 1.3 && s_mute.formant_q > s_open.formant_q);

        let mut natural_horn = cornet_open.clone();
        natural_horn.harmonic_lock_mode = true;
        let m1 = natural_horn.resonant_modes_hz[1];
        let s_locked =
            self::wind::solve_playable_wind_voice(&natural_horn, 3.0, m1 * 1.04, 0.0, 1.0);
        assert!((s_locked.pitch_hz - m1).abs() < m1 * 0.02);

        // Verify every factory `.meshvst` preset converts via `to_active_dsp_patch()` and plays A4 = 440 Hz!
        let sr = 48_000.0;
        let macros = DspMacroParams {
            vibrato_depth: 0.0,
            reverb_mix: 0.08,
            ..DspMacroParams::default()
        };
        for preset in crate::preset::factory_presets() {
            let mut engine = DspEngine::new();
            engine.initialize(sr);
            engine.set_patch(preset.to_active_dsp_patch());

            let mut out_l = [0.0_f32; 256];
            let mut out_r = [0.0_f32; 256];
            engine.note_on(69, 0.85, &macros);
            engine.process_block(&mut out_l, &mut out_r, &macros);
            engine.set_pitch_bend(0.25);
            engine.control_change(1, 0.5, &macros);
            engine.control_change(2, 0.8, &macros);
            engine.control_change(64, 1.0, &macros);
            engine.note_off(69, &macros);
            engine.control_change(64, 0.0, &macros);
            engine.process_block(&mut out_l, &mut out_r, &macros);
            let _ = engine.telemetry();

            engine.reset();
            engine.note_on(69, 0.85, &macros);
            let (buf, _) = render_seconds(&mut engine, 0.45, &macros);
            assert!(buf.iter().all(|s| s.is_finite()), "Preset '{}' produced NaN/Inf", preset.name);
            let energy: f32 = buf.iter().map(|s| s * s).sum();
            assert!(energy > 0.01, "Preset '{}' produced near-silent audio ({energy})", preset.name);
            if preset.nonlinear_plate.is_none() && preset.membrane.is_none() {
                let peak_f = find_peak_frequency(&buf[3200..19000], sr, 430.0, 450.0);
                let tol = if preset.bridge_admittance.is_some() { 4.0 } else { 1.5 };
                assert!(
                    (peak_f - 440.0).abs() <= tol,
                    "Factory preset '{}' A4 expected ~440 Hz, got {peak_f:.2} Hz",
                    preset.name
                );
            }
        }
    }

    #[test]
    fn midi_keyswitches_switch_cello_bow_pluck_mallet_without_cutting_tails() {
        let sr = 48_000.0;
        let mut engine = DspEngine::new();
        engine.initialize(sr);
        engine.set_patch(ActiveDspPatch::cremonese_cello());
        let macros = DspMacroParams::default();

        // Starts in Bow mode
        assert_eq!(engine.active_articulation(), ArticulationMode::Bow);

        // Play bowed D3 (MIDI 50)
        engine.note_on(50, 0.85, &macros);
        let (bow_l, _) = render_seconds(&mut engine, 0.12, &macros);
        let bow_energy: f32 = bow_l.iter().map(|s| s * s).sum();
        assert!(bow_energy > 1e-4, "Bowed D3 must produce sound");
        assert_eq!(engine.telemetry().active_voice_count, 1);

        // Press C#0 (MIDI 25) -> switches to Pluck without killing the ringing bowed D3!
        engine.note_on(25, 0.9, &macros);
        engine.note_off(25, &macros);
        assert_eq!(engine.active_articulation(), ArticulationMode::Pluck);
        assert_eq!(engine.telemetry().active_voice_count, 1);

        // Play plucked A3 (MIDI 57) -> now BOTH bowed D3 and plucked A3 are active!
        engine.note_on(57, 0.85, &macros);
        let (plk_l, _) = render_seconds(&mut engine, 0.12, &macros);
        assert!(plk_l.iter().map(|s| s * s).sum::<f32>() > 1e-4);
        assert_eq!(engine.telemetry().active_voice_count, 2);

        // Press D0 (MIDI 26) -> switches to MalletStrike
        engine.note_on(26, 0.9, &macros);
        assert_eq!(engine.active_articulation(), ArticulationMode::MalletStrike);

        // Keyswitch disabled (`None`): MIDI 24 triggers a normal pitched note instead of switching
        let mut no_ks = macros;
        no_ks.keyswitch_offset = None;
        engine.note_on(24, 0.8, &no_ks);
        assert_eq!(engine.active_articulation(), ArticulationMode::MalletStrike);
    }

    #[test]
    fn three_layer_stacking_mixes_independent_engines_with_mute_solo_and_transpose() {
        let sr = 48_000.0;
        let mut engine = DspEngine::new();
        engine.initialize(sr);

        let mut patch = ActiveDspPatch::cremonese_cello();
        patch.layers[1] = ActiveDspPatch::marimba().layers[0].clone();
        patch.layers[1].volume = 0.7;
        patch.layers[1].transpose_semitones = 12;
        patch.layers[2] = ActiveDspPatch::clarinet().layers[0].clone();
        patch.layers[2].volume = 0.5;
        patch.layers[2].pan = 0.5;

        engine.set_patch(patch.clone());
        let macros = DspMacroParams::default();

        // One note triggers all 3 layers (3 active voices across bowed, modal, wind pools!)
        engine.note_on(60, 0.85, &macros);
        assert_eq!(engine.telemetry().active_voice_count, 3);
        let (l, r) = render_seconds(&mut engine, 0.15, &macros);
        assert!(l.iter().all(|x| x.is_finite()) && r.iter().all(|x| x.is_finite()));
        assert!(l.iter().map(|s| s * s).sum::<f32>() > 1e-4);

        // Solo Layer 2 only -> new note triggers only 1 voice
        engine.reset();
        let mut solo_patch = patch;
        solo_patch.layers[1].solo = true;
        engine.set_patch(solo_patch);
        engine.note_on(64, 0.85, &macros);
        assert_eq!(engine.telemetry().active_voice_count, 1);
    }
}
