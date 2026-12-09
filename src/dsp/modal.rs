// ---------------------------------------------------------------------------
// Modal Percussion & Plucked-String Polyphonic Resonator (`vst/src/dsp/modal.rs`)
// ---------------------------------------------------------------------------
//
// Direct sample-accurate port of:
//   - `mesh/src/utils/modalAudio.ts` (`BodyModalProfile`,
//     `buildWeightedModalVoices`, `resolveTwoBodyImpact`, `playModalImpact`)
//   - `mesh/src/utils/solidAcoustics3D.ts` (`evaluateLegendrePoly`,
//     `evaluateNormalizedModeShape` 12-basis Legendre spatial mode shapes)
//   - `mesh/src/utils/stringAcoustics.ts` (`evaluateTautString`)
//
// Physics implemented:
//   1. Pitch-proportional modal bank scaling from `fundamental_hz` to any MIDI
//      note (`f_target = 440 * 2^((note - 69 + bend)/12)`), keeping sympathetic
//      soundbox Helmholtz / top-plate modes (`fixed_body_mode`) anchored to body
//      geometry and strictly gating partials below `0.48 * sample_rate`!
//   2. Landau–Lifshitz / Rayleigh–Hertz two-body contact duration velocity scaling
//      (`tau_c ∝ v_rel^-0.2`) + half-sine Hertzian force spectrum rolloff
//      `|cos(π f τ_c) / (1 - (2 f τ_c)²)|` + Koss–Alfredson contact pulse!
//   3. 12-basis Legendre spatial strike participation `|ψ_m(ξ_hit)|` mapped from
//      the `Hit Pos (ξ)` (`embouchure_brightness`) macro knob: sweeping `-1 -> +1`
//      moves the mallet smoothly from bar center (`ξ = 0`, pure symmetric fundamental,
//      suppressing antisymmetric `m = 2` node!) to bar edge (`ξ = 0.95`, rich overtones!).
//   4. Acoustic dipole width `radiation_scale` + optional shared 3D Vibro-Acoustic
//      `BodyConvolver` excitation (`PluckedString` `0.48 dry + 2.15 wet`, and
//      `ModalPercussion` Hertzian collision force driven into the 3D shell/cavity FIR!).
// ---------------------------------------------------------------------------

use std::f32::consts::{FRAC_PI_4, PI, TAU};

use super::biquad::{flush_denormal, Biquad};

pub const MAX_MODAL_PARTIALS: usize = 16;
pub const MAX_LEGENDRE_BASIS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModalRegime {
    Bar,
    ArchedBar,
    Tube,
    Plate,
    Block,
}

#[derive(Clone, Copy, Debug)]
pub struct ModalModeSpec {
    pub freq_hz: f32,
    pub gain: f32,
    pub decay_sec: f32,
    /// True for un-pitched sympathetic soundbox Helmholtz air-boom / top-plate knock modes,
    /// which stay anchored to physical body dimensions rather than transposing with pitch!
    pub fixed_body_mode: bool,
}

impl Default for ModalModeSpec {
    fn default() -> Self {
        Self {
            freq_hz: 440.0,
            gain: 0.0,
            decay_sec: 0.2,
            fixed_body_mode: false,
        }
    }
}

/// Evaluates `|ψ_m(ξ)| = |Σ c_k P_k(ξ)|` on `ξ ∈ [-1, 1]` using Bonnet's Legendre recurrence
/// (`evaluateLegendrePoly` + `evaluateNormalizedModeShape` in `solidAcoustics3D.ts`).
#[inline]
pub fn evaluate_legendre_mode_shape(coeffs: &[f32], xi: f32) -> f32 {
    if coeffs.is_empty() {
        return 1.0;
    }
    let x = xi.clamp(-1.0, 1.0);
    let n = coeffs.len().min(MAX_LEGENDRE_BASIS);
    let mut p_prev = 1.0_f32; // P_0(x)
    let mut sum = coeffs[0] * p_prev;
    if n > 1 {
        let mut p_cur = x; // P_1(x)
        sum += coeffs[1] * p_cur;
        for k in 1..(n - 1) {
            let kf = k as f32;
            let p_next = ((2.0 * kf + 1.0) * x * p_cur - kf * p_prev) / (kf + 1.0);
            sum += coeffs[k + 1] * p_next;
            p_prev = p_cur;
            p_cur = p_next;
        }
    }
    sum.abs()
}

/// Computes acoustic dipole width radiation efficiency (`modalAudio.ts` lines 740-745).
#[inline]
pub fn radiation_scale_from_width(radiating_width_m: f32, is_pluck: bool) -> f32 {
    if is_pluck {
        1.15
    } else {
        let w = if radiating_width_m > 0.0 {
            radiating_width_m
        } else {
            0.038
        };
        if w >= 0.015 {
            (0.82 + 4.8 * w.min(0.08)).min(1.22)
        } else {
            ((w / 0.015).powf(2.2) * 0.82).max(0.03)
        }
    }
}

/// Real-time-safe, fixed-capacity modal percussion / plucked-string patch (zero `Vec`s!).
#[derive(Clone)]
pub struct ModalPatch {
    pub fundamental_hz: f32,
    pub regime: ModalRegime,
    pub contact_duration_sec: f32,
    pub brightness: f32,
    pub quality_q: f32,
    pub is_pluck: bool,
    pub damp_on_note_off: bool,
    pub mode_count: usize,
    pub modes: [ModalModeSpec; MAX_MODAL_PARTIALS],
    pub pan_spread: f32,

    // v2 Spatial Legendre Rayleigh–Ritz & dipole radiation parameters (`modalAudio.ts`)
    pub strike_xi: f32,
    pub radiating_width_m: f32,
    pub radiation_scale: f32,
    pub has_spatial_modes: bool,
    pub spatial_mode_count: usize,
    pub raw_freqs_hz: [f32; MAX_MODAL_PARTIALS],
    pub raw_base_gains: [f32; MAX_MODAL_PARTIALS],
    pub has_raw_mode_qs: bool,
    pub raw_mode_qs: [f32; MAX_MODAL_PARTIALS],
    pub mode_vectors: [[f32; MAX_LEGENDRE_BASIS]; MAX_MODAL_PARTIALS],
    pub mode_vector_lens: [u8; MAX_MODAL_PARTIALS],
}

impl Default for ModalPatch {
    fn default() -> Self {
        Self::default_marimba()
    }
}

impl ModalPatch {
    fn empty_base() -> Self {
        Self {
            fundamental_hz: 261.63,
            regime: ModalRegime::Bar,
            contact_duration_sec: 0.001,
            brightness: 0.6,
            quality_q: 200.0,
            is_pluck: false,
            damp_on_note_off: true,
            mode_count: 0,
            modes: [ModalModeSpec::default(); MAX_MODAL_PARTIALS],
            pan_spread: 0.30,
            strike_xi: 0.28,
            radiating_width_m: 0.038,
            radiation_scale: 1.0,
            has_spatial_modes: false,
            spatial_mode_count: 0,
            raw_freqs_hz: [0.0; MAX_MODAL_PARTIALS],
            raw_base_gains: [0.0; MAX_MODAL_PARTIALS],
            has_raw_mode_qs: false,
            raw_mode_qs: [0.0; MAX_MODAL_PARTIALS],
            mode_vectors: [[0.0; MAX_LEGENDRE_BASIS]; MAX_MODAL_PARTIALS],
            mode_vector_lens: [0; MAX_MODAL_PARTIALS],
        }
    }

    /// Populates v2 spatial Legendre mode shapes & dipole radiation width (zero runtime allocs).
    pub fn apply_spatial_modes(
        &mut self,
        strike_xi: f32,
        radiating_width_m: f32,
        raw_freqs_hz: &[f32],
        raw_base_gains: &[f32],
        raw_mode_qs: &[f32],
        mode_vectors: &[Vec<f32>],
    ) {
        self.strike_xi = if strike_xi.is_finite() {
            strike_xi.clamp(-1.0, 1.0)
        } else {
            0.28
        };
        if radiating_width_m.is_finite() && radiating_width_m > 0.0 {
            self.radiating_width_m = radiating_width_m.clamp(0.002, 1.0);
            self.radiation_scale =
                radiation_scale_from_width(self.radiating_width_m, self.is_pluck);
        }

        let n = raw_freqs_hz
            .len()
            .min(raw_base_gains.len())
            .min(MAX_MODAL_PARTIALS);
        if n > 0 && !mode_vectors.is_empty() {
            self.has_spatial_modes = true;
            self.spatial_mode_count = n;
            self.has_raw_mode_qs = !raw_mode_qs.is_empty();
            for i in 0..n {
                self.raw_freqs_hz[i] = raw_freqs_hz[i];
                self.raw_base_gains[i] = raw_base_gains[i];
                self.raw_mode_qs[i] = raw_mode_qs.get(i).copied().unwrap_or(self.quality_q);
                self.mode_vectors[i] = [0.0; MAX_LEGENDRE_BASIS];
                if let Some(vec_src) = mode_vectors.get(i) {
                    let vlen = vec_src.len().min(MAX_LEGENDRE_BASIS);
                    self.mode_vectors[i][..vlen].copy_from_slice(&vec_src[..vlen]);
                    self.mode_vector_lens[i] = vlen as u8;
                } else {
                    self.mode_vector_lens[i] = 0;
                }
            }
        }
    }

    /// Rosewood luthier-arched concert marimba (`1 : 4.0 : 9.2 : 14.8` double-octave tuned bar!),
    /// complete with normalized free-free Legendre mode shapes (`ψ_1..ψ_4`).
    pub fn default_marimba() -> Self {
        let mut p = Self::empty_base();
        let f0 = 261.63_f32;
        p.fundamental_hz = f0;
        p.regime = ModalRegime::ArchedBar;
        p.contact_duration_sec = 0.00115;
        p.brightness = 0.58;
        p.quality_q = 145.0;
        p.is_pluck = false;
        p.damp_on_note_off = true;
        p.mode_count = 4;
        p.pan_spread = 0.30;
        p.strike_xi = 0.28;
        p.radiating_width_m = 0.042;
        p.radiation_scale = radiation_scale_from_width(0.042, false);

        let freqs = [f0, f0 * 4.0, f0 * 9.2, f0 * 14.8];
        let gains = [1.0_f32, 0.24, 0.075, 0.024];
        let decays = [0.68_f32, 0.14, 0.055, 0.026];
        for i in 0..4 {
            p.modes[i] = ModalModeSpec {
                freq_hz: freqs[i],
                gain: gains[i],
                decay_sec: decays[i],
                fixed_body_mode: false,
            };
            p.raw_freqs_hz[i] = freqs[i];
            p.raw_base_gains[i] = gains[i];
        }

        // Authentic free-free Euler-Bernoulli / Rayleigh-Ritz Legendre mode shapes normalized to max |ψ_m(ξ)| = 1:
        //   - m=1 (symmetric bending): antinode at center ξ=0, nodes at ξ ≈ ±0.552, antinodes at ends ξ = ±1
        //   - m=2 (antisymmetric bending): EXACT NODE at center ξ=0 (`ψ_2(0) == 0`!), antinodes at ξ ≈ ±0.38 & ±1
        //   - m=3 (symmetric 3rd mode): antinode at center ξ=0 & ends
        //   - m=4 (antisymmetric 4th mode): exact node at center ξ=0, strong near ends
        let bar_shapes: [&[f32]; 4] = [
            &[-0.22, 0.0, 1.18, 0.0, -0.18],
            &[0.0, -0.32, 0.0, 1.24, 0.0, -0.16],
            &[0.14, 0.0, -0.42, 0.0, 1.18, 0.0],
            &[0.0, 0.18, 0.0, -0.48, 0.0, 1.22],
        ];
        p.has_spatial_modes = true;
        p.spatial_mode_count = 4;
        for (i, shape) in bar_shapes.iter().enumerate() {
            let mut peak = 1.0e-6_f32;
            for s in 0..=24 {
                let xi = -1.0 + (2.0 * s as f32) / 24.0;
                peak = peak.max(evaluate_legendre_mode_shape(shape, xi));
            }
            for (k, &c) in shape.iter().enumerate() {
                p.mode_vectors[i][k] = c / peak;
            }
            p.mode_vector_lens[i] = shape.len() as u8;
        }
        p
    }

    /// Brushed high-carbon steel glockenspiel / carillon plate-bar (`Q = 950`).
    pub fn default_metallophone_plate() -> Self {
        let mut p = Self::empty_base();
        let f0 = 523.25_f32;
        let ratios = [1.0_f32, 2.7565, 5.4039, 8.933];
        let gains = [1.0_f32, 0.52, 0.26, 0.12];
        let decays = [2.15_f32, 0.92, 0.42, 0.19];
        for i in 0..4 {
            p.modes[i] = ModalModeSpec {
                freq_hz: f0 * ratios[i],
                gain: gains[i],
                decay_sec: decays[i],
                fixed_body_mode: false,
            };
        }
        p.fundamental_hz = f0;
        p.regime = ModalRegime::Plate;
        p.contact_duration_sec = 0.00048;
        p.brightness = 0.90;
        p.quality_q = 950.0;
        p.is_pluck = false;
        p.damp_on_note_off = true;
        p.mode_count = 4;
        p.pan_spread = 0.34;
        p.radiating_width_m = 0.032;
        p.radiation_scale = radiation_scale_from_width(0.032, false);
        p
    }

    /// 80/20 Acoustic Bronze plucked string coupled to a ported spruce/mahogany soundbox (`stringAcoustics.ts`).
    pub fn default_plucked_string() -> Self {
        let mut p = Self::empty_base();
        let f0 = 220.0_f32;
        let inharm_b = 0.00018_f32;
        let pluck_pos = 0.18_f32;
        let helmholtz_hz = 108.0_f32;
        let top_plate_hz = 198.0_f32;
        let body_mode_hz = 305.0_f32;

        let resonator_gain = |f: f32, f_res: f32, q: f32, boost: f32| -> f32 {
            let r = f / f_res.max(20.0);
            let denom = ((1.0 - r * r).powi(2) + (r / q).powi(2)).sqrt();
            1.0 + (boost / q.max(1.0)) * (1.0 / denom.max(0.06))
        };

        let mut count = 0usize;
        for n in 1..=12 {
            if count + 2 >= MAX_MODAL_PARTIALS {
                break;
            }
            let nf = n as f32;
            let fn_hz = nf * f0 * (1.0 + inharm_b * nf * nf).sqrt();
            let comb = (nf * PI * pluck_pos).sin().abs();
            if comb < 0.04 {
                continue;
            }
            let mut gain = (comb / nf.powf(1.32)) * 1.18;
            let mut box_h = resonator_gain(fn_hz, top_plate_hz, 8.5, 4.2);
            box_h *= resonator_gain(fn_hz, body_mode_hz, 10.0, 2.6);
            box_h *= resonator_gain(fn_hz, helmholtz_hz, 11.0, 5.5);
            gain *= (box_h * 0.58).min(2.4);

            let partial_q =
                (1150.0 * 0.78) / (1.0 + 0.28 * (nf - 1.0).powi(2) * (1.0 - 0.5 * 0.76));
            let decay_sec = ((partial_q / (PI * fn_hz)) * 2.6).clamp(0.05, 4.2);
            p.modes[count] = ModalModeSpec {
                freq_hz: fn_hz,
                gain: gain.min(1.2),
                decay_sec,
                fixed_body_mode: false,
            };
            count += 1;
        }

        if count < MAX_MODAL_PARTIALS {
            p.modes[count] = ModalModeSpec {
                freq_hz: helmholtz_hz,
                gain: 0.16,
                decay_sec: 0.085,
                fixed_body_mode: true,
            };
            count += 1;
        }
        if count < MAX_MODAL_PARTIALS {
            p.modes[count] = ModalModeSpec {
                freq_hz: top_plate_hz,
                gain: 0.13,
                decay_sec: 0.058,
                fixed_body_mode: true,
            };
            count += 1;
        }

        p.fundamental_hz = f0;
        p.regime = ModalRegime::Tube;
        p.contact_duration_sec = 0.00075;
        p.brightness = 0.76;
        p.quality_q = 1150.0;
        p.is_pluck = true;
        p.damp_on_note_off = true;
        p.mode_count = count;
        p.pan_spread = 0.26;
        p.radiation_scale = 1.15;
        p
    }
}

/// Maps `brightness_offset` (`[-1.0 .. +1.0]`, default `0.0`) onto normalized Legendre coordinate
/// `ξ_hit ∈ [0.0, 0.95]` (`-1.0` -> `0.0` exact bar center; `0.0` -> `default_xi`; `+1.0` -> `0.95` bar edge!).
#[inline]
pub fn map_macro_to_strike_xi(default_xi: f32, brightness_offset: f32) -> f32 {
    let base_xi = default_xi.abs().clamp(0.0, 0.95);
    let off = brightness_offset.clamp(-1.0, 1.0);
    if off >= 0.0 {
        base_xi + (0.95 - base_xi) * off
    } else {
        base_xi * (1.0 + off)
    }
}

#[derive(Clone, Copy)]
struct ActivePartial {
    active: bool,
    fixed_body_mode: bool,
    base_freq_hz: f32,
    gain: f32,
    re: f32,
    im: f32,
    step_cos: f32,
    step_sin: f32,
    radius_sustain: f32,
    radius_release: f32,
}

impl Default for ActivePartial {
    fn default() -> Self {
        Self {
            active: false,
            fixed_body_mode: false,
            base_freq_hz: 440.0,
            gain: 0.0,
            re: 0.0,
            im: 1.0,
            step_cos: 1.0,
            step_sin: 0.0,
            radius_sustain: 0.999,
            radius_release: 0.995,
        }
    }
}

/// Real-time sample-accurate modal / string voice (zero heap allocations!).
pub struct ModalSynthVoice {
    pub active: bool,
    pub releasing: bool,
    pub sustained_by_pedal: bool,
    pub note: u8,
    pub velocity: f32,
    pub age_samples: u64,

    sample_rate: f32,
    partial_count: usize,
    partials: [ActivePartial; MAX_MODAL_PARTIALS],

    attack_env: f32,
    attack_inc: f32,
    voice_level: f32,

    steal_prev_sample: f32,
    steal_fade: f32,
    steal_fade_dec: f32,

    // Koss–Alfredson Hertzian contact transient pulse state
    pulse_pos_samples: u32,
    pulse_total_samples: u32,
    tau_c_sec: f32,
    pulse_brightness: f32,
    pulse_gain: f32,
    ir_pulse_gain: f32,
    pulse_lp: Biquad,
    rng_state: u32,

    use_body_ir: bool,
    is_pluck_voice: bool,

    last_pitch_mult: f32,
    vib_phase: f32,
    vib_rate_hz: f32,
    ctrl_counter: u8,

    pan_l: f32,
    pan_r: f32,
}

impl ModalSynthVoice {
    pub fn new(voice_index: usize, sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            active: false,
            releasing: false,
            sustained_by_pedal: false,
            note: 60,
            velocity: 0.0,
            age_samples: 0,
            sample_rate: sr,
            partial_count: 0,
            partials: [ActivePartial::default(); MAX_MODAL_PARTIALS],
            attack_env: 0.0,
            attack_inc: 1.0 / (0.0018 * sr).max(1.0),
            voice_level: 0.0,
            steal_prev_sample: 0.0,
            steal_fade: 0.0,
            steal_fade_dec: 1.0 / (0.0025 * sr).max(1.0),
            pulse_pos_samples: 0,
            pulse_total_samples: 0,
            tau_c_sec: 0.001,
            pulse_brightness: 0.6,
            pulse_gain: 0.0,
            ir_pulse_gain: 0.0,
            pulse_lp: Biquad::new(),
            rng_state: 0x2468_ACE1_u32
                .wrapping_add((voice_index as u32).wrapping_mul(0x85EB_CA6B)),
            use_body_ir: false,
            is_pluck_voice: false,
            last_pitch_mult: 1.0,
            vib_phase: (voice_index as f32) * 0.61,
            vib_rate_hz: 5.1 + (voice_index % 4) as f32 * 0.18,
            ctrl_counter: 0,
            pan_l: 0.707,
            pan_r: 0.707,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.steal_fade_dec = 1.0 / (0.0025 * self.sample_rate).max(1.0);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.age_samples = 0;
        self.partial_count = 0;
        self.attack_env = 0.0;
        self.voice_level = 0.0;
        self.steal_prev_sample = 0.0;
        self.steal_fade = 0.0;
        self.pulse_pos_samples = 0;
        self.pulse_total_samples = 0;
        self.ir_pulse_gain = 0.0;
        self.pulse_lp.reset();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn trigger(
        &mut self,
        note: u8,
        velocity: f32,
        target_midi_hz: f32,
        pitch_bend_mult: f32,
        drive_macro: f32,       // [0.2 .. 2.0] velocity/impulse drive
        brightness_offset: f32, // [-1.0 .. +1.0] Hit Pos (ξ) / mallet hardness / pluck brightness offset
        damping_scale: f32,     // [0.25 .. 2.5] Material Q / sustain multiplier
        attack_sec: f32,
        release_sec: f32,
        has_body_ir: bool,
        patch: &ModalPatch,
    ) {
        if self.active {
            let mut cur_sum = 0.0_f32;
            for p in &self.partials[..self.partial_count] {
                if p.active {
                    cur_sum += p.im * p.gain;
                }
            }
            self.steal_prev_sample = cur_sum * self.attack_env * self.voice_level;
            self.steal_fade = 1.0;
        } else {
            self.steal_prev_sample = 0.0;
            self.steal_fade = 0.0;
        }

        self.active = true;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.note = note;
        let vel = velocity.clamp(0.02, 1.0);
        self.velocity = vel;
        self.age_samples = 0;
        self.use_body_ir = has_body_ir;
        self.is_pluck_voice = patch.is_pluck;

        let sr = self.sample_rate;
        let nyquist_guard = 0.48 * sr;
        let nyquist_taper_start = 0.42 * sr;

        // Map MIDI velocity + drive macro to physical impulse `impulse_ns` & dipole-scaled `voice_level`
        let impulse_ns = (0.04 + 2.6 * vel.powf(1.55)) * drive_macro.clamp(0.2, 2.5);
        let rad_scale = patch.radiation_scale.clamp(0.03, 1.45);
        let base_level = 0.22 * (1.0 + (impulse_ns * 48.0).max(0.001)).log10();
        let compressed_level = (base_level * rad_scale).clamp(0.015, 0.56);
        self.voice_level = compressed_level;

        // Exact Landau–Lifshitz / Rayleigh–Hertz two-body velocity scaling: `tau_c ∝ v_rel^-0.2`!
        let v_rel = (impulse_ns * 1.85).clamp(0.06, 12.0);
        let v_scale = (v_rel / 1.80).powf(-0.20);
        let eff_brightness =
            (patch.brightness + 0.30 * brightness_offset + 0.18 * (vel - 0.5)).clamp(0.08, 1.0);
        let tau_c = (patch.contact_duration_sec * v_scale * (1.16 - 0.32 * eff_brightness))
            .clamp(0.00028, 0.0065);

        self.tau_c_sec = tau_c;
        self.pulse_brightness = eff_brightness;
        let total_pulse_dur = (tau_c * 9.0).max(0.012);
        self.pulse_total_samples = ((sr * total_pulse_dur).ceil() as u32).max(48);
        self.pulse_pos_samples = 0;

        self.pulse_lp.reset();
        // Hertzian contact bandwidth `~ 0.82 / tau_c` (`modalAudio.ts` line 964)
        let hertz_cutoff_hz =
            ((0.82 / tau_c) * (0.55 + 0.65 * eff_brightness)).clamp(300.0, 4600.0);
        self.pulse_lp.set_lowpass(hertz_cutoff_hz, 0.75, sr);

        let pulse_weight = if patch.mode_count == 0 && !patch.has_spatial_modes {
            1.45
        } else if patch.is_pluck {
            0.06 + 0.11 * eff_brightness
        } else {
            0.09 + 0.18 * eff_brightness
        };
        self.pulse_gain = compressed_level * pulse_weight;
        self.ir_pulse_gain = if has_body_ir && !patch.is_pluck {
            let ir_w = 0.52 + 0.38 * (1.0 - (patch.quality_q / 700.0).min(1.0));
            compressed_level * ir_w * 0.35
        } else {
            0.0
        };

        let atk_s = attack_sec.clamp(0.0012, 0.35);
        self.attack_env = 0.0;
        self.attack_inc = 1.0 / (atk_s * sr).max(1.0);

        let ref_f0 = patch.fundamental_hz.max(15.0);
        let pitch_scale = target_midi_hz / ref_f0;
        let bend = pitch_bend_mult.clamp(0.25, 4.0);
        self.last_pitch_mult = bend;

        let sustain_scale = damping_scale.clamp(0.15, 3.5);
        let ln_80db = 9.210_34_f32;
        let rel_dur = release_sec.clamp(0.012, 3.0);

        let mut p_idx = 0usize;
        let mut gain_norm_sq = 0.0_f32;

        if patch.has_spatial_modes && !patch.is_pluck && patch.spatial_mode_count > 0 {
            // Two-body Hertzian pulse spectrum + 12-basis Legendre spatial strike coordinate `ξ_hit`
            // (`buildWeightedModalVoices` in `modalAudio.ts` lines 628-680)!
            let eff_xi = map_macro_to_strike_xi(patch.strike_xi, brightness_offset);
            let src_count = patch.spatial_mode_count.min(MAX_MODAL_PARTIALS);

            for m_idx in 0..src_count {
                let raw_hz = patch.raw_freqs_hz[m_idx];
                if raw_hz < 18.0 {
                    continue;
                }
                let base_hz = raw_hz * pitch_scale;
                let inst_hz = base_hz * bend;
                if inst_hz < 18.0 || inst_hz >= nyquist_guard {
                    continue;
                }
                let nyquist_mask = if inst_hz <= nyquist_taper_start {
                    1.0
                } else {
                    let u =
                        (inst_hz - nyquist_taper_start) / (nyquist_guard - nyquist_taper_start);
                    0.5 * (1.0 + (PI * u).cos())
                };

                // 1. Half-sine Hertzian force pulse Fourier spectrum |F(f)| (`modalAudio.ts` lines 645-654)
                // Evaluated at `raw_hz * tau_c` so mallet hardness & `v_rel^-0.2` brighten upper modes physically!
                let x = raw_hz * tau_c;
                let pulse_excitation = if (x - 0.5).abs() < 1.0e-3 {
                    FRAC_PI_4
                } else if x <= 1.2 {
                    ((PI * x).cos() / (1.0 - 4.0 * x * x)).abs()
                } else {
                    0.72 / (4.0 * x * x - 1.0)
                };

                // 2. Spatial modal participation |ψ_m(ξ_hit)| along the 3D body!
                let vlen = patch.mode_vector_lens[m_idx] as usize;
                let spatial_weight = if vlen > 0 {
                    0.10 + 0.95
                        * evaluate_legendre_mode_shape(&patch.mode_vectors[m_idx][..vlen], eff_xi)
                } else {
                    1.0
                };

                let weighted_gain = patch.raw_base_gains[m_idx]
                    * (pulse_excitation * 1.08).min(1.25)
                    * spatial_weight
                    * nyquist_mask;
                if weighted_gain < 1.0e-4 {
                    continue;
                }

                // Zener thermoelastic + radiation damping (`modalAudio.ts` lines 668-671)
                let base_q = if patch.has_raw_mode_qs {
                    patch.raw_mode_qs[m_idx]
                } else {
                    patch.quality_q
                };
                let q_falloff = if patch.has_raw_mode_qs { 1.2 } else { 3.8 };
                let order_sq = (m_idx * m_idx) as f32;
                let mode_q = base_q / (1.0 + q_falloff * order_sq);
                let base_decay = if m_idx < patch.mode_count && patch.modes[m_idx].decay_sec > 0.0 {
                    patch.modes[m_idx].decay_sec
                } else {
                    ((mode_q / (PI * raw_hz)) * 2.8).clamp(0.016, 4.2)
                };
                let pitch_decay_factor = pitch_scale.clamp(0.25, 4.0).powf(-0.35);
                let eff_decay =
                    (base_decay * pitch_decay_factor * sustain_scale).clamp(0.012, 8.0);
                let r_sus = (-ln_80db / (eff_decay * sr)).exp();

                let partial_rel = if patch.damp_on_note_off {
                    (rel_dur / (1.0 + 0.35 * m_idx as f32)).clamp(0.008, eff_decay)
                } else {
                    eff_decay
                };
                let r_rel = (-ln_80db / (partial_rel * sr)).exp().min(r_sus);

                let (sin_w, cos_w) = (TAU * inst_hz / sr).sin_cos();
                self.partials[p_idx] = ActivePartial {
                    active: true,
                    fixed_body_mode: false,
                    base_freq_hz: base_hz,
                    gain: weighted_gain,
                    re: 1.0,
                    im: 0.0,
                    step_cos: r_sus * cos_w,
                    step_sin: r_sus * sin_w,
                    radius_sustain: r_sus,
                    radius_release: r_rel,
                };
                gain_norm_sq += weighted_gain * weighted_gain;
                p_idx += 1;
            }
        } else {
            let src_count = patch.mode_count.min(MAX_MODAL_PARTIALS);
            for m_idx in 0..src_count {
                let m = &patch.modes[m_idx];
                // If a 3D soundbox `BodyConvolver` IR is active on a plucked string, skip duplicate fixed
                // lumped body modes so the 3D FDTD shell/cavity FIR provides 100% authentic body resonance!
                if has_body_ir && patch.is_pluck && m.fixed_body_mode {
                    continue;
                }
                let base_hz = if m.fixed_body_mode {
                    m.freq_hz
                } else {
                    m.freq_hz * pitch_scale
                };
                let inst_hz = if m.fixed_body_mode {
                    base_hz
                } else {
                    base_hz * bend
                };

                if inst_hz < 18.0 || inst_hz >= nyquist_guard {
                    continue;
                }
                let nyquist_mask = if inst_hz <= nyquist_taper_start {
                    1.0
                } else {
                    let u =
                        (inst_hz - nyquist_taper_start) / (nyquist_guard - nyquist_taper_start);
                    0.5 * (1.0 + (PI * u).cos())
                };

                let mode_tilt = if m_idx == 0 || m.fixed_body_mode {
                    1.0
                } else {
                    let order = m_idx as f32;
                    (0.55 + 0.85 * eff_brightness).powf(order.min(4.0) * 0.45)
                };

                let eff_gain = m.gain * mode_tilt * nyquist_mask;
                if eff_gain < 1.0e-4 {
                    continue;
                }

                let pitch_decay_factor = if m.fixed_body_mode {
                    1.0
                } else {
                    pitch_scale.clamp(0.25, 4.0).powf(-0.35)
                };
                let eff_decay =
                    (m.decay_sec * pitch_decay_factor * sustain_scale).clamp(0.012, 8.0);
                let r_sus = (-ln_80db / (eff_decay * sr)).exp();

                let partial_rel = if patch.damp_on_note_off {
                    (rel_dur / (1.0 + 0.35 * m_idx as f32)).clamp(0.008, eff_decay)
                } else {
                    eff_decay
                };
                let r_rel = (-ln_80db / (partial_rel * sr)).exp().min(r_sus);

                let (sin_w, cos_w) = (TAU * inst_hz / sr).sin_cos();
                self.partials[p_idx] = ActivePartial {
                    active: true,
                    fixed_body_mode: m.fixed_body_mode,
                    base_freq_hz: base_hz,
                    gain: eff_gain,
                    re: 1.0,
                    im: 0.0,
                    step_cos: r_sus * cos_w,
                    step_sin: r_sus * sin_w,
                    radius_sustain: r_sus,
                    radius_release: r_rel,
                };
                gain_norm_sq += eff_gain * eff_gain;
                p_idx += 1;
            }
        }

        if p_idx == 0 && target_midi_hz * bend < nyquist_guard {
            let inst_hz = target_midi_hz * bend;
            let eff_decay = (0.35 * sustain_scale).clamp(0.015, 4.0);
            let r_sus = (-ln_80db / (eff_decay * sr)).exp();
            let r_rel = (-ln_80db / (rel_dur.min(eff_decay) * sr)).exp();
            let (sin_w, cos_w) = (TAU * inst_hz / sr).sin_cos();
            self.partials[0] = ActivePartial {
                active: true,
                fixed_body_mode: false,
                base_freq_hz: target_midi_hz,
                gain: 1.0,
                re: 1.0,
                im: 0.0,
                step_cos: r_sus * cos_w,
                step_sin: r_sus * sin_w,
                radius_sustain: r_sus,
                radius_release: r_rel,
            };
            gain_norm_sq = 1.0;
            p_idx = 1;
        }

        if gain_norm_sq > 1.35 {
            let scale = 1.16 / gain_norm_sq.sqrt();
            for p in &mut self.partials[..p_idx] {
                p.gain *= scale;
            }
        }

        self.partial_count = p_idx;

        let note_pan = (((note as f32) - 64.0) / 48.0).clamp(-1.0, 1.0) * patch.pan_spread;
        let angle = (note_pan + 1.0) * (PI * 0.25);
        self.pan_l = angle.cos();
        self.pan_r = angle.sin();
        self.ctrl_counter = 0;
    }

    pub fn release(&mut self, release_sec: f32) {
        if !self.active || self.releasing {
            return;
        }
        self.releasing = true;
        let sr = self.sample_rate;
        let ln_80db = 9.210_34_f32;
        let rel_dur = release_sec.clamp(0.008, 5.5);

        for (i, p) in self.partials[..self.partial_count].iter_mut().enumerate() {
            if !p.active {
                continue;
            }
            let partial_rel = (rel_dur / (1.0 + 0.35 * i as f32)).max(0.008);
            let r_new = (-ln_80db / (partial_rel * sr)).exp().min(p.radius_sustain);
            p.radius_release = r_new;
            let inst_hz = if p.fixed_body_mode {
                p.base_freq_hz
            } else {
                (p.base_freq_hz * self.last_pitch_mult).min(0.479 * sr)
            };
            let (sin_w, cos_w) = (TAU * inst_hz / sr).sin_cos();
            p.step_cos = r_new * cos_w;
            p.step_sin = r_new * sin_w;
        }
    }

    pub fn update_modulation(&mut self, pitch_bend_mult: f32, vibrato_depth: f32) {
        if !self.active {
            return;
        }
        let sr = self.sample_rate;
        let vib = if vibrato_depth > 1.0e-4 {
            1.0 + (TAU * self.vib_phase).sin() * 0.0045 * vibrato_depth.clamp(0.0, 1.5)
        } else {
            1.0
        };
        let mult = (pitch_bend_mult * vib).clamp(0.25, 4.0);
        if (mult - self.last_pitch_mult).abs() < 1.0e-5 {
            return;
        }
        self.last_pitch_mult = mult;
        let nyquist_guard = 0.48 * sr;

        for p in &mut self.partials[..self.partial_count] {
            if !p.active || p.fixed_body_mode {
                continue;
            }
            let inst_hz = p.base_freq_hz * mult;
            if inst_hz >= nyquist_guard {
                p.active = false;
                continue;
            }
            let r = if self.releasing {
                p.radius_release
            } else {
                p.radius_sustain
            };
            let (sin_w, cos_w) = (TAU * inst_hz / sr).sin_cos();
            p.step_cos = r * cos_w;
            p.step_sin = r * sin_w;
        }
    }

    /// Renders a single stereo frame: returns `(dry_l, dry_r, body_send_l, body_send_r)`.
    #[inline]
    pub fn render_sample(
        &mut self,
        pitch_bend_mult: f32,
        vibrato_depth: f32,
    ) -> (f32, f32, f32, f32) {
        if !self.active {
            return (0.0, 0.0, 0.0, 0.0);
        }

        self.age_samples = self.age_samples.wrapping_add(1);
        let sr = self.sample_rate;

        self.vib_phase += self.vib_rate_hz / sr;
        if self.vib_phase >= 1.0 {
            self.vib_phase -= 1.0;
        }
        self.ctrl_counter = self.ctrl_counter.wrapping_add(1);
        if (self.ctrl_counter & 15) == 0 {
            self.update_modulation(pitch_bend_mult, vibrato_depth);
        }

        if self.attack_env < 1.0 {
            self.attack_env = (self.attack_env + self.attack_inc).min(1.0);
        }

        let mut modal_sum = 0.0_f32;
        let mut max_mag_sq = 0.0_f32;

        for p in &mut self.partials[..self.partial_count] {
            if !p.active {
                continue;
            }
            let next_re = flush_denormal(p.re * p.step_cos - p.im * p.step_sin);
            let next_im = flush_denormal(p.re * p.step_sin + p.im * p.step_cos);
            p.re = next_re;
            p.im = next_im;

            let mag_sq = next_re * next_re + next_im * next_im;
            if mag_sq < 1.0e-12 {
                p.active = false;
            } else {
                if mag_sq > max_mag_sq {
                    max_mag_sq = mag_sq;
                }
                modal_sum += next_im * p.gain;
            }
        }

        let modal_out = modal_sum * self.attack_env * self.voice_level;
        let mut pulse_out = 0.0_f32;
        let mut ir_pulse_send = 0.0_f32;

        if self.pulse_pos_samples < self.pulse_total_samples {
            let t = (self.pulse_pos_samples as f32) / sr;
            self.pulse_pos_samples += 1;
            let tau_c = self.tau_c_sec;
            let body_acc = if t < tau_c {
                let u = (PI * t) / tau_c;
                1.25 * u.sin().max(0.0).sqrt() * u.cos()
            } else {
                let dt = (t - tau_c) / tau_c;
                -0.34 * (-1.15 * dt).exp() * (1.6 * dt).cos()
            };

            self.rng_state = self
                .rng_state
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            let white = ((self.rng_state as i32) as f32) * (1.0 / 2_147_483_648.0);
            let tex_env = (-t / (tau_c * 2.2)).exp();
            let raw_pulse = body_acc + 0.08 * self.pulse_brightness * white * tex_env;
            let filtered_pulse = self.pulse_lp.process(raw_pulse);

            let click_env = (self.pulse_pos_samples as f32 * 0.125).min(1.0);
            pulse_out = filtered_pulse * self.pulse_gain * click_env;
            ir_pulse_send = filtered_pulse * self.ir_pulse_gain * click_env;
        } else if max_mag_sq < 1.0e-10 {
            self.reset();
            return (0.0, 0.0, 0.0, 0.0);
        }

        let mut steal_out = 0.0_f32;
        if self.steal_fade > 0.0 {
            steal_out = self.steal_prev_sample * self.steal_fade;
            self.steal_fade = (self.steal_fade - self.steal_fade_dec).max(0.0);
        }

        let (dry_mono, send_mono) = if self.use_body_ir {
            if self.is_pluck_voice {
                // `modalAudio.ts` lines 895-906: string modes routed `0.48` dry + `2.15` into 3D soundbox FIR!
                (0.48 * modal_out + pulse_out + steal_out, 2.15 * modal_out)
            } else {
                // `modalAudio.ts` lines 981-988: Hertzian impact force pulse excites 3D solid/shell FIR!
                (modal_out + pulse_out + steal_out, ir_pulse_send)
            }
        } else {
            (modal_out + pulse_out + steal_out, 0.0)
        };

        let clean_dry = flush_denormal(dry_mono);
        let clean_send = flush_denormal(send_mono);
        (
            clean_dry * self.pan_l,
            clean_dry * self.pan_r,
            clean_send * self.pan_l,
            clean_send * self.pan_r,
        )
    }

    #[inline]
    pub fn current_envelope_level(&self) -> f32 {
        if !self.active {
            return 0.0;
        }
        let mut energy = 0.0_f32;
        for p in &self.partials[..self.partial_count] {
            if p.active {
                energy += (p.re * p.re + p.im * p.im).sqrt() * p.gain;
            }
        }
        energy * self.voice_level
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legendre_strike_xi_suppresses_antisymmetric_mode2_at_center_and_excites_at_edge() {
        let marimba = ModalPatch::default_marimba();
        assert!(marimba.has_spatial_modes);

        let sr = 48_000.0;
        let mut v_center = ModalSynthVoice::new(0, sr);
        let mut v_edge = ModalSynthVoice::new(1, sr);

        // `brightness_offset = -1.0` -> `strike_xi = 0.0` (exact bar center!)
        v_center.trigger(60, 0.85, 261.63, 1.0, 1.0, -1.0, 1.0, 0.002, 0.3, false, &marimba);
        // `brightness_offset = +1.0` -> `strike_xi = 0.95` (bar end!)
        v_edge.trigger(60, 0.85, 261.63, 1.0, 1.0, 1.0, 1.0, 0.002, 0.3, false, &marimba);

        // Mode 1 (`partials[0]`, symmetric) vs Mode 2 (`partials[1]`, antisymmetric with node at ξ = 0)
        let ratio_center = v_center.partials[1].gain / v_center.partials[0].gain.max(1.0e-6);
        let ratio_edge = v_edge.partials[1].gain / v_edge.partials[0].gain.max(1.0e-6);
        assert!(
            ratio_edge > ratio_center * 3.5,
            "Striking bar edge (ratio={ratio_edge:.3}) should excite antisymmetric Mode 2 much more strongly than center node (ratio={ratio_center:.3})"
        );
        // Two-body Hertzian contact duration shrinks on harder blows (`v_rel^-0.2`)
        let mut v_soft = ModalSynthVoice::new(2, sr);
        let mut v_hard = ModalSynthVoice::new(3, sr);
        v_soft.trigger(60, 0.15, 261.63, 1.0, 0.5, 0.0, 1.0, 0.002, 0.3, false, &marimba);
        v_hard.trigger(60, 1.00, 261.63, 1.0, 1.8, 0.0, 1.0, 0.002, 0.3, false, &marimba);
        assert!(
            v_hard.tau_c_sec < v_soft.tau_c_sec,
            "Harder impact must shorten Hertzian tau_c ({} vs {})",
            v_hard.tau_c_sec,
            v_soft.tau_c_sec
        );
    }
}
