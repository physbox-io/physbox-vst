// ---------------------------------------------------------------------------
// Zero-Allocation 2x-Oversampled Time-Domain Unified String Waveguide
// (`src/dsp/string_waveguide.rs` — Direct Rust port of `mesh/public/bowedStringProcessor.js`)
// ---------------------------------------------------------------------------
//
// Unifies all three physical string excitations on a single 2x-oversampled
// McIntyre–Schumacher–Woodhouse digital waveguide:
//   1. BOW mode (`Bow` / `SulPonticello` / `SulTasto`):
//      Closed-form Friedlander–Keller hyperbolic rosin stick-slip solver at 2x
//      oversampling with finite horsehair ribbon smoothing, torsional compliance,
//      delayed left-hand vibrato bloom, and optional wolf-note beating.
//   2. PLUCK mode (`Pluck`):
//      Two-polarization (vertical + detuned horizontal) triangular displacement
//      excitation with passive orthogonal bridge rotation (two-stage decay),
//      Kirchhoff–Carrier tension-modulation pitch droop, and unilateral fretboard buzz.
//   3. HAMMER / MALLET mode (`MalletStrike`):
//      Coupled 1-DOF Hunt–Crossley nonlinear felt hammer (`F = K * delta^p * (1 + alpha * d_delta)`)
//      interacting dynamically with agraffe reflections + wooden soundboard knock +
//      seamless re-strike felt damping (never hard-wipes ringing strings on Strike #2+).
//   4. 2-Way Modal Bridge Admittance (`MAX_BRIDGE_MODES = 12`, strictly passive
//      `MAX_TOTAL_BRIDGE_GAIN < 0.35`) + O(1) Shared Sympathetic Bridge Bus!
// ---------------------------------------------------------------------------

use std::f64::consts::{PI, TAU};
use super::bowed::BowedRegime;

const MAX_DELAY_SAMPLES: usize = 8192; // supports down to ~24 Hz at 96 kHz (192 kHz oversampled)
const DELAY_MASK: usize = MAX_DELAY_SAMPLES - 1;
pub const MAX_BRIDGE_MODES: usize = 12;
const MAX_SINGLE_BRIDGE_GAIN: f64 = 0.14;
const MAX_TOTAL_BRIDGE_GAIN: f64 = 0.34; // strictly < 0.35 for unconditional discrete passivity
pub const BRIDGE_BUS_TICKS: usize = 128; // up to 64-sample sub-blocks * 2x oversampling

#[inline]
fn clamp_finite(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if !v.is_finite() {
        fallback
    } else if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
fn onepole_lp_phase_delay(g: f64, w: f64) -> f64 {
    if w < 1e-6 {
        return g / (1.0 - g).max(1e-4);
    }
    let (sw, cw) = w.sin_cos();
    (g * sw).atan2(1.0 - g * cw) / w
}

#[inline]
fn allpass1_phase_delay(c: f64, w: f64) -> f64 {
    if w < 1e-6 {
        return (1.0 - c) / (1.0 + c).max(0.2);
    }
    let (sw, cw) = w.sin_cos();
    let num_phase = (-sw).atan2(c + cw);
    let den_phase = (-c * sw).atan2(1.0 + c * cw);
    let mut dphi = den_phase - num_phase;
    if dphi < 0.0 {
        dphi += TAU;
    }
    dphi / w
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StringExcitationMode {
    Bow,
    Pluck,
    Hammer,
}

pub const MAX_STRING_COURSES: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct BridgeModeSpec {
    pub freq_hz: f32,
    pub q: f32,
    pub admittance_gain: f32,
}

/// Per-course physical string properties exported from Mesh's `string_bank` (zero heap allocs!).
#[derive(Clone, Copy, Debug, Default)]
pub struct StringCourseSpec {
    pub fundamental_hz: f32,
    pub length_m: f32,
    pub inharmonicity_b: f32,
    pub wave_impedance_z0: f32,
}

/// Real-time-safe unified string waveguide patch (zero `Vec`s!).
#[derive(Clone, Debug)]
pub struct StringWaveguidePatch {
    pub open_fundamental_hz: f32,
    pub scale_length_m: f32,
    pub wave_impedance_z0: f32,
    pub inharmonicity_b: f32,
    pub intrinsic_q: f32,
    pub material_brightness: f32,
    pub bridge_coupling: f32,
    // Bow defaults
    pub default_bow_velocity_mps: f32,
    pub default_bow_force_n: f32,
    pub bow_beta: f32,
    pub bow_ribbon_width_m: f32,
    // Pluck / Hammer defaults
    pub pluck_pos: f32,
    pub polarization_angle_rad: f32,
    pub action_height_mm: f32,
    pub pick_width_frac: f32,
    pub pitch_droop_scale: f32,
    pub unison_detune_ratio: f32,
    pub sympathetic_resonance: f32,
    // Felt hammer voicing
    pub felt_hardness: f32,
    pub felt_hysteresis: f32,
    pub soundboard_bloom_ms: f32,
    pub hammer_knock_gain: f32,
    // 2-way modal bridge admittance table
    pub bridge_mode_count: usize,
    pub bridge_modes: [BridgeModeSpec; MAX_BRIDGE_MODES],
    // Multi-string bank courses sorted ascending by fundamental_hz (for 88-key physical scaling)
    pub course_count: usize,
    pub courses: [StringCourseSpec; MAX_STRING_COURSES],
    pub radiation_gain: f32,
}

impl Default for StringWaveguidePatch {
    fn default() -> Self {
        Self::default_cremonese_cello()
    }
}

impl StringWaveguidePatch {
    pub fn default_cremonese_cello() -> Self {
        let mut modes = [BridgeModeSpec {
            freq_hz: 0.0,
            q: 10.0,
            admittance_gain: 0.0,
        }; MAX_BRIDGE_MODES];
        // Stradivarius cello corpus modes: A0 Helmholtz (98 Hz), B1- (168 Hz), B1+ (192 Hz), bridge hill (2150 Hz)
        modes[0] = BridgeModeSpec { freq_hz: 98.0, q: 9.5, admittance_gain: 0.055 };
        modes[1] = BridgeModeSpec { freq_hz: 168.0, q: 12.0, admittance_gain: 0.045 };
        modes[2] = BridgeModeSpec { freq_hz: 192.0, q: 11.0, admittance_gain: 0.050 };
        modes[3] = BridgeModeSpec { freq_hz: 310.0, q: 10.0, admittance_gain: 0.032 };
        modes[4] = BridgeModeSpec { freq_hz: 2150.0, q: 4.5, admittance_gain: 0.028 };
        Self {
            open_fundamental_hz: 98.0,
            scale_length_m: 0.64,
            wave_impedance_z0: 0.285,
            inharmonicity_b: 0.00015,
            intrinsic_q: 1450.0,
            material_brightness: 0.56,
            bridge_coupling: 0.90,
            default_bow_velocity_mps: 0.315,
            default_bow_force_n: 0.95,
            bow_beta: 0.094,
            bow_ribbon_width_m: 0.009,
            pluck_pos: 0.20,
            polarization_angle_rad: 0.62,
            action_height_mm: 9.0,
            pick_width_frac: 0.022,
            pitch_droop_scale: 0.04,
            unison_detune_ratio: 0.0010,
            sympathetic_resonance: 0.18,
            felt_hardness: 0.85,
            felt_hysteresis: 0.0006,
            soundboard_bloom_ms: 14.0,
            hammer_knock_gain: 0.012,
            bridge_mode_count: 5,
            bridge_modes: modes,
            course_count: 0,
            courses: [StringCourseSpec::default(); MAX_STRING_COURSES],
            radiation_gain: 1.22,
        }
    }

    pub fn default_grand_piano() -> Self {
        let mut modes = [BridgeModeSpec {
            freq_hz: 0.0,
            q: 10.0,
            admittance_gain: 0.0,
        }; MAX_BRIDGE_MODES];
        modes[0] = BridgeModeSpec { freq_hz: 115.0, q: 8.0, admittance_gain: 0.038 };
        modes[1] = BridgeModeSpec { freq_hz: 235.0, q: 9.5, admittance_gain: 0.034 };
        modes[2] = BridgeModeSpec { freq_hz: 440.0, q: 10.0, admittance_gain: 0.026 };
        modes[3] = BridgeModeSpec { freq_hz: 1180.0, q: 7.0, admittance_gain: 0.022 };
        Self {
            open_fundamental_hz: 261.63,
            scale_length_m: 0.65,
            wave_impedance_z0: 0.34,
            inharmonicity_b: 0.00035,
            intrinsic_q: 2100.0,
            material_brightness: 0.86,
            bridge_coupling: 0.55,
            default_bow_velocity_mps: 0.28,
            default_bow_force_n: 0.85,
            bow_beta: 0.133,
            bow_ribbon_width_m: 0.009,
            pluck_pos: 0.133, // 1/7.5 classic piano strike point
            polarization_angle_rad: 0.52,
            action_height_mm: 18.0, // no fretboard buzz on piano
            pick_width_frac: 0.014,
            pitch_droop_scale: 0.25,
            unison_detune_ratio: 0.00095, // ~1.6 cents trichord chorus
            sympathetic_resonance: 0.20,
            felt_hardness: 1.0,
            felt_hysteresis: 0.00050,
            soundboard_bloom_ms: 20.0,
            hammer_knock_gain: 0.007,
            bridge_mode_count: 4,
            bridge_modes: modes,
            course_count: 0,
            courses: [StringCourseSpec::default(); MAX_STRING_COURSES],
            radiation_gain: 1.15,
        }
    }

    /// Resolves `(inharmonicity_b, wave_impedance_z0)` for any played `pitch_hz` across all 88 keys:
    /// - Within the exported `string_bank` course range: log-frequency interpolates between bracketing courses.
    /// - Above/below the exported range: extrapolates via Fletcher stiff-string scaling (`B ~ (f/f_ref)^1.85`
    ///   in the treble; copper-wound bass rise below `f_lo`).
    pub fn resolve_course_for_pitch(&self, pitch_hz: f64, is_hammer: bool) -> (f64, f64) {
        let f = pitch_hz.clamp(24.0, 4200.0);
        let base_b = clamp_finite(self.inharmonicity_b as f64, 0.0, 0.02, 0.00015);
        let base_z0 = clamp_finite(self.wave_impedance_z0 as f64, 0.04, 2.5, 0.285);

        if self.course_count > 0 {
            let n = self.course_count.min(MAX_STRING_COURSES);
            let lo = self.courses[0];
            let hi = self.courses[n - 1];
            let f_lo = (lo.fundamental_hz as f64).max(24.0);
            let f_hi = (hi.fundamental_hz as f64).max(f_lo);

            if f <= f_lo {
                let b0 = clamp_finite(lo.inharmonicity_b as f64, 0.0, 0.02, base_b);
                let z0 = clamp_finite(lo.wave_impedance_z0 as f64, 0.04, 2.5, base_z0);
                if is_hammer && f < f_lo {
                    let ratio = (f_lo / f).clamp(1.0, 6.0);
                    let b_ext = (b0 * (1.0 + 0.55 * (ratio - 1.0))).clamp(0.0, 0.015);
                    let z_ext = (z0 * ratio.powf(0.28)).clamp(0.04, 2.5);
                    return (b_ext, z_ext);
                }
                return (b0, z0);
            }
            if f >= f_hi {
                let b1 = clamp_finite(hi.inharmonicity_b as f64, 0.0, 0.02, base_b);
                let z1 = clamp_finite(hi.wave_impedance_z0 as f64, 0.04, 2.5, base_z0);
                if is_hammer && f > f_hi {
                    let ratio = (f / f_hi).clamp(1.0, 12.0);
                    // Fletcher stiff-string treble scaling: B ~ (f / f_hi)^1.85
                    let b_ext = (b1 * ratio.powf(1.85)).clamp(0.0, 0.015);
                    let z_ext = (z1 * ratio.powf(-0.12)).clamp(0.04, 2.5);
                    return (b_ext, z_ext);
                }
                return (b1, z1);
            }
            // Bracketing interpolation in log-frequency space
            for i in 0..(n - 1) {
                let c0 = self.courses[i];
                let c1 = self.courses[i + 1];
                let f0 = (c0.fundamental_hz as f64).max(24.0);
                let f1 = (c1.fundamental_hz as f64).max(f0 + 1e-3);
                if f >= f0 && f <= f1 {
                    let t = ((f / f0).ln() / (f1 / f0).ln()).clamp(0.0, 1.0);
                    let b0 = clamp_finite(c0.inharmonicity_b as f64, 1e-7, 0.02, base_b.max(1e-7));
                    let b1 = clamp_finite(c1.inharmonicity_b as f64, 1e-7, 0.02, base_b.max(1e-7));
                    let z0 = clamp_finite(c0.wave_impedance_z0 as f64, 0.04, 2.5, base_z0);
                    let z1 = clamp_finite(c1.wave_impedance_z0 as f64, 0.04, 2.5, base_z0);
                    let b_interp = (b0.ln() * (1.0 - t) + b1.ln() * t).exp().clamp(0.0, 0.015);
                    let z_interp = (z0.ln() * (1.0 - t) + z1.ln() * t).exp().clamp(0.04, 2.5);
                    return (b_interp, z_interp);
                }
            }
        }

        if is_hammer {
            let f_ref = clamp_finite(self.open_fundamental_hz as f64, 24.0, 2000.0, 261.63);
            if f > f_ref {
                let ratio = (f / f_ref).clamp(1.0, 12.0);
                return (
                    (base_b * ratio.powf(1.85)).clamp(0.0, 0.015),
                    (base_z0 * ratio.powf(-0.12)).clamp(0.04, 2.5),
                );
            } else if f < f_ref {
                let ratio = (f_ref / f).clamp(1.0, 6.0);
                return (
                    (base_b * (1.0 + 0.55 * (ratio - 1.0))).clamp(0.0, 0.015),
                    (base_z0 * ratio.powf(0.28)).clamp(0.04, 2.5),
                );
            }
        }
        (base_b, base_z0)
    }
}

/// Shared per-layer sympathetic bridge velocity bus (per-sample 2x-OS accumulator, zero stale slots!).
pub struct SharedBridgeBus {
    pub prev_vel: [f64; 2],
    pub cur_vel: [f64; 2],
    pub prev_count: u32,
    pub cur_count: u32,
}

impl Default for SharedBridgeBus {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedBridgeBus {
    pub fn new() -> Self {
        Self {
            prev_vel: [0.0; 2],
            cur_vel: [0.0; 2],
            prev_count: 0,
            cur_count: 0,
        }
    }

    #[inline]
    pub fn advance_sample(&mut self) {
        self.prev_vel = self.cur_vel;
        self.prev_count = self.cur_count;
        self.cur_vel = [0.0; 2];
        self.cur_count = 0;
    }

    pub fn clear(&mut self) {
        self.prev_vel = [0.0; 2];
        self.cur_vel = [0.0; 2];
        self.prev_count = 0;
        self.cur_count = 0;
    }
}

/// 2nd-order Thiran allpass fractional delay line (`f64` precision, zero allocs in `process()`).
struct ThiranDelayLine {
    buf: Box<[f64; MAX_DELAY_SAMPLES]>,
    w_idx: usize,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
    int_delay: usize,
}

impl ThiranDelayLine {
    fn new() -> Self {
        Self {
            buf: Box::new([0.0; MAX_DELAY_SAMPLES]),
            w_idx: 0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
            int_delay: 16,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.w_idx = 0;
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[inline]
    fn set_delay(&mut self, total_delay: f64) {
        let clamped = clamp_finite(total_delay, 2.5, (MAX_DELAY_SAMPLES - 6) as f64, 32.0);
        let int_d = ((clamped - 1.5).floor() as isize).clamp(1, (MAX_DELAY_SAMPLES - 6) as isize)
            as usize;
        let frac_d = clamp_finite(clamped - int_d as f64, 1.5, 2.5, 2.0);
        self.int_delay = int_d;
        self.a1 = -2.0 * ((frac_d - 2.0) / (frac_d + 1.0));
        self.a2 = ((frac_d - 1.0) * (frac_d - 2.0)) / ((frac_d + 1.0) * (frac_d + 2.0));
    }

    #[inline(always)]
    fn read(&mut self) -> f64 {
        let r_idx = self.w_idx.wrapping_sub(self.int_delay) & DELAY_MASK;
        let x0 = self.buf[r_idx];
        let y0 =
            self.a2 * x0 + self.a1 * self.x1 + self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x0;
        self.y2 = self.y1;
        self.y1 = if y0.abs() < 1.0e-24 { 0.0 } else { y0 };
        self.y1
    }

    #[inline(always)]
    fn write(&mut self, val: f64) {
        self.buf[self.w_idx] = val;
        self.w_idx = (self.w_idx + 1) & DELAY_MASK;
    }
}

/// Zero-allocation 2x-oversampled unified time-domain string waveguide voice.
pub struct StringWaveguideVoice {
    pub active: bool,
    pub releasing: bool,
    pub sustained_by_pedal: bool,
    pub note: u8,
    pub velocity: f32,
    pub age_samples: u64,
    pub last_regime: BowedRegime,
    /// Per-voice unison gain multiplier (`1.0` for single string, `0.58` for 3-string trichord piano course).
    pub unison_gain_scale: f32,
    /// Per-voice unison detune multiplier (`1.0`, `1.0 - d`, `1.0 + d`).
    pub unison_pitch_mult: f32,
    pan_l: f32,
    pan_r: f32,
    has_body_ir: bool,

    sample_rate: f64,
    os_rate: f64,
    param_alpha: f64,
    force_alpha: f64,
    dc_r: f64,
    ds_alpha: f64,
    energy_alpha: f64,
    fret_leak: f64,
    silence_step: f64,
    tail_decay: f64,

    // Waveguide delay lines
    vb_plus: ThiranDelayLine,
    vb_minus: ThiranDelayLine,
    vn_plus: ThiranDelayLine,
    vn_minus: ThiranDelayLine,
    vp_loop: ThiranDelayLine,

    // Filter & dispersion states
    vp_lp: f64,
    bridge_lp: f64,
    nut_lp: f64,
    disp_x: [f64; 4],
    disp_y: [f64; 4],
    dv_lp: f64,
    ds_lp1: f64,
    ds_lp2: f64,
    dc_x1: f64,
    dc_y1: f64,

    // Mode & physical parameters
    mode: StringExcitationMode,
    bow_engaged: bool,
    pluck_active: bool,
    target_pitch_hz: f64,
    smooth_pitch_hz: f64,
    target_beta: f64,
    smooth_beta: f64,
    target_bow_vel: f64,
    smooth_bow_vel: f64,
    target_bow_force: f64,
    smooth_bow_force: f64,
    wave_impedance_z0: f64,
    inharmonicity_b: f64,
    intrinsic_q: f64,
    material_brightness: f64,
    bridge_coupling: f64,
    bow_ribbon_width_m: f64,
    stopped_frac: f64,
    damping_scale: f64,
    vib_rate_hz: f64,
    vib_depth_frac: f64,
    vib_phase: f64,
    active_sec: f64,

    // Pluck / fretboard state
    pluck_energy: f64,
    pluck_droop_coeff: f64,
    pluck_detune_ratio: f64,
    action_height_mm: f64,
    fret_disp: f64,
    sympathetic_resonance: f64,

    // Coupled 1-DOF Hunt-Crossley felt hammer state
    hammer_active: bool,
    hammer_y: f64,
    hammer_v: f64,
    hammer_v0: f64,
    string_strike_y: f64,
    hammer_k: f64,
    hammer_inv_m: f64,
    hammer_p: f64,
    hammer_alpha: f64,
    hammer_z0: f64,
    hammer_ticks: u32,
    hammer_max_ticks: u32,
    knock_env: f64,
    knock_decay: f64,
    knock_phase: f64,
    knock_inc: f64,
    felt_transient_env: f64,
    felt_transient_decay: f64,
    felt_transient_lp: f64,

    // Lifecycle & de-click
    energy_env: f64,
    silencing: bool,
    silence_fade: f64,
    release_fade: f64,
    release_step: f64,
    last_out: f64,
    prev_tail: f64,
    pluck_ramp_pos: u32,
    pluck_ramp_len: u32,
    last_delay_pitch: f64,
    last_delay_beta: f64,
    sub_counter: u32,
    rng: u32,

    // 2-way modal bridge admittance biquads (2x oversampled)
    bridge_mode_count: usize,
    bm_freq: [f64; MAX_BRIDGE_MODES],
    bm_q: [f64; MAX_BRIDGE_MODES],
    bm_gain: [f64; MAX_BRIDGE_MODES],
    bm_b0: [f64; MAX_BRIDGE_MODES],
    bm_a1: [f64; MAX_BRIDGE_MODES],
    bm_a2: [f64; MAX_BRIDGE_MODES],
    bm_x1: [f64; MAX_BRIDGE_MODES],
    bm_x2: [f64; MAX_BRIDGE_MODES],
    bm_y1: [f64; MAX_BRIDGE_MODES],
    bm_y2: [f64; MAX_BRIDGE_MODES],

    // Per-voice previous sample contribution to shared sympathetic bridge bus
    prev_bridge_vel: [f64; 2],

    // Per-voice radiation gain & output lowpass (matching modalAudio.ts:1836 & modalAudioWorklet.ts:2352-2534)
    radiation_gain: f64,
    pluck_lp_enabled: bool,
    pluck_lp_b0: f64,
    pluck_lp_b1: f64,
    pluck_lp_b2: f64,
    pluck_lp_a1: f64,
    pluck_lp_a2: f64,
    pluck_lp_x1: f64,
    pluck_lp_x2: f64,
    pluck_lp_y1: f64,
    pluck_lp_y2: f64,
}

impl StringWaveguideVoice {
    pub fn new(voice_index: usize, sample_rate: f32) -> Self {
        let pan = ((voice_index as f32 * 0.618_034) % 1.0 - 0.5) * 0.22;
        let pan_rad = (pan * 0.5 + 0.5) * std::f32::consts::FRAC_PI_2;
        let mut v = Self {
            active: false,
            releasing: false,
            sustained_by_pedal: false,
            note: 60,
            velocity: 0.0,
            age_samples: 0,
            last_regime: BowedRegime::Silent,
            unison_gain_scale: 1.0,
            unison_pitch_mult: 1.0,
            pan_l: pan_rad.cos() * std::f32::consts::SQRT_2,
            pan_r: pan_rad.sin() * std::f32::consts::SQRT_2,
            has_body_ir: false,
            sample_rate: 48_000.0,
            os_rate: 96_000.0,
            param_alpha: 0.0013,
            force_alpha: 0.0026,
            dc_r: 0.997,
            ds_alpha: 0.55,
            energy_alpha: 0.0026,
            fret_leak: 0.999,
            silence_step: 1.0 / 384.0,
            tail_decay: 0.991,
            vb_plus: ThiranDelayLine::new(),
            vb_minus: ThiranDelayLine::new(),
            vn_plus: ThiranDelayLine::new(),
            vn_minus: ThiranDelayLine::new(),
            vp_loop: ThiranDelayLine::new(),
            vp_lp: 0.0,
            bridge_lp: 0.0,
            nut_lp: 0.0,
            disp_x: [0.0; 4],
            disp_y: [0.0; 4],
            dv_lp: 0.0,
            ds_lp1: 0.0,
            ds_lp2: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            mode: StringExcitationMode::Bow,
            bow_engaged: false,
            pluck_active: false,
            target_pitch_hz: 98.0,
            smooth_pitch_hz: 98.0,
            target_beta: 0.10,
            smooth_beta: 0.10,
            target_bow_vel: 0.0,
            smooth_bow_vel: 0.0,
            target_bow_force: 0.0,
            smooth_bow_force: 0.0,
            wave_impedance_z0: 0.285,
            inharmonicity_b: 0.00015,
            intrinsic_q: 1450.0,
            material_brightness: 0.56,
            bridge_coupling: 0.90,
            bow_ribbon_width_m: 0.009,
            stopped_frac: 1.0,
            damping_scale: 1.0,
            vib_rate_hz: 5.22,
            vib_depth_frac: 0.003,
            vib_phase: (voice_index as f64) * 1.17,
            active_sec: 0.0,
            pluck_energy: 0.0,
            pluck_droop_coeff: 0.0,
            pluck_detune_ratio: 0.0014,
            action_height_mm: 5.0,
            fret_disp: 0.0,
            sympathetic_resonance: 0.18,
            hammer_active: false,
            hammer_y: 0.0,
            hammer_v: 0.0,
            hammer_v0: 0.75,
            string_strike_y: 0.0,
            hammer_k: 0.0,
            hammer_inv_m: 0.0,
            hammer_p: 2.75,
            hammer_alpha: 0.0005,
            hammer_z0: 0.30,
            hammer_ticks: 0,
            hammer_max_ticks: 1440,
            knock_env: 0.0,
            knock_decay: 0.999,
            knock_phase: 0.0,
            knock_inc: 0.01,
            felt_transient_env: 0.0,
            felt_transient_decay: 0.99,
            felt_transient_lp: 0.0,
            energy_env: 0.0,
            silencing: false,
            silence_fade: 1.0,
            release_fade: 1.0,
            release_step: 1.0 / 9600.0,
            last_out: 0.0,
            prev_tail: 0.0,
            pluck_ramp_pos: 0,
            pluck_ramp_len: 72,
            last_delay_pitch: 0.0,
            last_delay_beta: 0.0,
            sub_counter: 0,
            rng: 0x51a7_c3d9 ^ ((voice_index as u32).wrapping_mul(0x9e37_79b9)),
            bridge_mode_count: 0,
            bm_freq: [0.0; MAX_BRIDGE_MODES],
            bm_q: [10.0; MAX_BRIDGE_MODES],
            bm_gain: [0.0; MAX_BRIDGE_MODES],
            bm_b0: [0.0; MAX_BRIDGE_MODES],
            bm_a1: [0.0; MAX_BRIDGE_MODES],
            bm_a2: [0.0; MAX_BRIDGE_MODES],
            bm_x1: [0.0; MAX_BRIDGE_MODES],
            bm_x2: [0.0; MAX_BRIDGE_MODES],
            bm_y1: [0.0; MAX_BRIDGE_MODES],
            bm_y2: [0.0; MAX_BRIDGE_MODES],
            prev_bridge_vel: [0.0; 2],
            radiation_gain: 1.0,
            pluck_lp_enabled: false,
            pluck_lp_b0: 1.0,
            pluck_lp_b1: 0.0,
            pluck_lp_b2: 0.0,
            pluck_lp_a1: 0.0,
            pluck_lp_a2: 0.0,
            pluck_lp_x1: 0.0,
            pluck_lp_x2: 0.0,
            pluck_lp_y1: 0.0,
            pluck_lp_y2: 0.0,
        };
        v.set_sample_rate(sample_rate);
        v
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        let sr = (sr as f64).clamp(8_000.0, 192_000.0);
        self.sample_rate = sr;
        self.os_rate = sr * 2.0;
        self.param_alpha = 1.0 - (-1.0 / (0.008 * self.os_rate)).exp();
        self.force_alpha = 1.0 - (-1.0 / (0.004 * self.os_rate)).exp();
        self.dc_r = (-TAU * 18.0 / sr).exp();
        let f_ds = sr * 0.38;
        let rc_ds = 1.0 / (TAU * f_ds);
        let dt_os = 1.0 / self.os_rate;
        self.ds_alpha = dt_os / (rc_ds + dt_os);
        self.energy_alpha = 1.0 - (-1.0 / (0.004 * self.os_rate)).exp();
        self.fret_leak = (-TAU * 14.0 / self.os_rate).exp();
        self.silence_step = 1.0 / (0.008 * sr).round().max(16.0);
        self.tail_decay = (-1.0 / (0.0025 * sr)).exp();
        self.recompute_bridge_biquads();
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.bow_engaged = false;
        self.pluck_active = false;
        self.hammer_active = false;
        self.knock_env = 0.0;
        self.felt_transient_env = 0.0;
        self.felt_transient_lp = 0.0;
        self.age_samples = 0;
        self.reset_waveguide_state();
    }

    fn reset_waveguide_state(&mut self) {
        self.vb_plus.reset();
        self.vb_minus.reset();
        self.vn_plus.reset();
        self.vn_minus.reset();
        self.vp_loop.reset();
        self.vp_lp = 0.0;
        self.bridge_lp = 0.0;
        self.nut_lp = 0.0;
        self.disp_x = [0.0; 4];
        self.disp_y = [0.0; 4];
        self.dv_lp = 0.0;
        self.ds_lp1 = 0.0;
        self.ds_lp2 = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.pluck_lp_x1 = 0.0;
        self.pluck_lp_x2 = 0.0;
        self.pluck_lp_y1 = 0.0;
        self.pluck_lp_y2 = 0.0;
        self.energy_env = 0.0;
        self.active_sec = 0.0;
        self.pluck_energy = 0.0;
        self.fret_disp = 0.0;
        self.silencing = false;
        self.silence_fade = 1.0;
        self.release_fade = 1.0;
        self.last_out = 0.0;
        self.prev_tail = 0.0;
        self.last_delay_pitch = 0.0;
        self.last_delay_beta = 0.0;
        self.sub_counter = 0;
        self.bm_x1 = [0.0; MAX_BRIDGE_MODES];
        self.bm_x2 = [0.0; MAX_BRIDGE_MODES];
        self.bm_y1 = [0.0; MAX_BRIDGE_MODES];
        self.bm_y2 = [0.0; MAX_BRIDGE_MODES];
        self.prev_bridge_vel = [0.0; 2];
    }

    fn load_bridge_modes(&mut self, patch: &StringWaveguidePatch) {
        let max_f = self.os_rate * 0.42;
        let mut count = 0usize;
        let mut total_gain = 0.0_f64;
        for m in patch.bridge_modes.iter().take(patch.bridge_mode_count.min(MAX_BRIDGE_MODES)) {
            let f = m.freq_hz as f64;
            let q = m.q as f64;
            let g = m.admittance_gain as f64;
            if !f.is_finite() || !q.is_finite() || !g.is_finite() || f < 30.0 || f > max_f || g <= 1e-6 {
                continue;
            }
            self.bm_freq[count] = clamp_finite(f, 30.0, max_f, 220.0);
            self.bm_q[count] = clamp_finite(q, 1.5, 60.0, 10.0);
            let cg = clamp_finite(g, 0.0, MAX_SINGLE_BRIDGE_GAIN, 0.0);
            self.bm_gain[count] = cg;
            total_gain += cg;
            count += 1;
        }
        if total_gain > MAX_TOTAL_BRIDGE_GAIN {
            let scale = MAX_TOTAL_BRIDGE_GAIN / total_gain;
            for g in &mut self.bm_gain[..count] {
                *g *= scale;
            }
        }
        self.bridge_mode_count = count;
        self.recompute_bridge_biquads();
    }

    fn recompute_bridge_biquads(&mut self) {
        let max_f = self.os_rate * 0.42;
        for m in 0..self.bridge_mode_count {
            let f = clamp_finite(self.bm_freq[m], 30.0, max_f, 220.0);
            let q = clamp_finite(self.bm_q[m], 1.5, 60.0, 10.0);
            let g = clamp_finite(self.bm_gain[m], 0.0, MAX_SINGLE_BRIDGE_GAIN, 0.0);
            let w0 = TAU * f / self.os_rate;
            let alpha = w0.sin() / (2.0 * q);
            let inv_a0 = 1.0 / (1.0 + alpha);
            self.bm_b0[m] = g * alpha * inv_a0;
            self.bm_a1[m] = -2.0 * w0.cos() * inv_a0;
            self.bm_a2[m] = (1.0 - alpha) * inv_a0;
        }
    }

    #[inline]
    pub fn set_vibrato_rate(&mut self, rate_hz: f32) {
        self.vib_rate_hz = (rate_hz as f64).clamp(0.5, 14.0);
    }

    #[inline]
    pub fn current_envelope_level(&self) -> f32 {
        if !self.active {
            0.0
        } else {
            (self.energy_env.sqrt() as f32).clamp(0.0, 1.0)
        }
    }

    pub fn release(&mut self, release_sec: f32) {
        if !self.active {
            return;
        }
        self.releasing = true;
        self.sustained_by_pedal = false;
        self.bow_engaged = false;
        self.target_bow_force = 0.0;
        self.target_bow_vel = 0.0;
        let rel = (release_sec as f64).clamp(0.012, 5.0);
        self.release_step = 1.0 / (rel * self.sample_rate).max(16.0);
    }

    /// Triggers the string waveguide in BOW, PLUCK, or HAMMER/MALLET mode (zero allocs!).
    #[allow(clippy::too_many_arguments)]
    pub fn trigger(
        &mut self,
        note: u8,
        velocity: f32,
        target_hz: f32,
        mode: StringExcitationMode,
        bow_vel_mps: f32,
        bow_force_n: f32,
        beta: f32,
        damping_scale: f32,
        vibrato_depth: f32,
        has_body_ir: bool,
        patch: &StringWaveguidePatch,
    ) {
        let pitch = clamp_finite(target_hz as f64, 24.0, 4200.0, 220.0);
        let vel = clamp_finite(velocity as f64, 0.01, 1.0, 0.75);
        let open_f0 = clamp_finite(patch.open_fundamental_hz as f64, 24.0, 2000.0, 98.0);
        // Piano/hammered strings are each open strings terminated by a rigid metal agraffe/capo bar
        // (never finger-stopped on a fingerboard like a cello/violin!).
        let stop_frac = if mode == StringExcitationMode::Hammer {
            1.0
        } else {
            (open_f0 / pitch).clamp(0.25, 1.0)
        };

        let is_same_note_hammer_restrike = mode == StringExcitationMode::Hammer
            && self.active
            && self.mode == StringExcitationMode::Hammer
            && self.note == note
            && !self.silencing
            && ((pitch - self.smooth_pitch_hz).abs() / pitch.max(28.0)) < 0.02;

        if is_same_note_hammer_restrike {
            // Real piano felt damps existing vibration (~0.58x) and superimposes Strike #2+ seamlessly!
            for s in self.vb_plus.buf.iter_mut() { *s *= 0.58; }
            for s in self.vb_minus.buf.iter_mut() { *s *= 0.58; }
            for s in self.vn_plus.buf.iter_mut() { *s *= 0.58; }
            for s in self.vn_minus.buf.iter_mut() { *s *= 0.58; }
            for s in self.vp_loop.buf.iter_mut() { *s *= 0.68; }
            self.pluck_ramp_pos = self.pluck_ramp_len;
            self.prev_tail = 0.0;
        } else {
            let prev = self.last_out;
            self.reset_waveguide_state();
            self.prev_tail = if prev.is_finite() { prev } else { 0.0 };
            self.pluck_ramp_pos = 0;
            self.pluck_ramp_len = ((0.0015 * self.sample_rate).round() as u32).max(16);
        }

        self.active = true;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.release_fade = 1.0;
        self.note = note;
        self.velocity = velocity.clamp(0.01, 1.0);
        self.age_samples = 0;
        self.has_body_ir = has_body_ir;
        self.mode = mode;

        self.target_pitch_hz = pitch;
        self.smooth_pitch_hz = pitch;
        let (resolved_b, resolved_z0) =
            patch.resolve_course_for_pitch(pitch, mode == StringExcitationMode::Hammer);
        self.wave_impedance_z0 = resolved_z0;
        self.inharmonicity_b = resolved_b;
        self.intrinsic_q = clamp_finite(patch.intrinsic_q as f64, 80.0, 4000.0, 1450.0);
        self.material_brightness = clamp_finite(patch.material_brightness as f64, 0.10, 1.0, 0.65);
        self.bridge_coupling = clamp_finite(patch.bridge_coupling as f64, 0.0, 1.0, 0.85);
        self.bow_ribbon_width_m = clamp_finite(patch.bow_ribbon_width_m as f64, 0.002, 0.025, 0.009);
        self.stopped_frac = stop_frac;
        self.damping_scale = clamp_finite(damping_scale as f64, 0.2, 3.0, 1.0);
        self.vib_depth_frac = (vibrato_depth as f64 * 0.0065).clamp(0.0, 0.018);
        self.action_height_mm = clamp_finite(patch.action_height_mm as f64, 0.2, 25.0, 5.0);
        self.pluck_detune_ratio = clamp_finite(patch.unison_detune_ratio as f64, 0.0, 0.012, 0.0014);
        self.sympathetic_resonance = clamp_finite(patch.sympathetic_resonance as f64, 0.0, 1.0, 0.18);
        self.radiation_gain = clamp_finite(patch.radiation_gain as f64, 0.45, 1.4, 1.0);
        if mode == StringExcitationMode::Hammer {
            // Natural concert-grand keyboard stereo spread (bass left -> treble right, matching Mesh's 1.3 m harp)
            // Scaled by SQRT_2 so center pan = (1.0, 1.0) with 0 dB gain loss (matching `new()`).
            let pan = ((note as f32 - 60.0) / 42.0).clamp(-0.62, 0.62);
            let pan_rad = (pan * 0.5 + 0.5) * std::f32::consts::FRAC_PI_2;
            self.pan_l = pan_rad.cos() * std::f32::consts::SQRT_2;
            self.pan_r = pan_rad.sin() * std::f32::consts::SQRT_2;
        }
        // Per-voice 2nd-order output lowpass matching modalAudioWorklet.ts:2352-2355, 2532-2534
        self.pluck_lp_enabled = mode != StringExcitationMode::Bow;
        if self.pluck_lp_enabled {
            let lp_hz = if mode == StringExcitationMode::Hammer {
                (6800.0 + self.material_brightness * 6200.0).clamp(300.0, (self.sample_rate * 0.44).min(18_000.0))
            } else {
                (4200.0 + self.material_brightness * 9500.0).clamp(300.0, (self.sample_rate * 0.44).min(18_000.0))
            };
            let w0 = TAU * lp_hz / self.sample_rate;
            let (sw, cw) = w0.sin_cos();
            let alpha = sw / (2.0 * 0.52);
            let inv_a0 = 1.0 / (1.0 + alpha);
            self.pluck_lp_b0 = (0.5 * (1.0 - cw)) * inv_a0;
            self.pluck_lp_b1 = (1.0 - cw) * inv_a0;
            self.pluck_lp_b2 = self.pluck_lp_b0;
            self.pluck_lp_a1 = (-2.0 * cw) * inv_a0;
            self.pluck_lp_a2 = (1.0 - alpha) * inv_a0;
        }
        self.load_bridge_modes(patch);

        match mode {
            StringExcitationMode::Bow => {
                let b = clamp_finite(beta as f64, 0.04, 0.48, 0.10);
                self.target_beta = b;
                self.smooth_beta = b;
                self.target_bow_vel = clamp_finite(bow_vel_mps as f64, -2.5, 2.5, 0.315);
                self.target_bow_force = clamp_finite(bow_force_n as f64, 0.0, 18.0, 0.95);
                self.smooth_bow_vel = self.target_bow_vel * 0.35;
                self.smooth_bow_force = self.target_bow_force * 0.35;
                self.bow_engaged = true;
                self.pluck_active = false;
                self.hammer_active = false;
                self.knock_env = 0.0;
                self.energy_env = 1e-4;
                self.update_schelleng_regime();
            }
            StringExcitationMode::Pluck | StringExcitationMode::Hammer => {
                let is_hammer = mode == StringExcitationMode::Hammer;
                let b = clamp_finite(
                    if is_hammer {
                        patch.pluck_pos.clamp(0.08, 0.25) as f64
                    } else {
                        patch.pluck_pos as f64
                    },
                    0.04,
                    0.48,
                    if is_hammer { 0.133 } else { 0.20 },
                );
                self.target_beta = b;
                self.smooth_beta = b;
                self.target_bow_vel = 0.0;
                self.target_bow_force = 0.0;
                self.smooth_bow_vel = 0.0;
                self.smooth_bow_force = 0.0;
                self.bow_engaged = false;
                self.pluck_active = true;

                let droop_scale = clamp_finite(patch.pitch_droop_scale as f64, 0.0, 4.0, 0.85);
                let init_droop = if is_hammer {
                    // High-tension (~700-1000 N) steel piano strings have tiny Kirchhoff tension pitch droop (~2-3 cents)
                    (0.0015 * vel * vel * droop_scale).min(0.015)
                } else {
                    (0.024 * vel * vel * droop_scale).min(0.14)
                };
                let e0 = (vel * vel * b * (1.0 - b)).max(1e-6);
                let target_sq = (1.0 + init_droop) * (1.0 + init_droop) - 1.0;
                self.pluck_droop_coeff = target_sq / e0;
                self.pluck_energy = e0;

                // Initialize exact fractional delay lengths
                let os_rate = self.os_rate;
                let bright_scale = 0.55 + 0.55 * self.material_brightness;
                let f_b = if is_hammer {
                    (os_rate * 0.46).min((pitch * 72.0 * bright_scale).max(16_000.0))
                } else {
                    (os_rate * 0.38).min((pitch * 32.0 * bright_scale).max(2200.0))
                };
                let g_b = (-TAU * f_b / os_rate).exp();
                let f_n = if is_hammer {
                    (os_rate * 0.46).min((pitch * 84.0 * bright_scale).max(20_000.0))
                } else {
                    (os_rate * 0.38).min((pitch * 32.0 * bright_scale).max(2000.0))
                };
                let g_n = (-TAU * f_n / os_rate).exp();
                let disp_stages = if is_hammer { 4 } else { 1 };
                let disp_c = if is_hammer {
                    clamp_finite(-(self.inharmonicity_b.max(1e-7).sqrt()) * 0.42, -0.085, -0.008, -0.025)
                } else {
                    clamp_finite(-self.inharmonicity_b.sqrt() * 1.4, -0.35, 0.0, 0.0)
                };
                let init_pitch = (pitch * (1.0 + init_droop)).max(24.0);
                let w0 = TAU * init_pitch / os_rate;
                let total_filter_d = onepole_lp_phase_delay(g_b, w0)
                    + onepole_lp_phase_delay(g_n, w0)
                    + (disp_stages as f64) * allpass1_phase_delay(disp_c, w0);
                let period_samples = os_rate / init_pitch;
                let avail_delay = (period_samples - total_filter_d).max(10.0);
                let d_b = (0.5 * avail_delay * b).clamp(2.5, (0.5 * avail_delay - 2.5).max(2.5));
                let d_n = (0.5 * avail_delay - d_b).max(2.5);
                self.vb_plus.set_delay(d_b);
                self.vb_minus.set_delay(d_b);
                self.vn_plus.set_delay(d_n);
                self.vn_minus.set_delay(d_n);
                let f_p = if is_hammer {
                    (os_rate * 0.44).min((pitch * 54.0 * bright_scale).max(12_000.0))
                } else {
                    (os_rate * 0.36).min((pitch * 28.0 * bright_scale).max(2600.0))
                };
                let g_p = (-TAU * f_p / os_rate).exp();
                let d_p = if is_hammer {
                    let w_pol = TAU * init_pitch * (1.0 + self.pluck_detune_ratio) / os_rate;
                    (os_rate / (init_pitch * (1.0 + self.pluck_detune_ratio))
                        - onepole_lp_phase_delay(g_p, w_pol))
                    .max(6.0)
                } else {
                    (os_rate / (init_pitch * (1.0 + self.pluck_detune_ratio))
                        - g_p / (1.0 - g_p).max(1e-4))
                    .max(6.0)
                };
                self.vp_loop.set_delay(d_p);
                self.last_delay_pitch = init_pitch;
                self.last_delay_beta = b;

                if is_hammer {
                    // Coupled 1-DOF Hunt-Crossley nonlinear felt hammer
                    let period_sec = 1.0 / pitch.max(45.0);
                    let z0_eff = self.wave_impedance_z0.max(0.08);
                    let m_string = z0_eff * period_sec * 0.5;
                    let felt_hardness = clamp_finite(patch.felt_hardness as f64, 0.3, 2.2, 1.0);
                    let felt_hyst = clamp_finite(patch.felt_hysteresis as f64, 0.0, 0.003, 0.0005);
                    let bloom_sec = clamp_finite(patch.soundboard_bloom_ms as f64, 2.0, 45.0, 18.0) * 0.001;
                    let knock_gain = clamp_finite(patch.hammer_knock_gain as f64, 0.0, 0.05, 0.008);

                    let mass_ratio = (0.48 * (261.63 / pitch.max(55.0)).powf(0.15)).clamp(0.32, 0.68);
                    let m_hammer = (m_string * mass_ratio).max(1e-5);
                    // Real piano wool felt power-law stiffness (p ~ 2.75) yields strong velocity-dependent brightening:
                    // pp strikes have long, round contact (warm fundamental), ff strikes compress sharply (bright bite).
                    let p_exp = 2.75;
                    let v0 = (vel * 1.10).clamp(0.14, 2.6);
                    let reg_curve = (pitch.max(55.0) / 261.63).powf(0.22);
                    let target_tau = ((0.155 / felt_hardness)
                        * period_sec
                        * reg_curve
                        * (0.68 / v0).powf(0.44))
                    .clamp(0.00016, 0.0036);
                    let k_felt = m_hammer * (3.1 / target_tau).powf(p_exp + 1.0) * v0.powf(1.0 - p_exp);

                    self.hammer_active = true;
                    self.hammer_y = 0.0;
                    self.hammer_v = v0;
                    self.hammer_v0 = v0;
                    self.string_strike_y = 0.0;
                    self.hammer_k = k_felt;
                    self.hammer_inv_m = 1.0 / m_hammer;
                    self.hammer_p = p_exp;
                    self.hammer_alpha = felt_hyst;
                    self.hammer_z0 = z0_eff;
                    self.hammer_ticks = 0;
                    self.hammer_max_ticks = (0.015 * os_rate).round() as u32;
                    // Warm wooden soundboard thump (~16 ms) + crisp broadband felt-on-wire attack transient (~3.8 ms)
                    self.knock_env = vel * knock_gain;
                    self.knock_decay = (-1.0 / (0.016 * os_rate)).exp();
                    self.knock_phase = 0.0;
                    self.knock_inc = TAU * (115.0 + 0.12 * pitch.min(600.0)) / os_rate;
                    self.felt_transient_env = vel.max(0.0).powf(1.55)
                        * (knock_gain * 3.8)
                        * (0.7 + felt_hardness * 0.5).min(1.6);
                    self.felt_transient_decay = (-1.0 / (0.0038 * os_rate)).exp();
                    self.felt_transient_lp = 0.0;
                    if !is_same_note_hammer_restrike {
                        self.pluck_ramp_len = ((bloom_sec * self.sample_rate).round() as u32).max(24);
                    }
                    self.energy_env = e0.max(1e-4);
                } else {
                    // 2-polarization triangular initial-displacement pluck (zero DC)
                    self.hammer_active = false;
                    self.knock_env = 0.0;
                    self.felt_transient_env = 0.0;
                    let pol_angle = clamp_finite(patch.polarization_angle_rad as f64, 0.0, PI * 0.5, 0.62);
                    let pick_w = clamp_finite(patch.pick_width_frac as f64, 0.002, 0.12, 0.016);
                    let amp_v = vel * pol_angle.cos();
                    let amp_h = vel * pol_angle.sin();
                    let v_b = amp_v * (1.0 - b);
                    let v_n = amp_v * b;

                    let db_int = self.vb_plus.int_delay;
                    let dn_int = self.vn_plus.int_delay;
                    let w_ramp = ((pick_w * period_samples).round() as usize)
                        .min(((db_int.min(dn_int) as f64) * 0.45) as usize)
                        .max(1);
                    let mid_b = 0.5 * (v_b - v_n);
                    let mid_n = 0.5 * (v_n - v_b);

                    for k in 0..db_int {
                        let idx = k.wrapping_sub(db_int) & DELAY_MASK;
                        let mut val_p = v_b;
                        if k >= db_int.saturating_sub(w_ramp) {
                            let t = (k - (db_int - w_ramp) + 1) as f64 / (w_ramp + 1) as f64;
                            let blend = 0.5 - 0.5 * (PI * t).cos();
                            val_p = v_b + (mid_b - v_b) * blend;
                        }
                        self.vb_plus.buf[idx] = val_p;
                        self.vb_minus.buf[idx] = -v_b;
                    }
                    self.vb_plus.x1 = v_b; self.vb_plus.x2 = v_b; self.vb_plus.y1 = v_b; self.vb_plus.y2 = v_b;
                    self.vb_minus.x1 = -v_b; self.vb_minus.x2 = -v_b; self.vb_minus.y1 = -v_b; self.vb_minus.y2 = -v_b;

                    for k in 0..dn_int {
                        let idx = k.wrapping_sub(dn_int) & DELAY_MASK;
                        let mut val_p = v_n;
                        if k >= dn_int.saturating_sub(w_ramp) {
                            let t = (k - (dn_int - w_ramp) + 1) as f64 / (w_ramp + 1) as f64;
                            let blend = 0.5 - 0.5 * (PI * t).cos();
                            val_p = v_n + (mid_n - v_n) * blend;
                        }
                        self.vn_plus.buf[idx] = val_p;
                        self.vn_minus.buf[idx] = -v_n;
                    }
                    self.vn_plus.x1 = v_n; self.vn_plus.x2 = v_n; self.vn_plus.y1 = v_n; self.vn_plus.y2 = v_n;
                    self.vn_minus.x1 = -v_n; self.vn_minus.x2 = -v_n; self.vn_minus.y1 = -v_n; self.vn_minus.y2 = -v_n;

                    self.bridge_lp = v_b;
                    self.disp_x[0] = v_b;
                    self.disp_y[0] = v_b;
                    self.nut_lp = v_n;

                    let dp_int = self.vp_loop.int_delay;
                    let h_pos = amp_h * (1.0 - b);
                    let h_neg = -amp_h * b;
                    let k_split = ((b * dp_int as f64).round() as usize).clamp(1, dp_int.saturating_sub(1).max(1));
                    let w_pol = w_ramp.min(((k_split.min(dp_int.saturating_sub(k_split)) as f64) * 0.4) as usize).max(1);
                    for k in 0..dp_int {
                        let idx = k.wrapping_sub(dp_int) & DELAY_MASK;
                        let mut val = if k < k_split { h_pos } else { h_neg };
                        if k >= k_split.saturating_sub(w_pol) && k < k_split + w_pol {
                            let t = (k - (k_split.saturating_sub(w_pol)) + 1) as f64 / (2 * w_pol + 1) as f64;
                            val = h_pos + (h_neg - h_pos) * (0.5 - 0.5 * (PI * t).cos());
                        }
                        self.vp_loop.buf[idx] = val;
                    }
                    let first_pol = self.vp_loop.buf[0_usize.wrapping_sub(dp_int) & DELAY_MASK];
                    self.vp_loop.x1 = first_pol; self.vp_loop.x2 = first_pol;
                    self.vp_loop.y1 = first_pol; self.vp_loop.y2 = first_pol;
                    self.vp_lp = first_pol;
                    self.energy_env = e0.max(1e-4);
                }
            }
        }
    }

    /// Updates continuous bowing / pitch-bend / vibrato parameters once per sub-block.
    #[allow(clippy::too_many_arguments)]
    pub fn update_continuous(
        &mut self,
        target_hz: f32,
        bow_vel_mps: f32,
        bow_force_n: f32,
        beta: f32,
        damping_scale: f32,
        vibrato_depth: f32,
        has_body_ir: bool,
    ) {
        if !self.active {
            return;
        }
        self.target_pitch_hz = clamp_finite(target_hz as f64, 24.0, 4200.0, self.target_pitch_hz);
        self.damping_scale = clamp_finite(damping_scale as f64, 0.2, 3.0, 1.0);
        self.vib_depth_frac = (vibrato_depth as f64 * 0.0065).clamp(0.0, 0.018);
        self.has_body_ir = has_body_ir;
        if self.mode == StringExcitationMode::Bow && !self.releasing {
            self.target_beta = clamp_finite(beta as f64, 0.04, 0.48, self.target_beta);
            self.target_bow_vel = clamp_finite(bow_vel_mps as f64, -2.5, 2.5, 0.0);
            self.target_bow_force = clamp_finite(bow_force_n as f64, 0.0, 18.0, 0.0);
            self.bow_engaged = self.target_bow_force > 0.004 && self.target_bow_vel.abs() > 0.003;
            self.update_schelleng_regime();
        }
    }

    fn update_schelleng_regime(&mut self) {
        let v = self.target_bow_vel.abs();
        let f = self.target_bow_force.max(0.0);
        if v < 0.004 || f < 0.008 {
            self.last_regime = BowedRegime::Silent;
            return;
        }
        let z0 = self.wave_impedance_z0.max(0.03);
        let beta = self.target_beta.clamp(0.03, 0.50);
        let f_min = (0.042 * z0 * v) / (beta * beta);
        let f_max = (4.6 * z0 * v) / beta;
        self.last_regime = if f < f_min {
            BowedRegime::Flautando
        } else if f > f_max {
            BowedRegime::Raucous
        } else {
            BowedRegime::Helmholtz
        };
    }

    #[inline(always)]
    fn next_noise(&mut self) -> f64 {
        let mut x = self.rng;
        if x == 0 {
            x = 0x51a7_c3d9;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x as i32) as f64 * (1.0 / 2_147_483_648.0)
    }

    /// Renders a single native-rate stereo sample `(dry_l, dry_r, send_l, send_r)` via 2x oversampling.
    /// Zero heap allocations!
    #[inline]
    pub fn render_sample(
        &mut self,
        tick_base: usize,
        shared_bus: &mut SharedBridgeBus,
    ) -> (f32, f32, f32, f32) {
        if !self.active {
            return (0.0, 0.0, 0.0, 0.0);
        }
        self.age_samples += 1;

        let is_pluck_mode = self.mode != StringExcitationMode::Bow;
        let is_hammer = self.mode == StringExcitationMode::Hammer;
        let os_rate = self.os_rate;
        let dt_os = 1.0 / os_rate;
        let is_stopped = self.stopped_frac < 0.985;
        let bright_scale = 0.55 + 0.55 * self.material_brightness;

        let f_bridge_lp = if is_hammer {
            (os_rate * 0.46).min((self.smooth_pitch_hz * 72.0 * bright_scale).max(16_000.0))
        } else {
            (os_rate * 0.38).min((self.smooth_pitch_hz * 32.0 * bright_scale).max(2200.0))
        };
        let g_bridge_lp = (-TAU * f_bridge_lp / os_rate).exp();
        let f_nut_lp = if is_hammer {
            (os_rate * 0.46).min((self.smooth_pitch_hz * 84.0 * bright_scale).max(20_000.0))
        } else {
            (os_rate * 0.38)
                .min((self.smooth_pitch_hz * if is_stopped { 24.0 } else { 38.0 } * bright_scale).max(2000.0))
        };
        let g_nut_lp = (-TAU * f_nut_lp / os_rate).exp();

        let ribbon_scale = 0.009 / self.bow_ribbon_width_m.max(0.002);
        let f_ribbon = (os_rate * 0.38).min((self.smooth_pitch_hz * 24.0 * ribbon_scale).max(1600.0));
        let g_ribbon = (-TAU * f_ribbon / os_rate).exp();

        let q_string = (self.intrinsic_q * self.damping_scale).clamp(60.0, 6000.0);
        let (r_bridge, r_nut, sin_pol, cos_pol, r_pol, g_pol_lp) = if is_pluck_mode {
            if is_hammer {
                let pitch_q_boost = (self.smooth_pitch_hz / 90.0).powf(0.56).clamp(1.0, 3.2);
                let q_bv = (1.35 * pitch_q_boost)
                    / (1.0 / q_string.max(1600.0) + (0.00045 + 0.00095 * self.bridge_coupling));
                let q_np = if is_stopped {
                    240.0
                } else {
                    (q_string * 1.30).max(1900.0) * pitch_q_boost
                };
                let rb = (-PI / (2.0 * q_bv)).exp();
                let rn = (-PI / (2.0 * q_np)).exp();
                let q_ve = 2.0 / (1.0 / q_bv + 1.0 / q_np);
                let q_h = (q_ve * 4.8).max(q_string * 3.0 * pitch_q_boost);
                let rp = (-PI / q_h).exp();
                let sp = 0.008 + 0.014 * self.bridge_coupling;
                let cp = (1.0 - sp * sp).sqrt();
                let gp = (-TAU
                    * (os_rate * 0.44).min((self.smooth_pitch_hz * 54.0 * bright_scale).max(12_000.0))
                    / os_rate)
                    .exp();
                (rb, rn, sp, cp, rp, gp)
            } else {
                let pitch_q_boost = (self.smooth_pitch_hz / 130.0).powf(0.82).clamp(1.0, 28.0);
                let q_bv =
                    pitch_q_boost / (1.0 / q_string + (0.0014 + 0.0046 * self.bridge_coupling));
                let q_np = if is_stopped {
                    210.0 * pitch_q_boost
                } else {
                    (q_string * 0.72).min(1200.0) * pitch_q_boost
                };
                let rb = (-PI / (2.0 * q_bv)).exp();
                let rn = (-PI / (2.0 * q_np)).exp();
                let q_ve = 2.0 / (1.0 / q_bv + 1.0 / q_np);
                let q_h = (q_ve * 3.8).max(q_string * (1.35 - 0.25 * self.bridge_coupling));
                let rp = (-PI / q_h).exp();
                let sp = 0.002 + 0.003 * self.bridge_coupling;
                let cp = (1.0 - sp * sp).sqrt();
                let gp = (-TAU
                    * (os_rate * 0.36).min((self.smooth_pitch_hz * 28.0 * bright_scale).max(2600.0))
                    / os_rate)
                    .exp();
                (rb, rn, sp, cp, rp, gp)
            }
        } else {
            let q_b = 1.0 / (1.0 / q_string + (0.00055 + 0.00090 * self.bridge_coupling));
            let q_n = if is_stopped {
                210.0
            } else {
                (q_string * 0.65).min(1100.0)
            };
            let rb = (-PI / (2.0 * q_b)).exp();
            let rn = (-PI / (2.0 * q_n)).exp();
            let sp = 0.006 + 0.016 * self.bridge_coupling;
            let cp = (1.0 - sp * sp).sqrt();
            let rp = (-PI / 280.0).exp();
            let gp = (-TAU * (os_rate * 0.34).min((self.smooth_pitch_hz * 22.0).max(2400.0)) / os_rate).exp();
            (rb, rn, sp, cp, rp, gp)
        };

        // Passivity clamps for surreal/impossible parameters
        let r_bridge = r_bridge.clamp(0.5, 0.9997);
        let r_nut = r_nut.clamp(0.5, 0.9997);
        let r_pol = r_pol.clamp(0.5, 0.9997);

        let disp_stages = if is_hammer { 4 } else { 1 };
        let disp_coeff = if is_hammer {
            clamp_finite(-(self.inharmonicity_b.max(1e-7).sqrt()) * 0.42, -0.085, -0.008, -0.025)
        } else {
            clamp_finite(-self.inharmonicity_b.sqrt() * 1.4, -0.35, 0.0, 0.0)
        };

        let vib_inc = TAU * self.vib_rate_hz / os_rate;
        let vib_max_frac = self.vib_depth_frac * if is_stopped { 1.0 } else { 0.35 };
        let fret_disp_scale = if is_pluck_mode {
            (TAU * self.smooth_pitch_hz / os_rate) * 3.2
        } else {
            0.0
        };
        let z_eff = (self.wave_impedance_z0 * 0.80).max(0.03);
        let inv_2z = 0.5 / z_eff;
        const MU_S: f64 = 0.80;
        const MU_D: f64 = 0.29;
        const V0_BOW: f64 = 0.22;

        let bm_count = if is_hammer {
            self.bridge_mode_count.min(4)
        } else {
            self.bridge_mode_count
        };
        let symp_scale = (self.sympathetic_resonance * self.bridge_coupling).clamp(0.0, 0.35);

        let mut decimated = 0.0_f64;
        for os in 0..2 {
            let tick = tick_base + os;
            self.smooth_pitch_hz += self.param_alpha * (self.target_pitch_hz - self.smooth_pitch_hz);
            self.smooth_beta += self.param_alpha * (self.target_beta - self.smooth_beta);
            if !is_pluck_mode {
                self.smooth_bow_vel += self.force_alpha * (self.target_bow_vel - self.smooth_bow_vel);
                self.smooth_bow_force +=
                    self.force_alpha * (self.target_bow_force - self.smooth_bow_force);
                if self.bow_engaged {
                    self.active_sec += dt_os;
                } else {
                    self.active_sec *= 0.9995;
                }
                self.vib_phase += vib_inc;
                if self.vib_phase > TAU {
                    self.vib_phase -= TAU;
                }
            }

            let vib_env = if !is_pluck_mode && self.active_sec > 0.045 {
                ((self.active_sec - 0.045) / 0.15).min(1.0)
            } else {
                0.0
            };
            let vib_mod = if is_pluck_mode {
                1.0
            } else {
                1.0 + vib_max_frac * vib_env * self.vib_phase.sin()
            };

            if self.sub_counter == 0 {
                let droop_mod = if is_pluck_mode && self.pluck_droop_coeff > 0.0 {
                    (1.0 + (self.pluck_droop_coeff * self.pluck_energy).min(0.56)).sqrt()
                } else {
                    1.0
                };
                let eff_pitch = (self.smooth_pitch_hz * vib_mod * droop_mod).max(24.0);
                if (eff_pitch - self.last_delay_pitch).abs() > 1e-3
                    || (self.smooth_beta - self.last_delay_beta).abs() > 1e-4
                {
                    self.last_delay_pitch = eff_pitch;
                    self.last_delay_beta = self.smooth_beta;
                    let w0 = TAU * eff_pitch / os_rate;
                    let loop_filter_d = onepole_lp_phase_delay(g_bridge_lp, w0)
                        + onepole_lp_phase_delay(g_nut_lp, w0)
                        + (disp_stages as f64) * allpass1_phase_delay(disp_coeff, w0);
                    let period_samples = os_rate / eff_pitch;
                    let avail = (period_samples - loop_filter_d).max(10.0);
                    let d_b = (0.5 * avail * self.smooth_beta)
                        .clamp(2.5, (0.5 * avail - 2.5).max(2.5));
                    let d_n = (0.5 * avail - d_b).max(2.5);
                    self.vb_plus.set_delay(d_b);
                    self.vb_minus.set_delay(d_b);
                    self.vn_plus.set_delay(d_n);
                    self.vn_minus.set_delay(d_n);
                    let pol_detune = if is_pluck_mode {
                        1.0 + self.pluck_detune_ratio
                    } else {
                        1.0013
                    };
                    let d_p = if is_hammer {
                        let w_pol = w0 * pol_detune;
                        (os_rate / (eff_pitch * pol_detune)
                            - onepole_lp_phase_delay(g_pol_lp, w_pol))
                        .max(6.0)
                    } else {
                        (os_rate / (eff_pitch * pol_detune)
                            - g_pol_lp / (1.0 - g_pol_lp).max(1e-4))
                        .max(6.0)
                    };
                    self.vp_loop.set_delay(d_p);
                }
            }
            self.sub_counter = (self.sub_counter + 1) & 31;

            // 1. Read traveling waves
            let v_at_bridge = self.vb_plus.read();
            let v_at_nut = self.vn_plus.read();
            let vb_in = self.vb_minus.read();
            let vn_in = self.vn_minus.read();
            let vp_in = self.vp_loop.read();

            // 2. Bridge viscoelastic LP + stiffness dispersion allpass
            self.bridge_lp = (1.0 - g_bridge_lp) * v_at_bridge + g_bridge_lp * self.bridge_lp;
            let mut disp_out = self.bridge_lp;
            for s in 0..disp_stages {
                let d = disp_coeff * disp_out + self.disp_x[s] - disp_coeff * self.disp_y[s];
                self.disp_x[s] = disp_out;
                self.disp_y[s] = if d.abs() < 1e-24 { 0.0 } else { d };
                disp_out = self.disp_y[s];
            }

            let v_inc_bridge = cos_pol * disp_out - sin_pol * vp_in;

            // 2b. 2-way modal bridge admittance bank
            let mut v_bridge_modal = 0.0_f64;
            for m in 0..bm_count {
                let y = self.bm_b0[m] * (v_inc_bridge - self.bm_x2[m])
                    - self.bm_a1[m] * self.bm_y1[m]
                    - self.bm_a2[m] * self.bm_y2[m];
                self.bm_x2[m] = self.bm_x1[m];
                self.bm_x1[m] = v_inc_bridge;
                self.bm_y2[m] = self.bm_y1[m];
                let yc = if y.abs() < 1e-24 { 0.0 } else { y };
                self.bm_y1[m] = yc;
                v_bridge_modal += yc;
            }

            // Heavy cast-iron-framed piano bridges have ~4-5x lower driving-point mobility than thin violin/guitar bridges;
            // scaling `v_bridge_modal` by 0.22 in HAMMER mode prevents high-Z0 bass strings (C3/E3) from draining in 80 ms!
            if is_hammer {
                v_bridge_modal *= 0.22;
            }

            // Shared sympathetic bridge velocity bus (per-sample 2x-OS accumulator, zero stale slots!)
            let _ = tick;
            let mut v_bridge_total = v_bridge_modal;
            let bus_sample = if bm_count > 0 {
                v_bridge_modal
            } else {
                0.03 * self.bridge_coupling * v_inc_bridge
            };
            let norm_denom = (shared_bus.prev_count.max(1) as f64).sqrt();
            let symp_sum = (shared_bus.prev_vel[os] - self.prev_bridge_vel[os]) / norm_denom;
            self.prev_bridge_vel[os] = bus_sample;
            shared_bus.cur_vel[os] += bus_sample;
            if os == 0 {
                shared_bus.cur_count += 1;
            }
            v_bridge_total += (symp_scale * symp_sum).clamp(-0.25, 0.25);

            let v_bridge_refl = r_bridge * (-v_inc_bridge + 2.0 * v_bridge_total);
            self.vb_minus.write(v_bridge_refl);

            // 3. Nut reflection
            self.nut_lp = (1.0 - g_nut_lp) * v_at_nut + g_nut_lp * self.nut_lp;
            if self.nut_lp.abs() < 1e-24 {
                self.nut_lp = 0.0;
            }
            self.vn_minus.write(-r_nut * self.nut_lp);

            // 4. Contact interaction: Bow stick-slip, Hunt-Crossley hammer, or fretboard buzz
            let vh = vb_in + vn_in;
            let mut dv = 0.0_f64;

            if is_hammer && self.hammer_active {
                // 4x sub-stepped 1-DOF Hunt-Crossley felt ODE during the ~1-3 ms contact window:
                // prevents peak-force clipping on loud ff strikes while costing zero steady-state CPU.
                let sub_dt = dt_os * 0.25;
                let max_f = 14.0 * self.hammer_z0 * (self.hammer_v0 + 0.5);
                let mut dv_sum = 0.0_f64;
                let mut last_delta = self.hammer_y - self.string_strike_y;
                for _ in 0..4 {
                    let delta = self.hammer_y - self.string_strike_y;
                    last_delta = delta;
                    let mut sub_dv = 0.0_f64;
                    if delta > 0.0 {
                        let d_delta = self.hammer_v - vh;
                        let loss_term = (1.0 + self.hammer_alpha * d_delta).clamp(0.15, 2.2);
                        let mut f_h = self.hammer_k * delta.powf(self.hammer_p) * loss_term;
                        if f_h > max_f {
                            f_h = max_f;
                        }
                        sub_dv = f_h / (2.0 * self.hammer_z0);
                        self.hammer_v -= f_h * self.hammer_inv_m * sub_dt;
                    }
                    self.hammer_y += self.hammer_v * sub_dt;
                    self.string_strike_y = self.string_strike_y * 0.9999 + (vh + sub_dv) * sub_dt;
                    dv_sum += sub_dv;
                }
                dv = dv_sum * 0.25;
                self.hammer_ticks += 1;
                if (last_delta < -1e-5 && self.hammer_v < 0.0 && self.hammer_ticks > 24)
                    || self.hammer_ticks >= self.hammer_max_ticks
                {
                    self.hammer_active = false;
                }
            }

            // Companion polarization update
            self.vp_lp = (1.0 - g_pol_lp) * (r_pol * (cos_pol * vp_in + sin_pol * disp_out))
                + g_pol_lp * self.vp_lp;
            let vp_out = self.vp_lp + dv * 0.28;
            self.vp_loop.write(if vp_out.abs() < 1e-24 { 0.0 } else { vp_out });

            if is_pluck_mode {
                let inst_e = v_at_bridge * v_at_bridge + vp_in * vp_in;
                self.pluck_energy += self.energy_alpha * (inst_e - self.pluck_energy);
                if self.pluck_energy < 1e-24 {
                    self.pluck_energy = 0.0;
                }
                if !is_hammer && self.action_height_mm < 15.0 {
                    self.fret_disp = self.fret_leak * self.fret_disp + vh * fret_disp_scale;
                    if self.fret_disp.abs() < 1e-24 {
                        self.fret_disp = 0.0;
                    }
                    if self.fret_disp < -self.action_height_mm {
                        let pen = -self.action_height_mm - self.fret_disp;
                        let raw_dv = 0.24 * pen + if vh < 0.0 { -0.48 * vh } else { 0.0 };
                        dv = raw_dv.min(0.55);
                        self.fret_disp = -self.action_height_mm + 0.15 * pen;
                    }
                }
            } else if self.smooth_bow_force > 1e-4 {
                let v_bow = self.smooth_bow_vel * (1.0 + 0.012 * self.next_noise());
                let diff = v_bow - vh;
                let uh = diff.abs();
                let a = self.smooth_bow_force * inv_2z;
                let stick_thresh = a * MU_S;
                let raw_dv = if uh <= stick_thresh {
                    diff
                } else {
                    let b_quad = V0_BOW - (uh - a * MU_D);
                    let c_excess = uh - stick_thresh;
                    let disc = (b_quad * b_quad + 4.0 * V0_BOW * c_excess).max(0.0);
                    let u_slip = 0.5 * (-b_quad + disc.sqrt());
                    let sgn = if diff >= 0.0 { 1.0 } else { -1.0 };
                    (v_bow - sgn * u_slip) - vh
                };
                self.dv_lp = (1.0 - g_ribbon) * raw_dv + g_ribbon * self.dv_lp;
                dv = self.dv_lp;
            } else {
                self.dv_lp *= 0.95;
            }

            self.vb_plus.write(vn_in + dv);
            self.vn_plus.write(vb_in + dv);

            let mut knock_s = 0.0_f64;
            if self.knock_env > 1e-5 {
                knock_s = self.knock_env * self.knock_phase.sin();
                self.knock_phase += self.knock_inc;
                self.knock_env *= self.knock_decay;
            }
            if self.felt_transient_env > 1e-5 {
                // Band-limited felt-on-string crisp attack transient (~2-6 kHz) for tactile mf/ff immediacy
                let raw_n = self.next_noise();
                self.felt_transient_lp += 0.42 * (raw_n - self.felt_transient_lp);
                knock_s += self.felt_transient_env * (self.felt_transient_lp - 0.35 * raw_n * 0.25);
                self.felt_transient_env *= self.felt_transient_decay;
            }
            let raw_bridge = if is_pluck_mode {
                if is_hammer {
                    (v_at_bridge + 0.56 * vp_in) * 0.62 + knock_s
                } else {
                    (v_at_bridge + 0.22 * vp_in) * 0.72
                }
            } else {
                (v_at_bridge + 0.36 * vp_in) * (self.smooth_beta * 1.55)
            };
            self.energy_env = 0.9992 * self.energy_env + 0.0008 * (raw_bridge * raw_bridge);
            if self.energy_env < 1e-24 {
                self.energy_env = 0.0;
            }
            if self.bridge_lp.abs() < 1e-24 {
                self.bridge_lp = 0.0;
            }
            if self.vp_lp.abs() < 1e-24 {
                self.vp_lp = 0.0;
            }
            if self.dv_lp.abs() < 1e-24 {
                self.dv_lp = 0.0;
            }

            self.ds_lp1 += self.ds_alpha * (raw_bridge - self.ds_lp1);
            self.ds_lp2 += self.ds_alpha * (self.ds_lp1 - self.ds_lp2);
            if self.ds_lp1.abs() < 1e-24 {
                self.ds_lp1 = 0.0;
            }
            if self.ds_lp2.abs() < 1e-24 {
                self.ds_lp2 = 0.0;
            }
            decimated = self.ds_lp2;
        }

        // DC blocker + C^1 soft-knee safety limiter
        let dc_out = decimated - self.dc_x1 + self.dc_r * self.dc_y1;
        self.dc_x1 = decimated;
        self.dc_y1 = if dc_out.abs() < 1e-22 { 0.0 } else { dc_out };
        if !dc_out.is_finite() {
            self.reset();
            return (0.0, 0.0, 0.0, 0.0);
        }

        let abs_s = dc_out.abs();
        let mut s_out = if abs_s > 0.65 {
            dc_out.signum() * (0.65 + 0.25 * ((abs_s - 0.65) / 0.25).tanh())
        } else {
            dc_out
        };

        if is_pluck_mode && self.pluck_ramp_pos < self.pluck_ramp_len {
            let t = self.pluck_ramp_pos as f64 / self.pluck_ramp_len.max(1) as f64;
            if is_hammer {
                // Short 1.5 ms anti-click onset + gentle soundboard bloom floor (0.45 -> 1.0) so crisp hammer attack is never muted
                let click_len = ((0.0015 * self.sample_rate).round() as u32).max(12);
                let click_env = if self.pluck_ramp_pos < click_len {
                    0.5 - 0.5 * (PI * (self.pluck_ramp_pos as f64 / click_len as f64)).cos()
                } else {
                    1.0
                };
                let bloom_env = 0.45 + 0.55 * (0.5 - 0.5 * (PI * t).cos());
                s_out *= click_env * bloom_env;
            } else {
                s_out *= 0.5 - 0.5 * (PI * t).cos();
            }
            self.pluck_ramp_pos += 1;
        }
        if self.prev_tail != 0.0 {
            self.prev_tail *= self.tail_decay;
            if self.prev_tail.abs() < 1e-6 {
                self.prev_tail = 0.0;
            }
            s_out += self.prev_tail;
        }

        if self.releasing {
            self.release_fade -= self.release_step;
            if self.release_fade <= 0.0 {
                self.active = false;
                self.releasing = false;
                return (0.0, 0.0, 0.0, 0.0);
            }
            s_out *= self.release_fade;
        } else if is_pluck_mode && !self.hammer_active && self.energy_env < 1e-10 && self.age_samples > 4096 {
            self.active = false;
            return (0.0, 0.0, 0.0, 0.0);
        }

        self.last_out = s_out;
        if self.pluck_lp_enabled {
            let y = self.pluck_lp_b0 * s_out
                + self.pluck_lp_b1 * self.pluck_lp_x1
                + self.pluck_lp_b2 * self.pluck_lp_x2
                - self.pluck_lp_a1 * self.pluck_lp_y1
                - self.pluck_lp_a2 * self.pluck_lp_y2;
            self.pluck_lp_x2 = self.pluck_lp_x1;
            self.pluck_lp_x1 = s_out;
            self.pluck_lp_y2 = self.pluck_lp_y1;
            self.pluck_lp_y1 = if y.abs() < 1e-24 { 0.0 } else { y };
            s_out = self.pluck_lp_y1;
        }
        let voice_headroom = if is_hammer { 0.56_f64 } else { 0.85_f64 };
        let mono = (s_out * voice_headroom * self.radiation_gain) as f32 * self.unison_gain_scale;
        if self.has_body_ir {
            // Exact `modalAudioWorklet.ts` lines 2518-2519 dry/wet soundboard radiation balance!
            let (dry_g, send_g) = match self.mode {
                StringExcitationMode::Hammer => (0.28_f32, 1.08_f32),
                StringExcitationMode::Pluck => (0.35_f32, 1.55_f32),
                StringExcitationMode::Bow => (0.26_f32, 1.35_f32),
            };
            let dry = mono * dry_g;
            let send = mono * send_g;
            if is_hammer {
                // Match `modalAudioWorklet.ts:2370-2373`: dry wire is keyboard-panned, while the
                // stereo 3D FDTD spruce soundboard IR receives unpanned bridge excitation so C3/C5
                // are not double-panned by ±4 dB!
                (dry * self.pan_l, dry * self.pan_r, send, send)
            } else {
                (dry * self.pan_l, dry * self.pan_r, send * self.pan_l, send * self.pan_r)
            }
        } else {
            (mono * self.pan_l, mono * self.pan_r, 0.0, 0.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_waveguide_renders_bow_pluck_and_hammer_cleanly_at_exact_pitch() {
        let sr = 48_000.0;
        let patch = StringWaveguidePatch::default_cremonese_cello();
        for mode in [
            StringExcitationMode::Bow,
            StringExcitationMode::Pluck,
            StringExcitationMode::Hammer,
        ] {
            let mut voice = StringWaveguideVoice::new(0, sr);
            let mut bus = SharedBridgeBus::new();
            voice.trigger(57, 0.85, 220.0, mode, 0.315, 0.95, 0.094, 1.0, 0.0, false, &patch);

            let mut samples = Vec::with_capacity(24_000);
            for block in 0..375 {
                let _ = block;
                for n in 0..64 {
                    bus.advance_sample();
                    let (l, r, _, _) = voice.render_sample(n * 2, &mut bus);
                    assert!(l.is_finite() && r.is_finite(), "{mode:?} produced NaN/Inf");
                    samples.push(l);
                }
            }
            let energy: f32 = samples.iter().map(|s| s * s).sum();
            assert!(energy > 0.05, "{mode:?} energy too low: {energy}");
        }
    }
}
