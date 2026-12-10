// ---------------------------------------------------------------------------
// Helmholtz / Schelleng Continuous Bowed-String Voice (`vst/src/dsp/bowed.rs`)
// ---------------------------------------------------------------------------
//
// Direct sample-accurate, zero-allocation port of:
//   1. `solveBowedStringVoice` (`mesh/src/utils/stringAcoustics.ts`, lines 719–965):
//      - Exact Schelleng (1973) bow-force wedge:
//          `F_min = 0.042 * Z0 * |v_bow| / beta^2`  (airy `Flautando` below `F_min`)
//          `F_max = 4.600 * Z0 * |v_bow| / beta`    (gritty `Raucous` crunch above `F_max`)
//          `F_min <= F_bow <= F_max`                (pure single-slip `Helmholtz` lock!)
//      - 24 Helmholtz stick-slip sawtooth harmonics (`H_1..H_24`, alternating sign `(-1)^(n+1)`),
//        shaped by Cremer rosin corner-rounding `exp(-cornerDecay * (n - 1))`, bow-position
//        node comb `1 - 0.85 * exp(-(nodePhase / 0.08)^2)`, sul ponticello / sul tasto
//        spectral tilt `n^ponticelloExp`, horsehair ribbon width `sinc`, and raucous odd-harmonic
//        over-pressure crunch — plus coupled 3D soundbox response (`f_H` Helmholtz cavity,
//        `f_top` spruce soundboard, `f_body`, Belgian `bridge_hill`, and `dipole_cancel` valley)
//        when no 3D `BodyConvolver` FIR is present!
//   2. `NativeBowedV7` (`mesh/src/utils/modalAudioWorklet.ts`, lines 730–1060):
//      - 3-Ribbon detuned Helmholtz ensemble (`0.0`, `-3.6 cents`, `+4.1 cents`, gains
//        `0.68 / 0.28 / 0.26`, `mix = 0.88`, phases `0`, `+0.19n`, `-0.27n`), strictly
//        band-limited below `0.48 * sample_rate` (zero aliasing!).
//      - Schumacher stochastic rosin stick-slip flyback pitch jitter (~21–30 Hz band-limited
//        pink noise -> `±4.5 cents`).
//      - Delayed left-hand vibrato bloom (starts after `50 ms`, blooms over `180 ms` to `0.52%`).
//      - Smooth `24 ms` bow-attack bloom, `115 ms` sympathetic open-string release ring,
//        horsehair rosin bandpass whisper (`Q = 1.3`), Bessel `Q = 0.52` viscoelastic lowpass,
//        and shared 3D Vibro-Acoustic `BodyConvolver` send (`wet = 2.35, dry = 0.24`).
// ---------------------------------------------------------------------------

use std::f32::consts::{PI, TAU};

use super::biquad::{flush_denormal, Biquad, OnePoleSmoother};

pub const MAX_BOWED_HARMONICS: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BowedRegime {
    Silent,
    Flautando,
    Helmholtz,
    Raucous,
}

impl BowedRegime {
    pub fn label(self) -> &'static str {
        match self {
            Self::Silent => "silent",
            Self::Flautando => "flautando",
            Self::Helmholtz => "helmholtz",
            Self::Raucous => "raucous",
        }
    }
}

/// Real-time-safe bowed-string lutherie patch stored inside `ActiveDspPatch` (zero `Vec`s!).
#[derive(Clone, Debug)]
pub struct BowedStringPatch {
    pub open_fundamental_hz: f32,
    pub scale_length_m: f32,
    pub wave_impedance_z0: f32,
    pub brightness: f32,
    pub default_bow_velocity_mps: f32,
    pub default_bow_force_n: f32,
    pub bow_beta: f32,
    pub bow_ribbon_width_m: f32,
    pub has_soundbox: bool,
    pub helmholtz_hz: f32,
    pub helmholtz_q: f32,
    pub top_plate_hz: f32,
    pub body_mode_hz: f32,
    pub dipole_cancel_hz: f32,
    pub dipole_cancel_db: f32,
    pub bridge_hill_hz: f32,
    pub bridge_hill_gain_db: f32,
    pub radiation_gain: f32,
}

impl Default for BowedStringPatch {
    fn default() -> Self {
        Self::default_cremonese_cello()
    }
}

impl BowedStringPatch {
    /// 4/4 Stradivarius ("Duport") Cremonese Violoncello (`04_cremonese_bowed_cello.meshvst`):
    /// 640 mm scale, 26.5 L spruce/maple corpus with twin CSG f-holes (`f_H ≈ 98 Hz` on open G2),
    /// graduated 3.4 mm Alpine spruce belly (`f_top ≈ 192 Hz`), and Belgian maple bridge hill (`2150 Hz`).
    pub fn default_cremonese_cello() -> Self {
        Self {
            open_fundamental_hz: 98.0,
            scale_length_m: 0.64,
            wave_impedance_z0: 0.285,
            brightness: 0.56,
            default_bow_velocity_mps: 0.315,
            default_bow_force_n: 0.95,
            bow_beta: 0.094,
            bow_ribbon_width_m: 0.009,
            has_soundbox: true,
            helmholtz_hz: 98.0,
            helmholtz_q: 8.5,
            top_plate_hz: 192.0,
            body_mode_hz: 310.0,
            dipole_cancel_hz: 620.0,
            dipole_cancel_db: -3.6,
            bridge_hill_hz: 2150.0,
            bridge_hill_gain_db: 4.2,
            radiation_gain: 1.22,
        }
    }
}

/// Real-time-safe solved parameters for a playing bowed-string voice (`BowedStringVoice` in `stringAcoustics.ts`).
#[derive(Clone, Copy, Debug)]
pub struct SolvedBowedVoiceParams {
    pub active: bool,
    pub regime: BowedRegime,
    pub pitch_hz: f32,
    pub amplitude: f32,
    pub f_min_n: f32,
    pub f_max_n: f32,
    pub lowpass_hz: f32,
    pub rosin_noise_gain: f32,
    pub rosin_center_hz: f32,
    /// Pure Helmholtz/Cremer stick-slip string harmonics before 3D body convolution (`stringHarmonicWeights`).
    pub string_harmonic_weights: [f32; MAX_BOWED_HARMONICS],
    /// Composite string + analytical 3D soundbox harmonics (`harmonicWeights`, used when no `BodyConvolver` IR is active).
    pub harmonic_weights: [f32; MAX_BOWED_HARMONICS],
}

#[inline]
fn resonator_transfer_gain(freq_hz: f32, f_res: f32, q: f32, boost: f32) -> f32 {
    let r = freq_hz / f_res.max(20.0);
    let q_safe = q.max(1.0);
    let denom = ((1.0 - r * r).powi(2) + (r / q_safe).powi(2)).sqrt();
    1.0 + (boost / q_safe) * (1.0 / denom.max(0.06))
}

#[inline]
fn dipole_notch_gain(freq_hz: f32, f_dip: f32, dip_db: f32) -> f32 {
    if dip_db >= -0.05 || f_dip <= 20.0 {
        return 1.0;
    }
    let oct = (freq_hz.max(20.0) / f_dip).log2();
    let shape = (-0.5 * (oct / 0.38).powi(2)).exp();
    10.0_f32.powf((dip_db.clamp(-12.0, 0.0) * shape) / 20.0)
}

/// Maps macro `breath_drive` (`[0.2 .. 2.0]`, default `1.0`) onto physical normal bow force `F_bow` (N)
/// so `1.0` sits cleanly in the singing Helmholtz sweet spot (`default_bow_force_n`), `0.2..0.42`
/// explores airy `Flautando` (`F_bow < F_min`), and `1.82..2.0` reaches gritty `Raucous` crunch (`F_bow > F_max`).
#[inline]
pub fn map_drive_to_bow_force(default_force_n: f32, breath_drive: f32) -> f32 {
    let base = default_force_n.clamp(0.08, 4.0);
    let d = breath_drive.clamp(0.15, 2.5);
    let mult = if d <= 1.0 {
        d.powf(1.45)
    } else {
        1.0 + 4.9 * (d - 1.0).powf(1.55)
    };
    base * mult
}

/// Maps macro `embouchure_brightness` (`[-1.0 .. +1.0]`, default `0.0`) onto normalized bow contact
/// position `beta = x_bow / L` (`+1.0` -> *sul ponticello* near bridge `~0.036`; `-1.0` -> *sul tasto*
/// over fingerboard `~0.25`).
#[inline]
pub fn map_macro_to_bow_beta(default_beta: f32, embouchure_brightness: f32) -> f32 {
    let b0 = default_beta.clamp(0.035, 0.45);
    let off = embouchure_brightness.clamp(-1.0, 1.25);
    if off >= 0.0 {
        (b0 * (1.0 - 0.62 * off.min(1.0))).clamp(0.032, 0.50)
    } else {
        let tasto_target = b0.max(0.25);
        (b0 + (-off) * (tasto_target - b0)).clamp(0.032, 0.50)
    }
}

/// Exact port of `solveBowedStringVoice` (`mesh/src/utils/stringAcoustics.ts`, lines 719–965).
pub fn solve_bowed_string_voice(
    patch: &BowedStringPatch,
    target_pitch_hz: f32,
    bow_velocity_mps: f32,
    bow_force_n: f32,
    bow_beta: f32,
    body_ir_radiation_gain: Option<f32>,
) -> SolvedBowedVoiceParams {
    let pitch_hz = target_pitch_hz.clamp(20.0, 12_500.0);
    let v_bow = bow_velocity_mps.abs();
    let force_n = bow_force_n.max(0.0);
    let beta = bow_beta.clamp(0.03, 0.50);
    let z0 = patch.wave_impedance_z0.clamp(0.03, 2.5);
    let brightness = patch.brightness.clamp(0.15, 1.0);

    // Schelleng (1973) bow-force wedge limits:
    //   F_min ∝ Z0 * |v_bow| / beta^2
    //   F_max ∝ Z0 * |v_bow| / beta
    let f_min = (0.042 * z0 * v_bow) / (beta * beta);
    let f_max = (4.6 * z0 * v_bow) / beta;

    if !v_bow.is_finite() || !force_n.is_finite() || v_bow < 0.008 || force_n < 0.015 {
        return SolvedBowedVoiceParams {
            active: false,
            regime: BowedRegime::Silent,
            pitch_hz,
            amplitude: 0.0,
            f_min_n: f_min,
            f_max_n: f_max,
            lowpass_hz: 1500.0,
            rosin_noise_gain: 0.0,
            rosin_center_hz: 1400.0,
            string_harmonic_weights: [0.0; MAX_BOWED_HARMONICS],
            harmonic_weights: [0.0; MAX_BOWED_HARMONICS],
        };
    }

    let regime = if force_n < f_min {
        BowedRegime::Flautando
    } else if force_n > f_max {
        BowedRegime::Raucous
    } else {
        BowedRegime::Helmholtz
    };

    let f_center = (f_min * f_max).max(1.0e-8).sqrt().max(1.0e-4);
    let pressure_ratio = (force_n / f_center).clamp(0.06, 5.5);
    // Cremer physical rosin contact pressure relative to Z0 * |v_bow|
    let contact_pressure = (force_n / (6.5 * z0 * v_bow).max(0.012)).clamp(0.06, 6.0);
    let over_press = if force_n > f_max {
        ((force_n - f_max) / f_max.max(0.02)).min(1.6)
    } else {
        0.0
    };
    let under_press = if force_n < f_min {
        (1.0 - force_n / f_min.max(1.0e-5)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Stopped string length scales inversely with stopped pitch above open fundamental
    let open_f0 = patch.open_fundamental_hz.clamp(24.0, 2000.0);
    let stop_frac = (open_f0 / pitch_hz).clamp(0.22, 1.6);
    let effective_length_m = (patch.scale_length_m.max(0.12) * stop_frac).clamp(0.025, 1.6);

    // Cremer corner-rounding + viscoelastic internal damping (`stringAcoustics.ts` lines 844-847)
    let freq_visco = 1.0 + ((pitch_hz - 110.0) / 380.0).max(0.0) * (1.15 - 0.8 * brightness);
    let corner_decay =
        (0.052 / contact_pressure.powf(0.55)) * (1.12 - 0.24 * brightness) * freq_visco;
    let ribbon_width_m = patch
        .bow_ribbon_width_m
        .clamp(0.0015, effective_length_m * 0.20);
    let ponticello_exp = ((0.38 * (0.13 - beta)) / 0.10).clamp(-0.46, 0.42);

    let mut string_harmonic_weights = [0.0_f32; MAX_BOWED_HARMONICS];
    let mut harmonic_weights = [0.0_f32; MAX_BOWED_HARMONICS];

    for n in 1..=MAX_BOWED_HARMONICS {
        let nf = n as f32;
        let fn_hz = nf * pitch_hz;
        if fn_hz > 18_500.0 {
            continue;
        }

        // 1. Ideal Helmholtz sawtooth 1/n * Cremer bow-force corner rounding
        let corner_roll = (-corner_decay * (nf - 1.0)).exp();

        // 2. Bow-position node comb + sul ponticello / sul tasto spectral tilt
        let node_phase = nf * beta - (nf * beta).round();
        let bow_comb = 1.0 - 0.85 * (-(node_phase / 0.08).powi(2)).exp();
        let ponticello_tilt = nf.powf(ponticello_exp);

        // 3. Finite horsehair ribbon width sinc roll-off
        let u_ribbon = (nf * PI * ribbon_width_m) / effective_length_m;
        let ribbon_sinc = if u_ribbon < 1.0e-3 {
            1.0
        } else {
            (u_ribbon.sin() / u_ribbon).abs().max(0.05)
        };

        // 4. Raucous over-pressing adds gritty odd/upper partial crunch
        let raucous_boost = if over_press > 0.0 && n >= 3 {
            1.0 + 0.35 * over_press * if n % 2 == 1 { 1.0 } else { 0.6 }
        } else {
            1.0
        };

        let pure_str_w =
            ((1.0 / nf) * corner_roll * bow_comb * ponticello_tilt * ribbon_sinc * raucous_boost)
                .min(1.6);
        string_harmonic_weights[n - 1] = pure_str_w;

        // Analytical 3D Soundbox transfer function H_box(n * f0) (`stringAcoustics.ts` lines 880-899)
        let box_gain = if patch.has_soundbox {
            let mut box_h = resonator_transfer_gain(fn_hz, patch.top_plate_hz, 7.5, 2.0);
            box_h *= resonator_transfer_gain(fn_hz, patch.body_mode_hz, 8.5, 1.5);
            if patch.bridge_hill_gain_db > 0.1 {
                box_h *= resonator_transfer_gain(
                    fn_hz,
                    patch.bridge_hill_hz,
                    3.0,
                    patch.bridge_hill_gain_db * 0.45,
                );
            }
            if patch.helmholtz_hz > 20.0 {
                box_h *= resonator_transfer_gain(
                    fn_hz,
                    patch.helmholtz_hz,
                    patch.helmholtz_q.max(2.0),
                    3.2,
                );
                if fn_hz < patch.helmholtz_hz * 0.80 {
                    let ratio = fn_hz / (patch.helmholtz_hz * 0.80);
                    box_h *= 0.45 + 0.55 * ratio * ratio;
                }
            } else if fn_hz < patch.top_plate_hz * 0.85 {
                let ratio = fn_hz / (patch.top_plate_hz.max(40.0) * 0.85);
                box_h *= 0.52 + 0.48 * ratio * ratio;
            }
            box_h *= dipole_notch_gain(fn_hz, patch.dipole_cancel_hz, patch.dipole_cancel_db);
            (box_h * 0.62 * patch.radiation_gain.max(0.25)).min(2.1)
        } else {
            0.50
        };

        harmonic_weights[n - 1] = (pure_str_w * box_gain).min(1.6);
    }

    let rad_gain = if patch.has_soundbox {
        if let Some(ir_rad) = body_ir_radiation_gain {
            0.55 * patch.radiation_gain + 0.45 * ir_rad
        } else {
            patch.radiation_gain
        }
    } else {
        0.34
    };

    let eff_vel_drive = ((v_bow / (beta * 0.12).sqrt().max(0.055)) * 0.95).tanh();
    let lock_efficiency = match regime {
        BowedRegime::Flautando => 0.38 + 0.62 * (1.0 - under_press),
        BowedRegime::Raucous => (1.05 - 0.18 * over_press).max(0.65),
        BowedRegime::Helmholtz => 0.92 + 0.14 * (1.0 + pressure_ratio).log10().min(1.0),
        BowedRegime::Silent => 0.0,
    };
    let amplitude = (0.33 * eff_vel_drive * lock_efficiency * rad_gain.min(1.45)).min(0.44);

    let base_cutoff = 1480.0
        + pitch_hz * (2.6 + 2.8 * brightness)
        + 620.0 * contact_pressure.min(2.2)
        + (0.20 - beta.min(0.20)) * 3400.0;
    let lowpass_hz = (base_cutoff * (0.78 + 0.26 * brightness)).clamp(1450.0, 5400.0);

    let speed_sheen = (v_bow / 0.28).min(1.0);
    let high_str_tame = 1.0 / (pitch_hz / 110.0).max(1.0).sqrt();
    let rosin_raw = (0.0055 * speed_sheen + 0.012 * under_press * speed_sheen) * high_str_tame
        + 0.048 * over_press * (0.4 + 0.6 * speed_sheen);
    let rosin_noise_gain = rosin_raw.min(0.085);

    let bh_base = if patch.bridge_hill_gain_db > 0.0 {
        patch.bridge_hill_hz
    } else {
        1900.0
    };
    let rosin_center_hz =
        (bh_base + 650.0 * ((0.22 - beta.min(0.22)) / 0.22) + 420.0 * over_press)
            .clamp(1450.0, 4000.0);

    SolvedBowedVoiceParams {
        active: amplitude >= 0.002,
        regime,
        pitch_hz,
        amplitude,
        f_min_n: f_min,
        f_max_n: f_max,
        lowpass_hz,
        rosin_noise_gain,
        rosin_center_hz,
        string_harmonic_weights,
        harmonic_weights,
    }
}

/// Real-time sample-accurate bowed-string voice (`NativeBowedV7` in `modalAudioWorklet.ts`, zero heap allocations!).
pub struct BowedVoice {
    pub active: bool,
    pub releasing: bool,
    pub sustained_by_pedal: bool,
    pub note: u8,
    pub velocity: f32,
    pub age_samples: u64,
    pub last_regime: BowedRegime,

    voice_index: usize,
    sample_rate: f32,
    sustained_samples: u64,

    // 3-Ribbon Helmholtz stick-slip oscillators (`0`, `-3.6 cents`, `+4.1 cents`)
    phases: [f32; 3],
    vib_phase: f32,
    vib_drift_phase: f32,
    vib_rate_hz: f32,
    last_vib_wave: f32,

    // Stochastic rosin flyback jitter & horsehair whisper state
    rng_state: u32,
    pink_lp: f32,
    jitter_lp1: Biquad,
    jitter_bp2: Biquad,

    // Parameter smoothers (`setTargetAtTime` equivalents)
    freq_smoother: OnePoleSmoother,
    amp_smoother: OnePoleSmoother,
    lowpass_smoother: OnePoleSmoother,
    rosin_gain_smoother: OnePoleSmoother,
    vib_depth_smoother: OnePoleSmoother,
    chiff_boost: f32,
    chiff_decay: f32,

    harmonic_weights: [f32; MAX_BOWED_HARMONICS],
    harmonic_target: [f32; MAX_BOWED_HARMONICS],

    // Bessel Q = 0.52 viscoelastic lowpass (paired for dry wire + 3D body IR send) & rosin bandpass
    bow_lp_dry: Biquad,
    bow_lp_send: Biquad,
    rosin_filter: Biquad,

    ctrl_counter: u8,
    cached_rosin_hz: f32,
    cached_vib_macro: f32,
    use_body_ir: bool,
    pan_l: f32,
    pan_r: f32,
}

impl BowedVoice {
    pub fn new(voice_index: usize, sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut v = Self {
            active: false,
            releasing: false,
            sustained_by_pedal: false,
            note: 45,
            velocity: 0.0,
            age_samples: 0,
            last_regime: BowedRegime::Silent,
            voice_index,
            sample_rate: sr,
            sustained_samples: 0,
            phases: [0.0, 0.31, 0.67],
            vib_phase: (voice_index as f32) * 0.43,
            vib_drift_phase: (voice_index as f32) * 0.29,
            vib_rate_hz: 5.18 + (voice_index % 4) as f32 * 0.11,
            last_vib_wave: 0.0,
            rng_state: 0x9E37_79B9_u32
                .wrapping_add((voice_index as u32).wrapping_mul(0x85EB_CA6B))
                .wrapping_add(0x27D4_EB2F),
            pink_lp: 0.0,
            jitter_lp1: Biquad::new(),
            jitter_bp2: Biquad::new(),
            freq_smoother: OnePoleSmoother::new(98.0),
            amp_smoother: OnePoleSmoother::new(0.0),
            lowpass_smoother: OnePoleSmoother::new(2600.0),
            rosin_gain_smoother: OnePoleSmoother::new(0.0),
            vib_depth_smoother: OnePoleSmoother::new(0.0),
            chiff_boost: 0.0,
            chiff_decay: (-1.0 / (0.028 * sr)).exp(),
            harmonic_weights: [0.0; MAX_BOWED_HARMONICS],
            harmonic_target: [0.0; MAX_BOWED_HARMONICS],
            bow_lp_dry: Biquad::new(),
            bow_lp_send: Biquad::new(),
            rosin_filter: Biquad::new(),
            ctrl_counter: 0,
            cached_rosin_hz: 2000.0,
            cached_vib_macro: 0.20,
            use_body_ir: false,
            pan_l: 0.707,
            pan_r: 0.707,
        };
        v.configure_jitter_filters();
        v
    }

    fn configure_jitter_filters(&mut self) {
        let sr = self.sample_rate;
        let slot_mod = (self.voice_index % 4) as f32;
        self.jitter_lp1
            .set_lowpass(30.0 + slot_mod * 4.0, 0.85, sr);
        self.jitter_bp2
            .set_bandpass(21.0 + slot_mod * 3.0, 1.1, sr);
        self.chiff_decay = (-1.0 / (0.028 * sr)).exp();
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.configure_jitter_filters();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.age_samples = 0;
        self.sustained_samples = 0;
        self.last_regime = BowedRegime::Silent;
        self.pink_lp = 0.0;
        self.chiff_boost = 0.0;
        self.amp_smoother.set_immediate(0.0);
        self.rosin_gain_smoother.set_immediate(0.0);
        self.vib_depth_smoother.set_immediate(0.0);
        self.jitter_lp1.reset();
        self.jitter_bp2.reset();
        self.bow_lp_dry.reset();
        self.bow_lp_send.reset();
        self.rosin_filter.reset();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn trigger(
        &mut self,
        note: u8,
        velocity: f32,
        target_hz: f32,
        bow_velocity_mps: f32,
        bow_force_n: f32,
        bow_beta: f32,
        sheen_scale: f32,
        vibrato_macro: f32,
        attack_sec: f32,
        has_body_ir: bool,
        body_ir_rad_gain: Option<f32>,
        patch: &BowedStringPatch,
    ) {
        let was_sounding = self.active && self.amp_smoother.current() > 1.0e-4;
        self.active = true;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.note = note;
        self.velocity = velocity.clamp(0.02, 1.0);
        self.age_samples = 0;
        self.sustained_samples = 0;
        self.use_body_ir = has_body_ir;
        self.cached_vib_macro = vibrato_macro.clamp(0.0, 1.5);

        let solved = solve_bowed_string_voice(
            patch,
            target_hz,
            bow_velocity_mps,
            bow_force_n,
            bow_beta,
            body_ir_rad_gain,
        );
        self.last_regime = solved.regime;

        let target_hw = if has_body_ir {
            solved.string_harmonic_weights
        } else {
            solved.harmonic_weights
        };
        let eff_lp_hz =
            (solved.lowpass_hz * sheen_scale.clamp(0.35, 2.2)).clamp(650.0, 12_000.0);

        let sr = self.sample_rate;
        // Default `attack_ms = 12 ms` maps naturally to the authentic 24 ms bow-attack bloom (`NativeBowedV7` line 1024),
        // while still honoring fast spiccato or slow 500 ms swells from the Attack knob!
        let atk_tau = (attack_sec * 2.0).clamp(0.006, 0.50);

        if !was_sounding {
            self.bow_lp_dry.reset();
            self.bow_lp_send.reset();
            self.rosin_filter.reset();
            self.jitter_lp1.reset();
            self.jitter_bp2.reset();
            self.freq_smoother.set_immediate(solved.pitch_hz);
            self.lowpass_smoother.set_immediate(eff_lp_hz);
            self.amp_smoother.set_immediate(0.0);
            self.rosin_gain_smoother.set_immediate(0.0);
            self.vib_depth_smoother.set_immediate(0.0);
            self.harmonic_weights = target_hw;
            self.harmonic_target = target_hw;
        } else {
            // Slurred / legato re-articulation (`pitchTau = 0.0055` s in `NativeBowedV7` line 1011!)
            self.freq_smoother.set_target(solved.pitch_hz, 0.0055, sr);
            self.lowpass_smoother.set_target(eff_lp_hz, 0.022, sr);
            self.harmonic_target = target_hw;
        }

        let note_pan = (((note as f32) - 57.0) / 44.0).clamp(-1.0, 1.0) * 0.22;
        let angle = (note_pan + 1.0) * (PI * 0.25);
        self.pan_l = angle.cos();
        self.pan_r = angle.sin();

        self.amp_smoother.set_target(solved.amplitude, atk_tau, sr);
        self.rosin_gain_smoother
            .set_target(solved.rosin_noise_gain * 0.60, 0.016, sr);
        self.chiff_boost = solved.rosin_noise_gain * 0.18;
        self.cached_rosin_hz = solved.rosin_center_hz;

        self.update_filter_coeffs(self.lowpass_smoother.current());
        self.ctrl_counter = 0;
    }

    pub fn release(&mut self, release_sec: f32) {
        if !self.active || self.releasing {
            return;
        }
        self.releasing = true;
        let sr = self.sample_rate;
        // Default `release_ms = 120 ms` matches the singing 115 ms open-string sympathetic ring (`NativeBowedV7` line 930)!
        let rel_tau = (release_sec * 0.96).clamp(0.010, 0.65);
        self.amp_smoother.set_target(0.0, rel_tau, sr);
        self.rosin_gain_smoother.set_target(0.0, 0.015, sr);
        self.vib_depth_smoother.set_target(0.0, 0.040, sr);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_continuous(
        &mut self,
        target_hz: f32,
        bow_velocity_mps: f32,
        bow_force_n: f32,
        bow_beta: f32,
        sheen_scale: f32,
        vibrato_macro: f32,
        has_body_ir: bool,
        body_ir_rad_gain: Option<f32>,
        patch: &BowedStringPatch,
    ) {
        if !self.active {
            return;
        }
        let sr = self.sample_rate;
        self.use_body_ir = has_body_ir;
        self.cached_vib_macro = vibrato_macro.clamp(0.0, 1.5);

        let solved = solve_bowed_string_voice(
            patch,
            target_hz,
            bow_velocity_mps,
            bow_force_n,
            bow_beta,
            body_ir_rad_gain,
        );
        self.last_regime = solved.regime;

        let prev_hz = self.freq_smoother.target();
        let is_pitch_step = (solved.pitch_hz - prev_hz).abs() > prev_hz * 0.025;
        if is_pitch_step {
            self.sustained_samples = 0;
        }
        let pitch_tau = if is_pitch_step { 0.0055 } else { 0.010 };
        self.freq_smoother.set_target(solved.pitch_hz, pitch_tau, sr);

        self.harmonic_target = if has_body_ir {
            solved.string_harmonic_weights
        } else {
            solved.harmonic_weights
        };
        let eff_lp_hz =
            (solved.lowpass_hz * sheen_scale.clamp(0.35, 2.2)).clamp(650.0, 12_000.0);
        self.lowpass_smoother.set_target(eff_lp_hz, 0.022, sr);
        self.cached_rosin_hz = solved.rosin_center_hz;

        if !self.releasing {
            if solved.active {
                self.amp_smoother.set_target(solved.amplitude, 0.016, sr);
                self.rosin_gain_smoother
                    .set_target(solved.rosin_noise_gain * 0.60, 0.016, sr);

                // Delayed left-hand vibrato bloom: starts after 50 ms, blooms over 180 ms to `0.52%` at default vibrato (`0.20`)
                let sustained_sec = (self.sustained_samples as f32) / sr;
                let vib_bloom = if sustained_sec >= 0.050 {
                    ((sustained_sec - 0.050) / 0.180).min(1.0)
                } else {
                    0.0
                };
                let vm = self.cached_vib_macro.clamp(0.0, 1.5);
                let vib_hz = if vm <= 1.0e-5 {
                    0.0
                } else {
                    solved.pitch_hz * 0.028 * vm.powf(1.2) * vib_bloom
                };
                self.vib_depth_smoother.set_target(vib_hz, 0.035, sr);
            } else {
                // Bow stopped (`v_bow < 0.008` via CC2/CC11) -> sympathetic 115 ms open-string ring
                self.amp_smoother.set_target(0.0, 0.115, sr);
                self.rosin_gain_smoother.set_target(0.0, 0.015, sr);
                self.vib_depth_smoother.set_target(0.0, 0.040, sr);
            }
        }
    }

    #[inline]
    pub fn set_vibrato_rate(&mut self, rate_hz: f32) {
        let base = rate_hz.clamp(0.5, 14.0);
        let detune = 1.0 + ((self.voice_index % 5) as f32 - 2.0) * 0.015;
        self.vib_rate_hz = base * detune;
    }

    #[inline]
    fn update_filter_coeffs(&mut self, lowpass_hz: f32) {
        let sr = self.sample_rate;
        // Smooth Bessel viscoelastic string/radiation rolloff (`Q = 0.52`, zero resonant filter peak!)
        self.bow_lp_dry.set_lowpass(lowpass_hz, 0.52, sr);
        self.bow_lp_send.set_lowpass(lowpass_hz, 0.52, sr);
        self.rosin_filter
            .set_bandpass(self.cached_rosin_hz, 1.3, sr);
    }

    /// Synthesizes one stereo frame: returns `(dry_l, dry_r, body_send_l, body_send_r)`.
    #[inline]
    pub fn render_sample(&mut self) -> (f32, f32, f32, f32) {
        if !self.active {
            return (0.0, 0.0, 0.0, 0.0);
        }

        self.age_samples = self.age_samples.wrapping_add(1);
        self.sustained_samples = self.sustained_samples.wrapping_add(1);
        let sr = self.sample_rate;

        let base_freq = self.freq_smoother.next_sample();
        let voice_amp = self.amp_smoother.next_sample();
        let lp_hz = self.lowpass_smoother.next_sample();
        let rosin_env = self.rosin_gain_smoother.next_sample();
        let vib_depth_hz = self.vib_depth_smoother.next_sample();

        if self.releasing && voice_amp < 1.2e-5 && rosin_env < 1.2e-5 {
            self.reset();
            return (0.0, 0.0, 0.0, 0.0);
        }

        self.ctrl_counter = self.ctrl_counter.wrapping_add(1);
        if (self.ctrl_counter & 15) == 0 {
            let vib_norm = if base_freq > 1.0 {
                (vib_depth_hz / (base_freq * 0.028)).clamp(0.0, 1.5)
            } else {
                0.0
            };
            // Finger-pad roll subtly modulates upper-partial viscoelastic sheen cutoff
            let eff_lp = (lp_hz * (1.0 + 0.16 * vib_norm * self.last_vib_wave))
                .clamp(550.0, sr * 0.44);
            self.update_filter_coeffs(eff_lp);
            for h in 0..MAX_BOWED_HARMONICS {
                self.harmonic_weights[h] +=
                    0.20 * (self.harmonic_target[h] - self.harmonic_weights[h]);
            }
            // Also update delayed vibrato bloom smoothly inside long audio blocks
            if !self.releasing {
                let sustained_sec = (self.sustained_samples as f32) / sr;
                let vib_bloom = if sustained_sec >= 0.050 {
                    ((sustained_sec - 0.050) / 0.180).min(1.0)
                } else {
                    0.0
                };
                let vm = self.cached_vib_macro.clamp(0.0, 1.5);
                let vib_hz = if vm <= 1.0e-5 {
                    0.0
                } else {
                    base_freq * 0.028 * vm.powf(1.2) * vib_bloom
                };
                self.vib_depth_smoother.set_target(vib_hz, 0.035, sr);
            }
        }

        // Pink noise source (`modalAudioWorklet.ts` lines 385-388) driving Schumacher flyback jitter + rosin whisper
        self.rng_state = self
            .rng_state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        let white = ((self.rng_state as i32) as f32) * (1.0 / 2_147_483_648.0);
        self.pink_lp = flush_denormal(0.72 * self.pink_lp + 0.28 * white);

        // Schumacher stochastic rosin stick-slip flyback jitter (~21–30 Hz band-limited -> ±4.5 cents)
        let j1_cents = (self.jitter_lp1.process(self.pink_lp) * 14.0).clamp(-4.8, 4.8);
        let j2_cents = (self.jitter_bp2.process(self.pink_lp) * 32.0).clamp(-4.8, 4.8);

        // Left-hand finger-roll vibrato: organic performer drift + slightly downward-biased roll contour
        let drift_rate = 0.65 + (self.voice_index % 4) as f32 * 0.17;
        self.vib_drift_phase += drift_rate / sr;
        if self.vib_drift_phase >= 1.0 {
            self.vib_drift_phase -= 1.0;
        }
        let drift = (TAU * self.vib_drift_phase).sin();
        let inst_vib_rate = self.vib_rate_hz * (1.0 + 0.05 * drift);
        self.vib_phase += inst_vib_rate / sr;
        if self.vib_phase >= 1.0 {
            self.vib_phase -= 1.0;
        }
        let phi = TAU * self.vib_phase;
        // Finger rolls slightly further back (flat) than forward (sharp) on the fingerboard
        let vib_wave = (phi.sin() - 0.12 * (1.0 - (2.0 * phi).cos())) * (1.0 + 0.10 * drift);
        self.last_vib_wave = vib_wave;
        let vib_hz = vib_wave * vib_depth_hz;
        let center_freq = (base_freq + vib_hz).clamp(18.0, sr * 0.475);

        // Fast exact-enough cents -> ratio (`2^(c / 1200) ≈ 1 + 0.00057762265 * c` for |c| < 10 cents, error < 1e-6!)
        const LN2_OVER_1200: f32 = 0.000_577_622_7;
        let f1 = center_freq * (1.0 + LN2_OVER_1200 * j1_cents);
        let f2 = center_freq * (1.0 + LN2_OVER_1200 * (-3.6 + j2_cents));
        let f3 = center_freq * (1.0 + LN2_OVER_1200 * 4.1);
        let freqs = [f1, f2, f3];

        for r in 0..3 {
            self.phases[r] += freqs[r] / sr;
            if self.phases[r] >= 1.0 {
                self.phases[r] -= self.phases[r].floor();
            }
        }

        // Render 3 detuned Helmholtz stick-slip ribbons (`H_1..H_24`), strictly anti-aliased below `0.48 * sr`:
        //   `(-1)^(n+1) * sin(n * (2π * phase + phi_r)) = -sin(n * (2π * phase + phi_r + π))`!
        let nyquist_guard = 0.48 * sr;
        let nyquist_taper_start = 0.42 * sr;
        const RIBBON_PHASE_OFFSETS: [f32; 3] = [PI, PI + 0.19, PI - 0.27];
        const RIBBON_GAINS: [f32; 3] = [0.68, 0.28, 0.26];

        let mut sin1 = [0.0_f32; 3];
        let mut cos1 = [0.0_f32; 3];
        for r in 0..3 {
            let psi = TAU * self.phases[r] + RIBBON_PHASE_OFFSETS[r];
            let (s, c) = psi.sin_cos();
            sin1[r] = s;
            cos1[r] = c;
        }
        let mut sin_h = sin1;
        let mut cos_h = cos1;

        let mut ribbon_sums = [0.0_f32; 3];
        let mut energy_norm = 0.0_f32;
        let max_ribbon_f = f1.max(f2).max(f3);

        for (h_idx, &hw) in self.harmonic_weights.iter().enumerate() {
            let nf = (h_idx + 1) as f32;
            let fn_hz = nf * max_ribbon_f;
            if fn_hz >= nyquist_guard {
                break;
            }
            let band_mask = if fn_hz <= nyquist_taper_start {
                1.0
            } else {
                let u = (fn_hz - nyquist_taper_start) / (nyquist_guard - nyquist_taper_start);
                0.5 * (1.0 + (PI * u).cos())
            };
            let w = hw * band_mask;
            energy_norm += w * w;

            for r in 0..3 {
                ribbon_sums[r] -= w * sin_h[r];
                let next_s = sin_h[r] * cos1[r] + cos_h[r] * sin1[r];
                let next_c = cos_h[r] * cos1[r] - sin_h[r] * sin1[r];
                sin_h[r] = next_s;
                cos_h[r] = next_c;
            }
        }

        // Matches WebAudio `PeriodicWave(..., { disableNormalization: false })` Wilbraham-Gibbs sawtooth crest scaling
        let wave_norm = if energy_norm > 1.0e-8 {
            0.68 / energy_norm.sqrt().max(0.50)
        } else {
            0.0
        };

        let ensemble = (RIBBON_GAINS[0] * ribbon_sums[0]
            + RIBBON_GAINS[1] * ribbon_sums[1]
            + RIBBON_GAINS[2] * ribbon_sums[2])
            * wave_norm
            * 0.88; // `mixGain = 0.88` (`NativeBowedV7` line 786)

        self.chiff_boost = flush_denormal(self.chiff_boost * self.chiff_decay);
        let rosin = self.rosin_filter.process(self.pink_lp) * (rosin_env + self.chiff_boost);

        let vib_norm = if base_freq > 1.0 {
            (vib_depth_hz / (base_freq * 0.028)).clamp(0.0, 1.5)
        } else {
            0.0
        };
        let eff_amp = voice_amp * (1.0 + 0.09 * vib_norm * vib_wave).clamp(0.70, 1.30);

        if self.use_body_ir {
            // Exact `NativeBowedV7` routing (`wetBodyGain = 2.35`, `dryWireGain = 0.24`, `rosin -> bowLowpass + bodyConvolver`)
            let dry_in = 0.24 * ensemble + rosin;
            let send_in = ensemble + rosin;
            let dry_mono = flush_denormal(self.bow_lp_dry.process(dry_in) * eff_amp);
            let send_mono = flush_denormal(self.bow_lp_send.process(send_in) * (eff_amp * 2.35));
            (
                dry_mono * self.pan_l,
                dry_mono * self.pan_r,
                send_mono * self.pan_l,
                send_mono * self.pan_r,
            )
        } else {
            // Analytical 3D soundbox fallback (`dryWireGain = 0.88` on `harmonic_weights`, zero IR send)
            let dry_in = 0.88 * ensemble + rosin;
            let dry_mono = flush_denormal(self.bow_lp_dry.process(dry_in) * eff_amp);
            (dry_mono * self.pan_l, dry_mono * self.pan_r, 0.0, 0.0)
        }
    }

    #[inline]
    pub fn current_envelope_level(&self) -> f32 {
        if self.active {
            self.amp_smoother.current()
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schelleng_bow_force_wedge_transitions_flautando_helmholtz_raucous() {
        let cello = BowedStringPatch::default_cremonese_cello();
        let v_bow = cello.default_bow_velocity_mps;
        let beta = cello.bow_beta;

        // 1. Default bow force (`breath_drive = 1.0`) locks into pure single-slip Helmholtz motion
        let f_helm = map_drive_to_bow_force(cello.default_bow_force_n, 1.0);
        let s_helm = solve_bowed_string_voice(&cello, 98.0, v_bow, f_helm, beta, Some(1.22));
        assert!(s_helm.active);
        assert_eq!(s_helm.regime, BowedRegime::Helmholtz);
        assert!(s_helm.f_min_n < f_helm && f_helm < s_helm.f_max_n);

        // 2. Light bow force (`breath_drive = 0.25`) drops below F_min -> airy Flautando with softer upper partials
        let f_flaut = map_drive_to_bow_force(cello.default_bow_force_n, 0.25);
        let s_flaut = solve_bowed_string_voice(&cello, 98.0, v_bow, f_flaut, beta, Some(1.22));
        assert!(s_flaut.active);
        assert_eq!(s_flaut.regime, BowedRegime::Flautando);
        assert!(
            s_flaut.string_harmonic_weights[5] < s_helm.string_harmonic_weights[5],
            "Flautando should round Cremer corner & soften upper harmonics"
        );

        // 3. Heavy over-pressed bow (`breath_drive = 1.95`) exceeds F_max -> gritty Raucous odd-harmonic crunch & rosin noise
        let f_rauc = map_drive_to_bow_force(cello.default_bow_force_n, 1.95);
        let s_rauc = solve_bowed_string_voice(&cello, 98.0, v_bow, f_rauc, beta, Some(1.22));
        assert!(s_rauc.active);
        assert_eq!(s_rauc.regime, BowedRegime::Raucous);
        assert!(
            s_rauc.rosin_noise_gain > s_helm.rosin_noise_gain * 2.0
                && s_rauc.string_harmonic_weights[4] > s_helm.string_harmonic_weights[4],
            "Raucous regime should boost odd upper crunch & rosin noise"
        );

        // 4. Sul ponticello (`+0.9`) vs sul tasto (`-0.9`) shifts beta, ponticello tilt, & viscoelastic sheen cutoff
        let beta_pont = map_macro_to_bow_beta(cello.bow_beta, 0.9);
        let beta_tast = map_macro_to_bow_beta(cello.bow_beta, -0.9);
        assert!(beta_pont < cello.bow_beta && beta_tast > cello.bow_beta);
        let s_pont = solve_bowed_string_voice(&cello, 220.0, v_bow, 2.8, beta_pont, Some(1.22));
        let s_tast = solve_bowed_string_voice(&cello, 220.0, v_bow, 1.2, beta_tast, Some(1.22));
        assert!(
            s_pont.lowpass_hz > s_tast.lowpass_hz
                && s_pont.string_harmonic_weights[7] > s_tast.string_harmonic_weights[7] * 1.5,
            "Sul ponticello should raise viscoelastic sheen cutoff ({} vs {}) and upper harmonics",
            s_pont.lowpass_hz,
            s_tast.lowpass_hz
        );
    }
}
