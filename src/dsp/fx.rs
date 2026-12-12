// ---------------------------------------------------------------------------
// Zero-Allocation Global Master FX Rack (`src/dsp/fx.rs`)
// ---------------------------------------------------------------------------
//
// Stereo post-mix master effects chain:
//   1. Distortion (2x-oversampled Tube / Tape / Wavefold / Hard + post-tone LPF)
//   2. Chorus (4-tap quadrature-LFO analog stereo ensemble)
//   3. Bus Compressor (stereo-linked soft-knee + live GR dB meter telemetry)
//   4. Feedback Delay (smoothed delay time, damped feedback, stereo / ping-pong)
//   5. Studio Chamber Reverb + Pitch-Shifted Shimmer (+12 / +7 / -12 st granular loop)
//   6. Stereo Widener (M/S width + Side-channel Bass Mono-Maker HPF)
//
// Zero heap allocations in `initialize()`, `reset()`, and `process_stereo()`.
// ---------------------------------------------------------------------------

use std::f32::consts::TAU;

use super::biquad::flush_denormal;
use super::reverb::StudioChamberReverb;

const CHORUS_BUF_LEN: usize = 4096;
const CHORUS_BUF_MASK: usize = CHORUS_BUF_LEN - 1;

const DELAY_BUF_LEN: usize = 262_144; // ~5.46 s @ 48 kHz, ~1.36 s @ 192 kHz
const DELAY_BUF_MASK: usize = DELAY_BUF_LEN - 1;

const SHIMMER_BUF_LEN: usize = 16_384;
const SHIMMER_BUF_MASK: usize = SHIMMER_BUF_LEN - 1;
const SHIMMER_AP_LEN_L: usize = 337;
const SHIMMER_AP_LEN_R: usize = 419;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistortionMode {
    Tube = 0,
    Tape = 1,
    Fold = 2,
    Hard = 3,
}

impl DistortionMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Tape,
            2 => Self::Fold,
            3 => Self::Hard,
            _ => Self::Tube,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Tube => "Tube",
            Self::Tape => "Tape",
            Self::Fold => "Fold",
            Self::Hard => "Hard",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShimmerInterval {
    OctaveUp = 0, // +12 st (2.0x)
    FifthUp = 1,  // +7 st (~1.4983x)
    OctaveDown = 2, // -12 st (0.5x)
}

impl ShimmerInterval {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::FifthUp,
            2 => Self::OctaveDown,
            _ => Self::OctaveUp,
        }
    }

    pub fn ratio(self) -> f32 {
        match self {
            Self::OctaveUp => 2.0,
            Self::FifthUp => 1.498_307_1,
            Self::OctaveDown => 0.5,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OctaveUp => "+12 st",
            Self::FifthUp => "+7 st",
            Self::OctaveDown => "-12 st",
        }
    }
}

/// Real-time parameter snapshot for `GlobalFxRack` (passed by value each audio block).
#[derive(Clone, Copy, Debug)]
pub struct FxRackParams {
    // 1. Distortion
    pub dist_on: bool,
    pub dist_mode: DistortionMode,
    pub dist_drive: f32, // 0..1
    pub dist_tone: f32,  // 0..1
    pub dist_mix: f32,   // 0..1

    // 2. Chorus
    pub chorus_on: bool,
    pub chorus_rate_hz: f32, // 0.1..5.0
    pub chorus_depth: f32,   // 0..1
    pub chorus_mix: f32,     // 0..1

    // 3. Compressor
    pub comp_on: bool,
    pub comp_thresh_db: f32,  // -36..0
    pub comp_ratio: f32,      // 1..12
    pub comp_attack_ms: f32,  // 1..80
    pub comp_release_ms: f32, // 20..600
    pub comp_makeup_db: f32,  // 0..18

    // 4. Feedback Delay
    pub delay_on: bool,
    pub delay_time_ms: f32,  // 20..1500
    pub delay_feedback: f32, // 0..0.92
    pub delay_damping: f32,  // 0..1
    pub delay_ping_pong: bool,
    pub delay_mix: f32, // 0..1

    // 5. Reverb + Shimmer
    pub reverb_on: bool,
    pub reverb_mix: f32, // 0..1
    pub shimmer_amount: f32, // 0..1
    pub shimmer_interval: ShimmerInterval,

    // 6. Stereo Widener
    pub widener_on: bool,
    pub widener_width: f32,        // 0..2 (1 = neutral)
    pub widener_bass_mono_hz: f32, // 40..300
}

impl Default for FxRackParams {
    fn default() -> Self {
        Self {
            dist_on: false,
            dist_mode: DistortionMode::Tube,
            dist_drive: 0.35,
            dist_tone: 0.65,
            dist_mix: 0.50,

            chorus_on: false,
            chorus_rate_hz: 0.85,
            chorus_depth: 0.45,
            chorus_mix: 0.32,

            comp_on: false,
            comp_thresh_db: -14.0,
            comp_ratio: 3.0,
            comp_attack_ms: 12.0,
            comp_release_ms: 140.0,
            comp_makeup_db: 2.0,

            delay_on: false,
            delay_time_ms: 340.0,
            delay_feedback: 0.38,
            delay_damping: 0.45,
            delay_ping_pong: true,
            delay_mix: 0.24,

            reverb_on: true,
            reverb_mix: 0.13,
            shimmer_amount: 0.0,
            shimmer_interval: ShimmerInterval::OctaveUp,

            widener_on: false,
            widener_width: 1.20,
            widener_bass_mono_hz: 110.0,
        }
    }
}

/// Zero-allocation dual-head Hann-windowed granular pitch shifter for Shimmer Reverb.
struct GranularPitchShifter {
    buf: Box<[f32]>,
    w_idx: usize,
    phase: f32,
    grain_len: f32,
}

impl GranularPitchShifter {
    fn new() -> Self {
        Self {
            buf: vec![0.0; SHIMMER_BUF_LEN].into_boxed_slice(),
            w_idx: 0,
            phase: 0.0,
            grain_len: 4320.0, // 90 ms @ 48 kHz for silky, warble-free pitch shift
        }
    }

    fn initialize(&mut self, sr: f32) {
        self.grain_len = (0.090 * sr).clamp(1024.0, (SHIMMER_BUF_LEN as f32) * 0.45);
        self.reset();
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.w_idx = 0;
        self.phase = 0.0;
    }

    #[inline]
    fn read_frac(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.0, (SHIMMER_BUF_LEN - 2) as f32);
        let di = d as usize;
        let frac = d - (di as f32);
        let s0 = self.buf[self.w_idx.wrapping_sub(di) & SHIMMER_BUF_MASK];
        let s1 = self.buf[self.w_idx.wrapping_sub(di + 1) & SHIMMER_BUF_MASK];
        s0 + frac * (s1 - s0)
    }

    #[inline]
    fn process(&mut self, input: f32, ratio: f32) -> f32 {
        self.buf[self.w_idx] = input;
        let rate_delta = (1.0 - ratio) / self.grain_len.max(128.0);
        self.phase += rate_delta;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        } else if self.phase < 0.0 {
            self.phase += 1.0;
        }

        let p0 = self.phase;
        let p1 = if p0 >= 0.5 { p0 - 0.5 } else { p0 + 0.5 };
        // Constant-power Hann-squared overlap-add windows (180 deg offset)
        let w0 = 0.5 - 0.5 * (TAU * p0).cos();
        let w1 = 0.5 - 0.5 * (TAU * p1).cos();

        let d0 = 4.0 + p0 * self.grain_len;
        let d1 = 4.0 + p1 * self.grain_len;
        let out = self.read_frac(d0) * w0 + self.read_frac(d1) * w1;

        self.w_idx = (self.w_idx + 1) & SHIMMER_BUF_MASK;
        flush_denormal(out)
    }
}

/// Complete zero-allocation Global Master FX Rack.
pub struct GlobalFxRack {
    sr: f32,

    // 1. Distortion state (2x oversampled midpoint + post-tone LP)
    dist_prev_l: f32,
    dist_prev_r: f32,
    dist_lp_l: f32,
    dist_lp_r: f32,

    // 2. Chorus state (4-tap quadrature LFO)
    chorus_buf_l: Box<[f32]>,
    chorus_buf_r: Box<[f32]>,
    chorus_w: usize,
    chorus_lfo_phase: f32,

    // 3. Compressor state
    comp_env_db: f32,
    comp_gr_db: f32,

    // 4. Feedback Delay state
    delay_buf_l: Box<[f32]>,
    delay_buf_r: Box<[f32]>,
    delay_w: usize,
    delay_lp_l: f32,
    delay_lp_r: f32,
    smooth_delay_samples: f32,

    // 5. Studio Chamber Reverb + Shimmer state
    reverb: StudioChamberReverb,
    shimmer_l: GranularPitchShifter,
    shimmer_r: GranularPitchShifter,
    shimmer_ap_l: [f32; SHIMMER_AP_LEN_L],
    shimmer_ap_r: [f32; SHIMMER_AP_LEN_R],
    shimmer_ap_idx_l: usize,
    shimmer_ap_idx_r: usize,
    shimmer_fb_l: f32,
    shimmer_fb_r: f32,
    shimmer_hp_l: f32,
    shimmer_hp_r: f32,
    shimmer_lp1_l: f32,
    shimmer_lp1_r: f32,
    shimmer_lp2_l: f32,
    shimmer_lp2_r: f32,

    // 6. Stereo Widener state (Side-channel Bass Mono-Maker LP)
    side_bass_lp: f32,
}

impl Default for GlobalFxRack {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalFxRack {
    pub fn new() -> Self {
        let mut rack = Self {
            sr: 48_000.0,
            dist_prev_l: 0.0,
            dist_prev_r: 0.0,
            dist_lp_l: 0.0,
            dist_lp_r: 0.0,
            chorus_buf_l: vec![0.0; CHORUS_BUF_LEN].into_boxed_slice(),
            chorus_buf_r: vec![0.0; CHORUS_BUF_LEN].into_boxed_slice(),
            chorus_w: 0,
            chorus_lfo_phase: 0.0,
            comp_env_db: -90.0,
            comp_gr_db: 0.0,
            delay_buf_l: vec![0.0; DELAY_BUF_LEN].into_boxed_slice(),
            delay_buf_r: vec![0.0; DELAY_BUF_LEN].into_boxed_slice(),
            delay_w: 0,
            delay_lp_l: 0.0,
            delay_lp_r: 0.0,
            smooth_delay_samples: 0.34 * 48_000.0,
            reverb: StudioChamberReverb::new(),
            shimmer_l: GranularPitchShifter::new(),
            shimmer_r: GranularPitchShifter::new(),
            shimmer_ap_l: [0.0; SHIMMER_AP_LEN_L],
            shimmer_ap_r: [0.0; SHIMMER_AP_LEN_R],
            shimmer_ap_idx_l: 0,
            shimmer_ap_idx_r: 0,
            shimmer_fb_l: 0.0,
            shimmer_fb_r: 0.0,
            shimmer_hp_l: 0.0,
            shimmer_hp_r: 0.0,
            shimmer_lp1_l: 0.0,
            shimmer_lp1_r: 0.0,
            shimmer_lp2_l: 0.0,
            shimmer_lp2_r: 0.0,
            side_bass_lp: 0.0,
        };
        rack.initialize(48_000.0);
        rack
    }

    pub fn initialize(&mut self, sample_rate: f32) {
        self.sr = sample_rate.clamp(8_000.0, 192_000.0);
        self.reverb.initialize(self.sr);
        self.shimmer_l.initialize(self.sr);
        self.shimmer_r.initialize(self.sr);
        self.smooth_delay_samples = (0.34 * self.sr).clamp(64.0, (DELAY_BUF_LEN - 4) as f32);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.dist_prev_l = 0.0;
        self.dist_prev_r = 0.0;
        self.dist_lp_l = 0.0;
        self.dist_lp_r = 0.0;
        self.chorus_buf_l.fill(0.0);
        self.chorus_buf_r.fill(0.0);
        self.chorus_w = 0;
        self.chorus_lfo_phase = 0.0;
        self.comp_env_db = -90.0;
        self.comp_gr_db = 0.0;
        self.delay_buf_l.fill(0.0);
        self.delay_buf_r.fill(0.0);
        self.delay_w = 0;
        self.delay_lp_l = 0.0;
        self.delay_lp_r = 0.0;
        self.reverb.reset();
        self.shimmer_l.reset();
        self.shimmer_r.reset();
        // 90-degree quadrature grain phase offset between L & R for lush wide stereo shimmer
        self.shimmer_r.phase = 0.25;
        self.shimmer_ap_l.fill(0.0);
        self.shimmer_ap_r.fill(0.0);
        self.shimmer_ap_idx_l = 0;
        self.shimmer_ap_idx_r = 0;
        self.shimmer_fb_l = 0.0;
        self.shimmer_fb_r = 0.0;
        self.shimmer_hp_l = 0.0;
        self.shimmer_hp_r = 0.0;
        self.shimmer_lp1_l = 0.0;
        self.shimmer_lp1_r = 0.0;
        self.shimmer_lp2_l = 0.0;
        self.shimmer_lp2_r = 0.0;
        self.side_bass_lp = 0.0;
    }

    /// Current bus compressor gain reduction in dB (`>= 0.0`, e.g. `4.2` means `-4.2 dB` GR).
    #[inline]
    pub fn comp_gain_reduction_db(&self) -> f32 {
        self.comp_gr_db
    }

    #[inline(always)]
    fn shape_sample(x: f32, mode: DistortionMode, gain: f32) -> f32 {
        let u = (x * gain).clamp(-24.0, 24.0);
        match mode {
            DistortionMode::Tube => {
                // Asymmetric warm triode saturation
                let bias = 0.14;
                let y = (u + bias).tanh() - bias.tanh();
                y * 0.92
            }
            DistortionMode::Tape => {
                // Smooth odd-harmonic tape hysteresis soft clip
                let y = (u * 0.85) / (1.0 + (u * 0.85).abs()).sqrt();
                y.clamp(-1.0, 1.0)
            }
            DistortionMode::Fold => {
                // Musical sine wavefolder with soft envelope
                (u * 1.15).sin() * 0.85 + 0.15 * u.tanh()
            }
            DistortionMode::Hard => {
                // Crisp hard clipper with tiny C1 knee
                let a = u.abs();
                if a <= 0.72 {
                    u
                } else {
                    u.signum() * (0.72 + 0.22 * ((a - 0.72) / 0.22).tanh())
                }
            }
        }
    }

    #[inline]
    fn read_chorus_frac(buf: &[f32], w_idx: usize, delay: f32) -> f32 {
        let d = delay.clamp(1.0, (CHORUS_BUF_LEN - 2) as f32);
        let di = d as usize;
        let frac = d - (di as f32);
        let s0 = buf[w_idx.wrapping_sub(di) & CHORUS_BUF_MASK];
        let s1 = buf[w_idx.wrapping_sub(di + 1) & CHORUS_BUF_MASK];
        s0 + frac * (s1 - s0)
    }

    #[inline]
    fn read_delay_frac(buf: &[f32], w_idx: usize, delay: f32) -> f32 {
        let d = delay.clamp(1.0, (DELAY_BUF_LEN - 2) as f32);
        let di = d as usize;
        let frac = d - (di as f32);
        let s0 = buf[w_idx.wrapping_sub(di) & DELAY_BUF_MASK];
        let s1 = buf[w_idx.wrapping_sub(di + 1) & DELAY_BUF_MASK];
        s0 + frac * (s1 - s0)
    }

    /// Processes a single stereo sample through the full Global FX Rack (zero allocations!).
    #[inline]
    /// Applies Mesh's shared `+2.4 dB @ 1850 Hz (Q = 0.85)` master presence shelf inline
    /// on the acoustic master bus (outside FX bypass so FX-off stays bit-transparent).
    pub fn process_master_presence(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.reverb.process_presence(in_l, in_r)
    }

    #[inline]
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32, p: &FxRackParams) -> (f32, f32) {
        let mut l = if in_l.is_finite() { in_l } else { 0.0 };
        let mut r = if in_r.is_finite() { in_r } else { 0.0 };
        let sr = self.sr;

        // 1. Distortion (2x oversampled midpoint + post-tone LPF)
        if p.dist_on && p.dist_mix > 1e-4 {
            let drive = p.dist_drive.clamp(0.0, 1.0);
            let gain = 1.0 + drive * drive * 14.0;
            let mid_l = 0.5 * (l + self.dist_prev_l);
            let mid_r = 0.5 * (r + self.dist_prev_r);
            self.dist_prev_l = l;
            self.dist_prev_r = r;

            let wl = 0.5 * (Self::shape_sample(mid_l, p.dist_mode, gain)
                + Self::shape_sample(l, p.dist_mode, gain));
            let wr = 0.5 * (Self::shape_sample(mid_r, p.dist_mode, gain)
                + Self::shape_sample(r, p.dist_mode, gain));

            let tone_hz = 900.0 + p.dist_tone.clamp(0.0, 1.0).powi(2) * 13_500.0;
            let alpha_tone = (TAU * tone_hz / sr).clamp(0.01, 0.92);
            self.dist_lp_l = flush_denormal(self.dist_lp_l + alpha_tone * (wl - self.dist_lp_l));
            self.dist_lp_r = flush_denormal(self.dist_lp_r + alpha_tone * (wr - self.dist_lp_r));

            let comp_trim = 1.0 / (1.0 + 0.45 * drive);
            let mix = p.dist_mix.clamp(0.0, 1.0);
            l = l * (1.0 - mix) + self.dist_lp_l * comp_trim * mix;
            r = r * (1.0 - mix) + self.dist_lp_r * comp_trim * mix;
        }

        // 2. Chorus (4-tap quadrature LFO stereo ensemble)
        if p.chorus_on && p.chorus_mix > 1e-4 {
            self.chorus_buf_l[self.chorus_w] = l;
            self.chorus_buf_r[self.chorus_w] = r;

            let rate = p.chorus_rate_hz.clamp(0.08, 6.0);
            self.chorus_lfo_phase += rate / sr;
            if self.chorus_lfo_phase >= 1.0 {
                self.chorus_lfo_phase -= 1.0;
            }
            let phi = TAU * self.chorus_lfo_phase;
            let (s0, c0) = phi.sin_cos();
            let depth_ms = 0.6 + p.chorus_depth.clamp(0.0, 1.0) * 5.2;
            let depth_s = depth_ms * 0.001 * sr;
            let base1 = 0.009 * sr;
            let base2 = 0.0145 * sr;

            let tap_l1 = Self::read_chorus_frac(&self.chorus_buf_l, self.chorus_w, base1 + depth_s * s0);
            let tap_l2 = Self::read_chorus_frac(&self.chorus_buf_r, self.chorus_w, base2 - depth_s * c0);
            let tap_r1 = Self::read_chorus_frac(&self.chorus_buf_r, self.chorus_w, base1 + depth_s * c0);
            let tap_r2 = Self::read_chorus_frac(&self.chorus_buf_l, self.chorus_w, base2 - depth_s * s0);

            self.chorus_w = (self.chorus_w + 1) & CHORUS_BUF_MASK;
            let wet_l = 0.55 * tap_l1 + 0.45 * tap_l2;
            let wet_r = 0.55 * tap_r1 + 0.45 * tap_r2;
            let mix = p.chorus_mix.clamp(0.0, 1.0);
            l = l * (1.0 - mix * 0.55) + wet_l * mix;
            r = r * (1.0 - mix * 0.55) + wet_r * mix;
        }

        // 3. Bus Compressor (stereo-linked soft-knee + live GR dB meter)
        if p.comp_on {
            let peak = l.abs().max(r.abs()).max(1e-6);
            let peak_db = 20.0 * peak.log10();
            let atk_s = (p.comp_attack_ms.clamp(0.5, 100.0) * 0.001) * sr;
            let rel_s = (p.comp_release_ms.clamp(15.0, 800.0) * 0.001) * sr;
            let coeff = if peak_db > self.comp_env_db {
                (-1.0 / atk_s.max(1.0)).exp()
            } else {
                (-1.0 / rel_s.max(1.0)).exp()
            };
            self.comp_env_db = coeff * self.comp_env_db + (1.0 - coeff) * peak_db;

            let thresh = p.comp_thresh_db.clamp(-40.0, 0.0);
            let ratio = p.comp_ratio.clamp(1.0, 16.0);
            let knee = 6.0_f32;
            let over = self.comp_env_db - thresh;
            let gr_db = if over <= -0.5 * knee {
                0.0
            } else if over < 0.5 * knee {
                let x = over + 0.5 * knee;
                (1.0 - 1.0 / ratio) * (x * x) / (2.0 * knee)
            } else {
                (1.0 - 1.0 / ratio) * over
            };
            self.comp_gr_db = gr_db.clamp(0.0, 36.0);
            let makeup = p.comp_makeup_db.clamp(0.0, 24.0);
            let gain_lin = 10.0_f32.powf((makeup - self.comp_gr_db) * 0.05);
            l *= gain_lin;
            r *= gain_lin;
        } else {
            self.comp_gr_db *= 0.995;
            if self.comp_gr_db < 1e-4 {
                self.comp_gr_db = 0.0;
            }
        }

        // 4. Feedback Delay (smoothed delay time + damped feedback + stereo/ping-pong)
        if p.delay_on && p.delay_mix > 1e-4 {
            let target_s = (p.delay_time_ms.clamp(15.0, 1800.0) * 0.001 * sr)
                .clamp(32.0, (DELAY_BUF_LEN - 4) as f32);
            self.smooth_delay_samples += 0.0025 * (target_s - self.smooth_delay_samples);

            let dl = Self::read_delay_frac(&self.delay_buf_l, self.delay_w, self.smooth_delay_samples);
            let dr = Self::read_delay_frac(&self.delay_buf_r, self.delay_w, self.smooth_delay_samples);

            let damp_hz = 12_000.0 * (1.0 - 0.88 * p.delay_damping.clamp(0.0, 1.0));
            let alpha_d = (TAU * damp_hz / sr).clamp(0.02, 0.90);
            self.delay_lp_l = flush_denormal(self.delay_lp_l + alpha_d * (dl - self.delay_lp_l));
            self.delay_lp_r = flush_denormal(self.delay_lp_r + alpha_d * (dr - self.delay_lp_r));

            let fb = p.delay_feedback.clamp(0.0, 0.92);
            let (in_dl, in_dr) = if p.delay_ping_pong {
                let mono_in = 0.5 * (l + r);
                (mono_in + self.delay_lp_r * fb, self.delay_lp_l * fb)
            } else {
                (l + self.delay_lp_l * fb, r + self.delay_lp_r * fb)
            };
            self.delay_buf_l[self.delay_w] = in_dl.clamp(-2.5, 2.5);
            self.delay_buf_r[self.delay_w] = in_dr.clamp(-2.5, 2.5);
            self.delay_w = (self.delay_w + 1) & DELAY_BUF_MASK;

            let mix = p.delay_mix.clamp(0.0, 1.0);
            l += dl * mix;
            r += dr * mix;
        }

        // 5. Studio Chamber Reverb + Diffused Pitch-Shifted Shimmer
        let rev_mix = if p.reverb_on {
            p.reverb_mix.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let shim_amt = if p.reverb_on {
            p.shimmer_amount.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if rev_mix > 1e-4 || shim_amt > 1e-4 {
            let eff_rev_mix = rev_mix.max(shim_amt * 0.55);
            // Inject diffused, band-limited pitch-shifted shimmer back into the reverb tank
            let shim_inj = (shim_amt * 0.68).min(0.68);
            let tank_in_l = l + (self.shimmer_fb_l * shim_inj * 1.35).tanh() * 0.90;
            let tank_in_r = r + (self.shimmer_fb_r * shim_inj * 1.35).tanh() * 0.90;

            // 100% pure wet reverb tail (zero dry comb-filtering!)
            let (mut wet_l, mut wet_r) = self.reverb.process_wet_only(tank_in_l, tank_in_r);

            if shim_amt > 1e-4 {
                let ratio = p.shimmer_interval.ratio();
                // 260 Hz highpass on wet tail before pitch-shift prevents muddy low-end rumble
                let alpha_hp = (TAU * 260.0 / sr).clamp(0.005, 0.25);
                self.shimmer_hp_l = flush_denormal(self.shimmer_hp_l + alpha_hp * (wet_l - self.shimmer_hp_l));
                self.shimmer_hp_r = flush_denormal(self.shimmer_hp_r + alpha_hp * (wet_r - self.shimmer_hp_r));
                let hp_l = wet_l - self.shimmer_hp_l;
                let hp_r = wet_r - self.shimmer_hp_r;

                // 90 ms dual-head Hann granular pitch shift
                let shifted_l = self.shimmer_l.process(hp_l, ratio);
                let shifted_r = self.shimmer_r.process(hp_r, ratio);

                // Post-shift Schroeder allpass diffusion smears grain transitions into silk
                let ap_dl = self.shimmer_ap_l[self.shimmer_ap_idx_l];
                let diff_l = -0.58 * shifted_l + ap_dl;
                self.shimmer_ap_l[self.shimmer_ap_idx_l] = flush_denormal(shifted_l + 0.58 * diff_l);
                self.shimmer_ap_idx_l += 1;
                if self.shimmer_ap_idx_l >= SHIMMER_AP_LEN_L {
                    self.shimmer_ap_idx_l = 0;
                }

                let ap_dr = self.shimmer_ap_r[self.shimmer_ap_idx_r];
                let diff_r = -0.58 * shifted_r + ap_dr;
                self.shimmer_ap_r[self.shimmer_ap_idx_r] = flush_denormal(shifted_r + 0.58 * diff_r);
                self.shimmer_ap_idx_r += 1;
                if self.shimmer_ap_idx_r >= SHIMMER_AP_LEN_R {
                    self.shimmer_ap_idx_r = 0;
                }

                // 2-pole 7.8 kHz warm silk lowpass on shimmer halo (preserves octave-up sparkle!)
                let alpha_lp = (TAU * 7800.0 / sr).clamp(0.05, 0.82);
                self.shimmer_lp1_l = flush_denormal(self.shimmer_lp1_l + alpha_lp * (diff_l - self.shimmer_lp1_l));
                self.shimmer_lp2_l = flush_denormal(self.shimmer_lp2_l + alpha_lp * (self.shimmer_lp1_l - self.shimmer_lp2_l));
                self.shimmer_lp1_r = flush_denormal(self.shimmer_lp1_r + alpha_lp * (diff_r - self.shimmer_lp1_r));
                self.shimmer_lp2_r = flush_denormal(self.shimmer_lp2_r + alpha_lp * (self.shimmer_lp1_r - self.shimmer_lp2_r));

                // Cross-feed stereo shimmer feedback AND blend diffused shimmer halo directly into wet output!
                self.shimmer_fb_l = self.shimmer_lp2_r.clamp(-1.2, 1.2);
                self.shimmer_fb_r = self.shimmer_lp2_l.clamp(-1.2, 1.2);
                let halo_g = shim_amt * 1.15;
                wet_l += self.shimmer_lp2_l * halo_g;
                wet_r += self.shimmer_lp2_r * halo_g;
            } else {
                self.shimmer_fb_l *= 0.992;
                self.shimmer_fb_r *= 0.992;
            }

            // Parallel chamber send balance calibrated to match Mesh's studio chamber convolution IR
            let dry_g = (1.0 - 0.18 * eff_rev_mix).clamp(0.0, 1.0);
            let wet_g = eff_rev_mix * 2.15;
            l = l * dry_g + wet_l * wet_g;
            r = r * dry_g + wet_r * wet_g;
        }

        // 6. Stereo Widener (M/S width + Side-channel Bass Mono-Maker HPF)
        if p.widener_on {
            let mid = 0.5 * (l + r);
            let side = 0.5 * (l - r);
            let mono_hz = p.widener_bass_mono_hz.clamp(30.0, 350.0);
            let alpha_m = (TAU * mono_hz / sr).clamp(0.002, 0.25);
            self.side_bass_lp = flush_denormal(self.side_bass_lp + alpha_m * (side - self.side_bass_lp));
            let side_hi = side - self.side_bass_lp;
            let width = p.widener_width.clamp(0.0, 2.0);
            let side_out = side_hi * width;
            l = mid + side_out;
            r = mid - side_out;
        }

        (flush_denormal(l), flush_denormal(r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fx_rack_bypass_is_clean_and_all_six_stages_process_without_nan() {
        let mut fx = GlobalFxRack::new();
        fx.initialize(48_000.0);

        // 1. All-off bypass is identity
        let mut p = FxRackParams {
            reverb_on: false,
            ..Default::default()
        };
        let (bl, br) = fx.process_stereo(0.42, -0.27, &p);
        assert!((bl - 0.42).abs() < 1e-6 && (br + 0.27).abs() < 1e-6);

        // 2. All 6 stages engaged simultaneously on a 440 Hz tone + impulse
        p.dist_on = true;
        p.dist_mode = DistortionMode::Tube;
        p.dist_drive = 0.6;
        p.dist_mix = 0.5;
        p.chorus_on = true;
        p.chorus_mix = 0.4;
        p.comp_on = true;
        p.comp_thresh_db = -18.0;
        p.comp_ratio = 4.0;
        p.delay_on = true;
        p.delay_time_ms = 120.0;
        p.delay_feedback = 0.45;
        p.delay_ping_pong = true;
        p.delay_mix = 0.35;
        p.reverb_on = true;
        p.reverb_mix = 0.30;
        p.shimmer_amount = 0.45;
        p.widener_on = true;
        p.widener_width = 1.45;

        let mut max_gr = 0.0_f32;
        let mut energy = 0.0_f32;
        for i in 0..24_000 {
            let x = if i < 6000 {
                0.75 * (TAU * 440.0 * i as f32 / 48_000.0).sin()
            } else {
                0.0
            };
            let (ol, or) = fx.process_stereo(x, x, &p);
            assert!(ol.is_finite() && or.is_finite(), "NaN/Inf at sample {i}");
            max_gr = max_gr.max(fx.comp_gain_reduction_db());
            if i > 10_000 {
                energy += ol * ol + or * or;
            }
        }
        assert!(max_gr > 2.0, "Compressor should show >2 dB GR on 0.75 peak signal, got {max_gr}");
        assert!(energy > 0.05, "Delay + Shimmer Reverb tail should ring after input stops, got {energy}");
    }
}
