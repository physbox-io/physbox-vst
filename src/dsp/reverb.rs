// ---------------------------------------------------------------------------
// Zero-Allocation Studio Chamber Stereo Reverb & Presence Bus (`vst/src/dsp/reverb.rs`)
// ---------------------------------------------------------------------------
//
// Faithfully ports `buildStudioChamberIR` + the 1850 Hz presence peaking shelf
// from `mesh/src/utils/modalAudioWorklet.ts` to a zero-allocation
// real-time stereo studio chamber processor:
//   1. Exact discrete stereo early reflections matching `earlyL` / `earlyR`:
//        L: (11 ms, +0.30), (19 ms, -0.20), (29 ms, +0.14), (42 ms, +0.10)
//        R: (14 ms, +0.28), (22 ms, -0.21), (33 ms, +0.14), (46 ms, +0.09)
//   2. Tight ~0.68 s stereo Householder 4-channel Feedback Delay Network (FDN)
//      with one-pole high-frequency damping + DC-blocking high-pass (matching
//      the `exp(-t / 0.18)` studio-room decay without cathedral wash!).
//   3. 1850 Hz (`Q = 0.85`, `+2.6 dB`) presence peaking EQ filter upstream of
//      the dry/wet split.
//
// All delay buffers are pre-allocated once in `initialize(sample_rate)` up to
// 192 kHz capacity so `process_sample` performs ZERO heap allocations.
// ---------------------------------------------------------------------------

use super::biquad::{flush_denormal, Biquad};

const MAX_SUPPORTED_SR: usize = 192_000;
const EARLY_BUF_CAPACITY: usize = (MAX_SUPPORTED_SR * 60) / 1000 + 64; // > 60 ms at 192 kHz

// Mutually coprime base delay lengths at 48 kHz (~23 ms .. 39 ms) for smooth, flutter-free 0.68 s room tail
const FDN_BASE_DELAYS_48K: [usize; 4] = [1103, 1361, 1607, 1879];
const FDN_MAX_CAPACITY: usize = (1879 * (MAX_SUPPORTED_SR / 48_000)) + 64;

const EARLY_TAPS_L: [(f32, f32); 4] = [
    (0.011, 0.30),
    (0.019, -0.20),
    (0.029, 0.14),
    (0.042, 0.10),
];

const EARLY_TAPS_R: [(f32, f32); 4] = [
    (0.014, 0.28),
    (0.022, -0.21),
    (0.033, 0.14),
    (0.046, 0.09),
];

// Two short Schroeder allpass diffusers feeding the late FDN (matches the 15 ms rise `1 - exp(-t/0.015)`)
const DIFFUSER_BASE_48K: [usize; 2] = [223, 347];
const DIFFUSER_MAX_CAPACITY: usize = (347 * (MAX_SUPPORTED_SR / 48_000)) + 32;

pub struct StudioChamberReverb {
    sample_rate: f32,

    // Upstream 1850 Hz presence peaking EQ (`presenceShelf` in `modalAudioWorklet.ts`)
    presence_l: Biquad,
    presence_r: Biquad,

    // Pre-allocated stereo early reflection delay lines
    early_buf_l: Vec<f32>,
    early_buf_r: Vec<f32>,
    early_write: usize,
    early_len: usize,
    early_offsets_l: [(usize, f32); 4],
    early_offsets_r: [(usize, f32); 4],

    // Input allpass diffusers
    diff_buf_0: Vec<f32>,
    diff_buf_1: Vec<f32>,
    diff_idx_0: usize,
    diff_idx_1: usize,
    diff_len_0: usize,
    diff_len_1: usize,

    // 4x4 Householder FDN for tight ~0.68 s studio chamber tail
    fdn_bufs: [Vec<f32>; 4],
    fdn_idx: [usize; 4],
    fdn_len: [usize; 4],
    fdn_gains: [f32; 4],
    fdn_lp: [f32; 4],
    fdn_hp: [f32; 4],
    lp_damp: f32,
    hp_damp: f32,
}

impl Default for StudioChamberReverb {
    fn default() -> Self {
        Self::new()
    }
}

impl StudioChamberReverb {
    pub fn new() -> Self {
        let mut rev = Self {
            sample_rate: 48_000.0,
            presence_l: Biquad::new(),
            presence_r: Biquad::new(),
            early_buf_l: vec![0.0; EARLY_BUF_CAPACITY],
            early_buf_r: vec![0.0; EARLY_BUF_CAPACITY],
            early_write: 0,
            early_len: EARLY_BUF_CAPACITY,
            early_offsets_l: [(1, 0.0); 4],
            early_offsets_r: [(1, 0.0); 4],
            diff_buf_0: vec![0.0; DIFFUSER_MAX_CAPACITY],
            diff_buf_1: vec![0.0; DIFFUSER_MAX_CAPACITY],
            diff_idx_0: 0,
            diff_idx_1: 0,
            diff_len_0: 223,
            diff_len_1: 347,
            fdn_bufs: [
                vec![0.0; FDN_MAX_CAPACITY],
                vec![0.0; FDN_MAX_CAPACITY],
                vec![0.0; FDN_MAX_CAPACITY],
                vec![0.0; FDN_MAX_CAPACITY],
            ],
            fdn_idx: [0; 4],
            fdn_len: FDN_BASE_DELAYS_48K,
            fdn_gains: [0.78; 4],
            fdn_lp: [0.0; 4],
            fdn_hp: [0.0; 4],
            lp_damp: 0.26,
            hp_damp: 0.018,
        };
        rev.initialize(48_000.0);
        rev
    }

    /// Configures delay tap indices and filter coefficients for `sample_rate` without reallocating if capacity suffices.
    pub fn initialize(&mut self, sample_rate: f32) {
        let sr = sample_rate.clamp(8_000.0, MAX_SUPPORTED_SR as f32);
        self.sample_rate = sr;

        // 1850 Hz, Q = 0.85, +2.6 dB presence peaking filter (exact match to `modalAudioWorklet.ts` lines 211-215)
        self.presence_l.set_peaking(1850.0, 0.85, 2.6, sr);
        self.presence_r.set_peaking(1850.0, 0.85, 2.6, sr);

        let max_early = ((0.055 * sr) as usize + 16).min(self.early_buf_l.len());
        self.early_len = max_early.max(32);

        for (i, &(t_sec, amp)) in EARLY_TAPS_L.iter().enumerate() {
            let d = ((t_sec * sr).round() as usize).clamp(1, self.early_len - 1);
            self.early_offsets_l[i] = (d, amp);
        }
        for (i, &(t_sec, amp)) in EARLY_TAPS_R.iter().enumerate() {
            let d = ((t_sec * sr).round() as usize).clamp(1, self.early_len - 1);
            self.early_offsets_r[i] = (d, amp);
        }

        let sr_scale = sr / 48_000.0;
        self.diff_len_0 = ((DIFFUSER_BASE_48K[0] as f32 * sr_scale).round() as usize)
            .clamp(16, self.diff_buf_0.len() - 1);
        self.diff_len_1 = ((DIFFUSER_BASE_48K[1] as f32 * sr_scale).round() as usize)
            .clamp(16, self.diff_buf_1.len() - 1);

        // Exponential decay time constant tau = 0.18 s => RT60 = 0.18 * ln(1000) ≈ 1.24 s, subtle ~0.68 s chamber tail
        let tau_sec = 0.18_f32;
        for i in 0..4 {
            let len = ((FDN_BASE_DELAYS_48K[i] as f32 * sr_scale).round() as usize)
                .clamp(32, self.fdn_bufs[i].len() - 1);
            self.fdn_len[i] = len;
            let delay_sec = (len as f32) / sr;
            self.fdn_gains[i] = (-delay_sec / tau_sec).exp().clamp(0.0, 0.94);
        }

        // Scale 1-pole HF damping (~3.8 kHz) and LF DC/mud high-pass (~140 Hz) cleanly across sample rates
        self.lp_damp = (1.0 - (-2.0 * std::f32::consts::PI * 3800.0 / sr).exp()).clamp(0.04, 0.85);
        self.hp_damp = (1.0 - (-2.0 * std::f32::consts::PI * 135.0 / sr).exp()).clamp(0.002, 0.15);

        self.reset();
    }

    pub fn reset(&mut self) {
        self.presence_l.reset();
        self.presence_r.reset();
        self.early_buf_l.fill(0.0);
        self.early_buf_r.fill(0.0);
        self.early_write = 0;
        self.diff_buf_0.fill(0.0);
        self.diff_buf_1.fill(0.0);
        self.diff_idx_0 = 0;
        self.diff_idx_1 = 0;
        for b in &mut self.fdn_bufs {
            b.fill(0.0);
        }
        self.fdn_idx = [0; 4];
        self.fdn_lp = [0.0; 4];
        self.fdn_hp = [0.0; 4];
    }

    #[inline(always)]
    fn process_allpass(buf: &mut [f32], idx: &mut usize, len: usize, x: f32, g: f32) -> f32 {
        let delayed = buf[*idx];
        let v = flush_denormal(x - g * delayed);
        buf[*idx] = v;
        *idx += 1;
        if *idx >= len {
            *idx = 0;
        }
        delayed + g * v
    }

    /// Applies Mesh's shared `+2.4 dB @ 1850 Hz (Q = 0.85)` master presence shelf inline.
    #[inline]
    pub fn process_presence(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        (self.presence_l.process(in_l), self.presence_r.process(in_r))
    }

    /// Processes a stereo frame through the 1850 Hz presence filter and studio chamber reverb.
    /// `reverb_mix` in `[0.0, 1.0]` (`0.13` matches Mesh's default wet mix).
    #[inline]
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32, reverb_mix: f32) -> (f32, f32) {
        let pres_l = self.presence_l.process(in_l);
        let pres_r = self.presence_r.process(in_r);

        let mix = reverb_mix.clamp(0.0, 1.0);
        if mix <= 1.0e-5 {
            return (pres_l, pres_r);
        }

        // Write into early-reflection delay line
        let w = self.early_write;
        self.early_buf_l[w] = pres_l;
        self.early_buf_r[w] = pres_r;

        let elen = self.early_len;
        let mut early_l = 0.0_f32;
        for &(off, amp) in &self.early_offsets_l {
            let r_idx = if w >= off { w - off } else { elen + w - off };
            early_l += self.early_buf_l[r_idx] * amp;
        }
        let mut early_r = 0.0_f32;
        for &(off, amp) in &self.early_offsets_r {
            let r_idx = if w >= off { w - off } else { elen + w - off };
            early_r += self.early_buf_r[r_idx] * amp;
        }

        self.early_write += 1;
        if self.early_write >= elen {
            self.early_write = 0;
        }

        // Diffuse mono-ish sum + stereo difference into the 4-line Householder FDN
        let mono_in = 0.5 * (pres_l + pres_r) + 0.25 * (early_l + early_r);
        let diff0 = Self::process_allpass(
            &mut self.diff_buf_0,
            &mut self.diff_idx_0,
            self.diff_len_0,
            mono_in,
            0.5,
        );
        let diff1 = Self::process_allpass(
            &mut self.diff_buf_1,
            &mut self.diff_idx_1,
            self.diff_len_1,
            diff0,
            0.45,
        );

        let mut d_out = [0.0_f32; 4];
        for i in 0..4 {
            let raw = self.fdn_bufs[i][self.fdn_idx[i]];
            // One-pole lowpass + DC/mud highpass matching `modalAudioWorklet.ts` lines 157-162
            self.fdn_lp[i] = flush_denormal(self.fdn_lp[i] + self.lp_damp * (raw - self.fdn_lp[i]));
            self.fdn_hp[i] =
                flush_denormal(self.fdn_hp[i] + self.hp_damp * (self.fdn_lp[i] - self.fdn_hp[i]));
            d_out[i] = self.fdn_lp[i] - self.fdn_hp[i];
        }

        // Orthogonal 4x4 Householder reflection matrix: H = I - (2/4) * 1 * 1^T => y_i = x_i - 0.5 * sum(x)
        let sum_d = 0.5 * (d_out[0] + d_out[1] + d_out[2] + d_out[3]);
        let side_in = 0.25 * (pres_l - pres_r);
        let excites = [
            diff1 + side_in,
            diff1 - side_in,
            -diff1 + side_in,
            -diff1 - side_in,
        ];

        for i in 0..4 {
            let fb = (d_out[i] - sum_d) * self.fdn_gains[i] + excites[i] * 0.28;
            let idx = self.fdn_idx[i];
            self.fdn_bufs[i][idx] = flush_denormal(fb);
            let next = idx + 1;
            self.fdn_idx[i] = if next >= self.fdn_len[i] { 0 } else { next };
        }

        let tail_l = (d_out[0] + d_out[2]) * 0.36;
        let tail_r = (d_out[1] + d_out[3]) * 0.36;

        let wet_l = early_l + tail_l;
        let wet_r = early_r + tail_r;

        // Equal-clarity dry/wet blend calibrated so `reverb_mix = 0.13` matches `dry = 0.90, wet = 0.13`
        let dry = (1.0 - 0.55 * mix).clamp(0.0, 1.0);
        let wet = mix * 1.15;

        (
            flush_denormal(pres_l * dry + wet_l * wet),
            flush_denormal(pres_r * dry + wet_r * wet),
        )
    }

    /// Processes a single stereo sample through the chamber reverb tank and returns the
    /// **100% pure wet** stereo reflection + FDN tail (no dry bleed, no presence EQ coloration).
    #[inline]
    pub fn process_wet_only(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let w = self.early_write;
        self.early_buf_l[w] = in_l;
        self.early_buf_r[w] = in_r;

        let elen = self.early_len;
        let mut early_l = 0.0_f32;
        for &(off, amp) in &self.early_offsets_l {
            let r_idx = if w >= off { w - off } else { elen + w - off };
            early_l += self.early_buf_l[r_idx] * amp;
        }
        let mut early_r = 0.0_f32;
        for &(off, amp) in &self.early_offsets_r {
            let r_idx = if w >= off { w - off } else { elen + w - off };
            early_r += self.early_buf_r[r_idx] * amp;
        }

        self.early_write += 1;
        if self.early_write >= elen {
            self.early_write = 0;
        }

        let mono_in = 0.5 * (in_l + in_r) + 0.25 * (early_l + early_r);
        let diff0 = Self::process_allpass(
            &mut self.diff_buf_0,
            &mut self.diff_idx_0,
            self.diff_len_0,
            mono_in,
            0.52,
        );
        let diff1 = Self::process_allpass(
            &mut self.diff_buf_1,
            &mut self.diff_idx_1,
            self.diff_len_1,
            diff0,
            0.48,
        );

        let mut d_out = [0.0_f32; 4];
        for i in 0..4 {
            let raw = self.fdn_bufs[i][self.fdn_idx[i]];
            self.fdn_lp[i] = flush_denormal(self.fdn_lp[i] + self.lp_damp * (raw - self.fdn_lp[i]));
            self.fdn_hp[i] =
                flush_denormal(self.fdn_hp[i] + self.hp_damp * (self.fdn_lp[i] - self.fdn_hp[i]));
            d_out[i] = self.fdn_lp[i] - self.fdn_hp[i];
        }

        let sum_d = 0.5 * (d_out[0] + d_out[1] + d_out[2] + d_out[3]);
        let side_in = 0.25 * (in_l - in_r);
        let excites = [
            diff1 + side_in,
            diff1 - side_in,
            -diff1 + side_in,
            -diff1 - side_in,
        ];

        for i in 0..4 {
            let fb = (d_out[i] - sum_d) * self.fdn_gains[i] + excites[i] * 0.28;
            let idx = self.fdn_idx[i];
            self.fdn_bufs[i][idx] = flush_denormal(fb);
            let next = idx + 1;
            self.fdn_idx[i] = if next >= self.fdn_len[i] { 0 } else { next };
        }

        let tail_l = (d_out[0] + d_out[2]) * 0.36;
        let tail_r = (d_out[1] + d_out[3]) * 0.36;
        (flush_denormal(early_l + tail_l), flush_denormal(early_r + tail_r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_reverb_impulse_produces_stereo_reflections_and_decays_to_silence() {
        for &sr in &[44_100.0_f32, 48_000.0, 96_000.0] {
            let mut rev = StudioChamberReverb::new();
            rev.initialize(sr);

            let (y0_l, y0_r) = rev.process_stereo(1.0, 1.0, 0.25);
            assert!(y0_l.is_finite() && y0_r.is_finite());

            let mut early_energy_l = 0.0_f32;
            let mut early_energy_r = 0.0_f32;
            let mut stereo_diff = 0.0_f32;
            let n_early = (0.12 * sr) as usize;
            for _ in 0..n_early {
                let (l, r) = rev.process_stereo(0.0, 0.0, 0.25);
                assert!(l.is_finite() && r.is_finite());
                early_energy_l += l * l;
                early_energy_r += r * r;
                stereo_diff += (l - r).abs();
            }
            assert!(early_energy_l > 0.01, "Missing left reverb energy at {sr} Hz");
            assert!(early_energy_r > 0.01, "Missing right reverb energy at {sr} Hz");
            assert!(stereo_diff > 0.02, "Reverb should have true stereo decorrelation");

            // Advance 2.5 seconds -> tail must decay cleanly below -80 dB without NaNs or denormals
            let n_tail = (2.5 * sr) as usize;
            let mut max_end = 0.0_f32;
            for i in 0..n_tail {
                let (l, r) = rev.process_stereo(0.0, 0.0, 0.25);
                assert!(l.is_finite() && r.is_finite());
                if i > n_tail - 512 {
                    max_end = max_end.max(l.abs()).max(r.abs());
                }
            }
            assert!(max_end < 1.0e-4, "Reverb did not decay cleanly: max_end={max_end}");
        }
    }
}
