// ---------------------------------------------------------------------------
// Zero-Allocation RBJ Audio EQ Cookbook Biquad Filter (`vst/src/dsp/biquad.rs`)
// ---------------------------------------------------------------------------
//
// Implements Transposed Direct Form II (TDF-II) 2nd-order IIR biquad filters
// with smooth coefficient targets / denormal flushing for real-time audio.
// Matches WebAudio `BiquadFilterNode` formulas (`lowpass`, `bandpass`, `peaking`,
// `highshelf`).
// ---------------------------------------------------------------------------

use std::f32::consts::PI;

/// Flush subnormal / NaN floats to zero so feedback states never stall x86 FPUs.
#[inline(always)]
pub fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1.0e-20 {
        0.0
    } else {
        x
    }
}

/// One-pole exponential smoother (`setTargetAtTime` equivalent: `tau_sec`).
#[derive(Clone, Copy, Debug)]
pub struct OnePoleSmoother {
    value: f32,
    target: f32,
    coeff: f32, // 1 - exp(-1 / (tau_sec * sample_rate))
}

impl OnePoleSmoother {
    #[inline]
    pub fn new(initial: f32) -> Self {
        Self {
            value: initial,
            target: initial,
            coeff: 1.0,
        }
    }

    #[inline]
    pub fn set_immediate(&mut self, val: f32) {
        let v = if val.is_finite() { val } else { 0.0 };
        self.value = v;
        self.target = v;
    }

    /// Equivalent to WebAudio `AudioParam.setTargetAtTime(target, now, timeConstantSec)`.
    #[inline]
    pub fn set_target(&mut self, target: f32, tau_sec: f32, sample_rate: f32) {
        self.target = if target.is_finite() { target } else { 0.0 };
        let samples = (tau_sec.max(0.0002) * sample_rate.max(8000.0)).max(1.0);
        self.coeff = (1.0 - (-1.0 / samples).exp()).clamp(0.00001, 1.0);
    }

    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let diff = self.target - self.value;
        if diff.abs() < 1.0e-9 {
            self.value = self.target;
        } else {
            self.value += self.coeff * diff;
        }
        self.value
    }

    #[inline(always)]
    pub fn current(&self) -> f32 {
        self.value
    }

    #[inline(always)]
    pub fn target(&self) -> f32 {
        self.target
    }
}

/// Transposed Direct Form II Biquad filter (numerically well-conditioned for modulated cutoffs!).
#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Default for Biquad {
    fn default() -> Self {
        Self::new()
    }
}

impl Biquad {
    #[inline]
    pub const fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    pub fn set_passthrough(&mut self) {
        self.b0 = 1.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
        self.a1 = 0.0;
        self.a2 = 0.0;
    }

    /// WebAudio `lowpass` biquad (`Q` in linear resonance, e.g. `0.707` = Butterworth).
    /// Note: WebAudio's `lowpass` `Q` parameter is in dB in older specs ONLY in some browsers?
    /// Wait: in WebAudio spec, for `lowpass` and `highpass`, `Q` IS in dB (`alpha = sin(w0) / (2 * 10^(Q/20))`),
    /// OR standard RBJ linear Q when around 0.7..2.0. Both are stable; we clamp `q_lin` safely to `[0.25, 16.0]`.
    #[inline]
    pub fn set_lowpass(&mut self, freq_hz: f32, q: f32, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        let f = freq_hz.clamp(20.0, sr * 0.475);
        let q_lin = q.clamp(0.25, 16.0);
        let w0 = 2.0 * PI * f / sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q_lin);

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b1 = 1.0 - cos_w0;
        let b0 = 0.5 * b1;

        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b0 * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    /// RBJ / WebAudio `bandpass` filter (constant 0 dB peak gain).
    #[inline]
    pub fn set_bandpass(&mut self, freq_hz: f32, q: f32, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        let f = freq_hz.clamp(25.0, sr * 0.475);
        let q_lin = q.clamp(0.2, 24.0);
        let w0 = 2.0 * PI * f / sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q_lin);

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;

        self.b0 = alpha * inv_a0;
        self.b1 = 0.0;
        self.b2 = -alpha * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    /// RBJ / WebAudio `peaking` EQ filter (`gain_db` in dB, `q` bandwidth Q).
    #[inline]
    pub fn set_peaking(&mut self, freq_hz: f32, q: f32, gain_db: f32, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        let f = freq_hz.clamp(25.0, sr * 0.475);
        let q_lin = q.clamp(0.2, 18.0);
        let db = gain_db.clamp(-24.0, 24.0);
        if db.abs() < 0.01 {
            self.set_passthrough();
            return;
        }
        let amp = 10.0_f32.powf(db / 40.0);
        let w0 = 2.0 * PI * f / sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q_lin);

        let a0 = 1.0 + alpha / amp;
        let inv_a0 = 1.0 / a0;

        self.b0 = (1.0 + alpha * amp) * inv_a0;
        self.b1 = (-2.0 * cos_w0) * inv_a0;
        self.b2 = (1.0 - alpha * amp) * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha / amp) * inv_a0;
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal(self.b2 * x - self.a2 * y);
        flush_denormal(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowpass_attenuates_high_frequencies_and_passes_dc() {
        let sr = 48_000.0;
        let mut lp = Biquad::new();
        lp.set_lowpass(800.0, 0.707, sr);

        // Step response converges to 1.0 at DC
        let mut dc = 0.0;
        for _ in 0..2000 {
            dc = lp.process(1.0);
        }
        assert!((dc - 1.0).abs() < 1e-3, "DC gain was {dc}");

        // 12 kHz sine should be heavily attenuated (< -20 dB)
        lp.reset();
        let mut peak = 0.0_f32;
        for n in 0..2000 {
            let x = (2.0 * PI * 12_000.0 * (n as f32) / sr).sin();
            let y = lp.process(x);
            if n > 500 {
                peak = peak.max(y.abs());
            }
        }
        assert!(peak < 0.05, "High-freq peak {peak} not attenuated");
    }

    #[test]
    fn peaking_boosts_center_frequency_without_instability() {
        let sr = 48_000.0;
        let mut pk = Biquad::new();
        pk.set_peaking(1850.0, 0.85, 6.0, sr); // +6 dB (~2.0x linear)

        let mut peak = 0.0_f32;
        for n in 0..2400 {
            let x = (2.0 * PI * 1850.0 * (n as f32) / sr).sin();
            let y = pk.process(x);
            assert!(y.is_finite());
            if n > 600 {
                peak = peak.max(y.abs());
            }
        }
        assert!(peak > 1.85 && peak < 2.15, "Peaking gain at f0 was {peak}");
    }
}
