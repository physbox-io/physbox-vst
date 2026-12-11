// ---------------------------------------------------------------------------
// Real-Time Zero-Allocation 3D Vibro-Acoustic Body FIR Convolver (`vst/src/dsp/convolver.rs`)
// ---------------------------------------------------------------------------
//
// Convolves the summed stereo voice excitation bus with Mesh's simulated 3D
// FDTD / Kirchhoff shell-and-cavity impulse response (`simulate3DVibroAcousticIR`
// in `mesh/src/utils/solidAcoustics3D.ts`, up to 4096 taps @ 48 kHz
// = 85.3 ms, resampled up to 16,384 taps @ 192 kHz).
//
// Architecture:
//   1. Zero-Latency Hybrid Uniform Partitioned Overlap-Save (UPOLS):
//      - Partition 0 (`taps 0..63`): 64-tap direct time-domain FIR over a
//        double-mirrored contiguous ring buffer (SIMD auto-vectorized, 0 samples
//        of input-to-output latency: `y[0] == ir[0] * x[0]`!).
//      - Partitions `1 .. P-1` (`taps 64 .. P*64 - 1`): uniform 64-sample
//        partitions evaluated via 128-point radix-2 FFT overlap-save once every
//        64 samples!
//   2. Stereo-in-One-Complex-FFT Trick:
//      Because the 3D `body_ir` `h[n]` is purely real-valued (`Im(h[n]) = 0`),
//      packing stereo input as `z[n] = x_L[n] + i * x_R[n]` convolves BOTH
//      left and right stereo channels simultaneously in a SINGLE 128-point
//      complex FFT + FDL multiply-accumulate + IFFT (`Re = y_L, Im = y_R`)!
//   3. Dual-Slot (A/B) Click-Free Preset Crossfading:
//      When `set_ir` swaps to a different non-zero IR while audio is actively
//      ringing, the previous slot continues rendering its natural 85 ms decay
//      over a smooth ~12 ms cosine/linear crossfade while the new slot fades in,
//      eliminating preset-change clicks with ZERO heap allocations!
// ---------------------------------------------------------------------------

use std::f32::consts::TAU;

use super::biquad::flush_denormal;

/// Maximum tap count stored inside `BodyIrPatch` (up to 500 ms @ 48 kHz WebGPU stereo FDTD IR).
pub const MAX_BODY_IR_TAPS: usize = 24_000;

const PART_LEN: usize = 64;
const FFT_LEN: usize = PART_LEN * 2; // 128
const MAX_INTERNAL_TAPS: usize = 24_576; // 384 partitions * 64
const MAX_PARTITIONS: usize = MAX_INTERNAL_TAPS / PART_LEN; // 384
const MAX_TAIL_PARTITIONS: usize = MAX_PARTITIONS - 1; // 383

/// Real-time-safe 3D Body Impulse Response payload (wrapped in `Arc` inside `ActiveLayerPatch`).
#[derive(Clone)]
pub struct BodyIrPatch {
    pub enabled: bool,
    pub sample_rate: f32,
    pub len: usize,
    pub samples: Vec<f32>,
    pub samples_r: Option<Vec<f32>>,
    pub radiation_gain: f32,
    pub signature_hash: u64,
}

impl Default for BodyIrPatch {
    fn default() -> Self {
        Self::disabled()
    }
}

impl BodyIrPatch {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            sample_rate: 48_000.0,
            len: 0,
            samples: Vec::new(),
            samples_r: None,
            radiation_gain: 1.0,
            signature_hash: 0,
        }
    }

    pub fn from_slice(
        src: &[f32],
        sample_rate: f32,
        radiation_gain: f32,
        signature_hash: u64,
    ) -> Self {
        Self::from_stereo_slices(src, None, sample_rate, radiation_gain, signature_hash)
    }

    pub fn from_stereo_slices(
        src_l: &[f32],
        src_r: Option<&[f32]>,
        sample_rate: f32,
        radiation_gain: f32,
        signature_hash: u64,
    ) -> Self {
        if src_l.is_empty() {
            return Self::disabled();
        }
        let sr = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let copy_len = src_l.len().min(MAX_BODY_IR_TAPS);
        let mut samples = Vec::with_capacity(copy_len);
        let mut peak = 0.0_f32;
        for &s in src_l.iter().take(copy_len) {
            let clean = if s.is_finite() { s } else { 0.0 };
            samples.push(clean);
            peak = peak.max(clean.abs());
        }
        let samples_r = src_r.and_then(|r_slice| {
            if r_slice.is_empty() {
                return None;
            }
            let r_len = r_slice.len().min(copy_len);
            let mut rv = Vec::with_capacity(copy_len);
            for i in 0..copy_len {
                let s = if i < r_len { r_slice[i] } else { 0.0 };
                let clean = if s.is_finite() { s } else { 0.0 };
                rv.push(clean);
                peak = peak.max(clean.abs());
            }
            Some(rv)
        });
        if peak < 1.0e-8 {
            return Self::disabled();
        }
        let sig = if signature_hash != 0 {
            signature_hash
        } else {
            hash_ir_samples(&samples, samples_r.as_deref(), sr)
        };
        Self {
            enabled: true,
            sample_rate: sr,
            len: copy_len,
            samples,
            samples_r,
            radiation_gain: if radiation_gain.is_finite() && radiation_gain > 0.0 {
                radiation_gain.clamp(0.1, 4.0)
            } else {
                1.0
            },
            signature_hash: sig,
        }
    }
}

#[inline]
fn hash_ir_samples(samples: &[f32], samples_r: Option<&[f32]>, sample_rate: f32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in sample_rate.to_bits().to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let step = (samples.len() / 64).max(1);
    for s in samples.iter().step_by(step) {
        for b in s.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    if let Some(sr_slice) = samples_r {
        h ^= 0x5354_4552_454F_u64;
        let r_step = (sr_slice.len() / 64).max(1);
        for s in sr_slice.iter().step_by(r_step) {
            for b in s.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h ^ (samples.len() as u64)
}

/// Precomputed bit-reversal & twiddle tables for 128-point radix-2 FFT (`FFT_LEN = 128`).
struct Radix2Tables128 {
    bit_rev: [u8; FFT_LEN],
    twiddle_cos: [f32; FFT_LEN / 2],
    twiddle_sin: [f32; FFT_LEN / 2],
}

impl Radix2Tables128 {
    fn new() -> Self {
        let mut bit_rev = [0_u8; FFT_LEN];
        let bits = FFT_LEN.trailing_zeros(); // 7 for 128
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - bits)) as u8;
        }
        let mut twiddle_cos = [0.0_f32; FFT_LEN / 2];
        let mut twiddle_sin = [0.0_f32; FFT_LEN / 2];
        for k in 0..(FFT_LEN / 2) {
            let angle = -TAU * (k as f32) / (FFT_LEN as f32);
            let (s, c) = angle.sin_cos();
            twiddle_cos[k] = c;
            twiddle_sin[k] = s;
        }
        Self {
            bit_rev,
            twiddle_cos,
            twiddle_sin,
        }
    }

    #[inline]
    fn fft_in_place(&self, re: &mut [f32; FFT_LEN], im: &mut [f32; FFT_LEN]) {
        for (i, &rev) in self.bit_rev.iter().enumerate() {
            let j = rev as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut half = 1_usize;
        let mut step = FFT_LEN / 2;
        while half < FFT_LEN {
            let stride = half * 2;
            let mut base = 0_usize;
            while base < FFT_LEN {
                let mut tw_idx = 0_usize;
                for k in 0..half {
                    let i0 = base + k;
                    let i1 = i0 + half;
                    let wr = self.twiddle_cos[tw_idx];
                    let wi = self.twiddle_sin[tw_idx];
                    let xr = re[i1];
                    let xi = im[i1];
                    let tr = wr * xr - wi * xi;
                    let ti = wr * xi + wi * xr;
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                    tw_idx += step;
                }
                base += stride;
            }
            half = stride;
            step >>= 1;
        }
    }

    #[inline]
    fn ifft_in_place(&self, re: &mut [f32; FFT_LEN], im: &mut [f32; FFT_LEN]) {
        for x in im.iter_mut() {
            *x = -*x;
        }
        self.fft_in_place(re, im);
        const INV_N: f32 = 1.0 / (FFT_LEN as f32);
        for i in 0..FFT_LEN {
            re[i] *= INV_N;
            im[i] = -im[i] * INV_N;
        }
    }
}

/// Single zero-latency stereo UPOLS convolver engine with pre-allocated FDL & spectrum buffers.
struct ConvolverSlot {
    active: bool,
    is_stereo: bool,
    has_energy: bool,
    silent_blocks: usize,
    num_partitions: usize,

    // Partition 0 (`0..64`) direct-form time-domain head + double-mirrored contiguous history
    head_ir: [f32; PART_LEN],
    head_ir_r: [f32; PART_LEN],
    head_hist_l: [f32; PART_LEN * 2],
    head_hist_r: [f32; PART_LEN * 2],
    head_pos: usize,

    // Overlap-save block collection (`64` prev + `64` cur -> `128` FFT)
    block_pos: usize,
    prev_block_l: [f32; PART_LEN],
    prev_block_r: [f32; PART_LEN],
    cur_block_l: [f32; PART_LEN],
    cur_block_r: [f32; PART_LEN],
    tail_out_l: [f32; PART_LEN],
    tail_out_r: [f32; PART_LEN],

    // Pre-allocated flattened `[MAX_TAIL_PARTITIONS * FFT_LEN]` spectra (zero runtime allocs!)
    h_tail_re: Vec<f32>,
    h_tail_im: Vec<f32>,
    h_tail_r_re: Vec<f32>,
    h_tail_r_im: Vec<f32>,
    fdl_re: Vec<f32>,
    fdl_im: Vec<f32>,
    fdl_r_re: Vec<f32>,
    fdl_r_im: Vec<f32>,
    fdl_head: usize,

    // Scratch buffers for FFT/IFFT
    work_re: [f32; FFT_LEN],
    work_im: [f32; FFT_LEN],
    acc_re: [f32; FFT_LEN],
    acc_im: [f32; FFT_LEN],
}

impl ConvolverSlot {
    fn new() -> Self {
        let cap = MAX_TAIL_PARTITIONS * FFT_LEN;
        Self {
            active: false,
            is_stereo: false,
            has_energy: false,
            silent_blocks: 0,
            num_partitions: 0,
            head_ir: [0.0; PART_LEN],
            head_ir_r: [0.0; PART_LEN],
            head_hist_l: [0.0; PART_LEN * 2],
            head_hist_r: [0.0; PART_LEN * 2],
            head_pos: 0,
            block_pos: 0,
            prev_block_l: [0.0; PART_LEN],
            prev_block_r: [0.0; PART_LEN],
            cur_block_l: [0.0; PART_LEN],
            cur_block_r: [0.0; PART_LEN],
            tail_out_l: [0.0; PART_LEN],
            tail_out_r: [0.0; PART_LEN],
            h_tail_re: vec![0.0; cap],
            h_tail_im: vec![0.0; cap],
            h_tail_r_re: vec![0.0; cap],
            h_tail_r_im: vec![0.0; cap],
            fdl_re: vec![0.0; cap],
            fdl_im: vec![0.0; cap],
            fdl_r_re: vec![0.0; cap],
            fdl_r_im: vec![0.0; cap],
            fdl_head: 0,
            work_re: [0.0; FFT_LEN],
            work_im: [0.0; FFT_LEN],
            acc_re: [0.0; FFT_LEN],
            acc_im: [0.0; FFT_LEN],
        }
    }

    fn clear_state(&mut self) {
        self.has_energy = false;
        self.silent_blocks = 0;
        self.head_hist_l.fill(0.0);
        self.head_hist_r.fill(0.0);
        self.head_pos = 0;
        self.block_pos = 0;
        self.prev_block_l.fill(0.0);
        self.prev_block_r.fill(0.0);
        self.cur_block_l.fill(0.0);
        self.cur_block_r.fill(0.0);
        self.tail_out_l.fill(0.0);
        self.tail_out_r.fill(0.0);
        let used_tail = self.num_partitions.saturating_sub(1);
        if used_tail > 0 {
            let used_bins = used_tail * FFT_LEN;
            self.fdl_re[..used_bins].fill(0.0);
            self.fdl_im[..used_bins].fill(0.0);
            self.fdl_r_re[..used_bins].fill(0.0);
            self.fdl_r_im[..used_bins].fill(0.0);
        }
        self.fdl_head = 0;
    }

    fn disable(&mut self) {
        self.active = false;
        self.is_stereo = false;
        self.clear_state();
        self.num_partitions = 0;
    }

    fn load_taps(&mut self, taps_l: &[f32], taps_r: Option<&[f32]>, tables: &Radix2Tables128) {
        let len = taps_l.len().min(MAX_INTERNAL_TAPS);
        if len == 0 {
            self.disable();
            return;
        }
        let num_parts = len.div_ceil(PART_LEN).min(MAX_PARTITIONS);
        self.num_partitions = num_parts;
        self.is_stereo = taps_r.is_some();
        self.clear_state();

        // Partition 0 -> direct time-domain head
        self.head_ir.fill(0.0);
        let head_n = len.min(PART_LEN);
        self.head_ir[..head_n].copy_from_slice(&taps_l[..head_n]);
        if let Some(tr) = taps_r {
            self.head_ir_r.fill(0.0);
            let r_head = tr.len().min(head_n);
            self.head_ir_r[..r_head].copy_from_slice(&tr[..r_head]);
        } else {
            self.head_ir_r = self.head_ir;
        }

        // Partitions 1 .. num_parts - 1 -> 128-point forward FFT spectra
        for p in 1..num_parts {
            let start = p * PART_LEN;
            let end = (start + PART_LEN).min(len);
            let count = end.saturating_sub(start);
            self.work_re.fill(0.0);
            self.work_im.fill(0.0);
            if count > 0 {
                self.work_re[..count].copy_from_slice(&taps_l[start..end]);
            }
            tables.fft_in_place(&mut self.work_re, &mut self.work_im);
            let dst_off = (p - 1) * FFT_LEN;
            self.h_tail_re[dst_off..dst_off + FFT_LEN].copy_from_slice(&self.work_re);
            self.h_tail_im[dst_off..dst_off + FFT_LEN].copy_from_slice(&self.work_im);

            if let Some(tr) = taps_r {
                let r_end = (start + PART_LEN).min(tr.len());
                let r_count = r_end.saturating_sub(start);
                self.work_re.fill(0.0);
                self.work_im.fill(0.0);
                if r_count > 0 {
                    self.work_re[..r_count].copy_from_slice(&tr[start..r_end]);
                }
                tables.fft_in_place(&mut self.work_re, &mut self.work_im);
                self.h_tail_r_re[dst_off..dst_off + FFT_LEN].copy_from_slice(&self.work_re);
                self.h_tail_r_im[dst_off..dst_off + FFT_LEN].copy_from_slice(&self.work_im);
            }
        }

        self.active = true;
    }

    #[inline]
    fn process_sample(&mut self, in_l: f32, in_r: f32, tables: &Radix2Tables128) -> (f32, f32) {
        if !self.active || self.num_partitions == 0 {
            return (0.0, 0.0);
        }

        let clean_l = flush_denormal(in_l);
        let clean_r = flush_denormal(in_r);

        // Idle fast-path: skip convolution work when input is silent and IR tail has fully drained
        if clean_l == 0.0 && clean_r == 0.0 && !self.has_energy {
            return (0.0, 0.0);
        }
        if clean_l != 0.0 || clean_r != 0.0 {
            self.has_energy = true;
            self.silent_blocks = 0;
        }

        // 1. Write sample into double-mirrored ring buffer for contiguous 64-tap SIMD dot product
        let pos = if self.head_pos == 0 {
            PART_LEN - 1
        } else {
            self.head_pos - 1
        };
        self.head_pos = pos;
        self.head_hist_l[pos] = clean_l;
        self.head_hist_l[pos + PART_LEN] = clean_l;
        self.head_hist_r[pos] = clean_r;
        self.head_hist_r[pos + PART_LEN] = clean_r;

        let hist_l = &self.head_hist_l[pos..pos + PART_LEN];
        let hist_r = &self.head_hist_r[pos..pos + PART_LEN];
        let mut head_l = 0.0_f32;
        let mut head_r = 0.0_f32;
        for k in 0..PART_LEN {
            head_l += self.head_ir[k] * hist_l[k];
            head_r += self.head_ir_r[k] * hist_r[k];
        }

        let bp = self.block_pos;
        let out_l = flush_denormal(head_l + self.tail_out_l[bp]);
        let out_r = flush_denormal(head_r + self.tail_out_r[bp]);

        self.cur_block_l[bp] = clean_l;
        self.cur_block_r[bp] = clean_r;

        let next_bp = bp + 1;
        if next_bp == PART_LEN {
            self.block_pos = 0;
            self.advance_tail_partition(tables);
        } else {
            self.block_pos = next_bp;
        }

        (out_l, out_r)
    }

    fn advance_tail_partition(&mut self, tables: &Radix2Tables128) {
        let mut block_energy = 0.0_f32;
        for i in 0..PART_LEN {
            block_energy +=
                self.cur_block_l[i] * self.cur_block_l[i] + self.cur_block_r[i] * self.cur_block_r[i];
        }
        if block_energy < 1.0e-24 {
            self.silent_blocks += 1;
        } else {
            self.silent_blocks = 0;
        }

        let tail_parts = self.num_partitions.saturating_sub(1);
        if tail_parts == 0 {
            self.prev_block_l = self.cur_block_l;
            self.prev_block_r = self.cur_block_r;
            if self.silent_blocks > 2 {
                self.clear_state();
            }
            return;
        }

        if self.silent_blocks > tail_parts + 2 {
            self.clear_state();
            return;
        }

        let fdl_head = if self.fdl_head == 0 {
            tail_parts - 1
        } else {
            self.fdl_head - 1
        };
        self.fdl_head = fdl_head;
        let head_off = fdl_head * FFT_LEN;

        if !self.is_stereo {
            // Fast mono-IR path: pack stereo into complex `z = L + i*R` (1 FFT + 1 IFFT)
            self.work_re[..PART_LEN].copy_from_slice(&self.prev_block_l);
            self.work_re[PART_LEN..].copy_from_slice(&self.cur_block_l);
            self.work_im[..PART_LEN].copy_from_slice(&self.prev_block_r);
            self.work_im[PART_LEN..].copy_from_slice(&self.cur_block_r);
            self.prev_block_l = self.cur_block_l;
            self.prev_block_r = self.cur_block_r;

            tables.fft_in_place(&mut self.work_re, &mut self.work_im);
            self.fdl_re[head_off..head_off + FFT_LEN].copy_from_slice(&self.work_re);
            self.fdl_im[head_off..head_off + FFT_LEN].copy_from_slice(&self.work_im);

            self.acc_re.fill(0.0);
            self.acc_im.fill(0.0);
            for t_idx in 0..tail_parts {
                let mut slot_idx = fdl_head + t_idx;
                if slot_idx >= tail_parts {
                    slot_idx -= tail_parts;
                }
                let x_off = slot_idx * FFT_LEN;
                let h_off = t_idx * FFT_LEN;
                let x_re = &self.fdl_re[x_off..x_off + FFT_LEN];
                let x_im = &self.fdl_im[x_off..x_off + FFT_LEN];
                let h_re = &self.h_tail_re[h_off..h_off + FFT_LEN];
                let h_im = &self.h_tail_im[h_off..h_off + FFT_LEN];
                for bin in 0..FFT_LEN {
                    let xr = x_re[bin];
                    let xi = x_im[bin];
                    let hr = h_re[bin];
                    let hi = h_im[bin];
                    self.acc_re[bin] += xr * hr - xi * hi;
                    self.acc_im[bin] += xr * hi + xi * hr;
                }
            }
            tables.ifft_in_place(&mut self.acc_re, &mut self.acc_im);
            for r in 0..PART_LEN {
                self.tail_out_l[r] = flush_denormal(self.acc_re[PART_LEN + r]);
                self.tail_out_r[r] = flush_denormal(self.acc_im[PART_LEN + r]);
            }
        } else {
            // True stereo IR path: independent L and R UPOLS convolutions
            // Left channel
            self.work_re[..PART_LEN].copy_from_slice(&self.prev_block_l);
            self.work_re[PART_LEN..].copy_from_slice(&self.cur_block_l);
            self.work_im.fill(0.0);
            self.prev_block_l = self.cur_block_l;
            tables.fft_in_place(&mut self.work_re, &mut self.work_im);
            self.fdl_re[head_off..head_off + FFT_LEN].copy_from_slice(&self.work_re);
            self.fdl_im[head_off..head_off + FFT_LEN].copy_from_slice(&self.work_im);

            self.acc_re.fill(0.0);
            self.acc_im.fill(0.0);
            for t_idx in 0..tail_parts {
                let mut slot_idx = fdl_head + t_idx;
                if slot_idx >= tail_parts {
                    slot_idx -= tail_parts;
                }
                let x_off = slot_idx * FFT_LEN;
                let h_off = t_idx * FFT_LEN;
                let x_re = &self.fdl_re[x_off..x_off + FFT_LEN];
                let x_im = &self.fdl_im[x_off..x_off + FFT_LEN];
                let h_re = &self.h_tail_re[h_off..h_off + FFT_LEN];
                let h_im = &self.h_tail_im[h_off..h_off + FFT_LEN];
                for bin in 0..FFT_LEN {
                    self.acc_re[bin] += x_re[bin] * h_re[bin] - x_im[bin] * h_im[bin];
                    self.acc_im[bin] += x_re[bin] * h_im[bin] + x_im[bin] * h_re[bin];
                }
            }
            tables.ifft_in_place(&mut self.acc_re, &mut self.acc_im);
            for r in 0..PART_LEN {
                self.tail_out_l[r] = flush_denormal(self.acc_re[PART_LEN + r]);
            }

            // Right channel
            self.work_re[..PART_LEN].copy_from_slice(&self.prev_block_r);
            self.work_re[PART_LEN..].copy_from_slice(&self.cur_block_r);
            self.work_im.fill(0.0);
            self.prev_block_r = self.cur_block_r;
            tables.fft_in_place(&mut self.work_re, &mut self.work_im);
            self.fdl_r_re[head_off..head_off + FFT_LEN].copy_from_slice(&self.work_re);
            self.fdl_r_im[head_off..head_off + FFT_LEN].copy_from_slice(&self.work_im);

            self.acc_re.fill(0.0);
            self.acc_im.fill(0.0);
            for t_idx in 0..tail_parts {
                let mut slot_idx = fdl_head + t_idx;
                if slot_idx >= tail_parts {
                    slot_idx -= tail_parts;
                }
                let x_off = slot_idx * FFT_LEN;
                let h_off = t_idx * FFT_LEN;
                let x_re = &self.fdl_r_re[x_off..x_off + FFT_LEN];
                let x_im = &self.fdl_r_im[x_off..x_off + FFT_LEN];
                let h_re = &self.h_tail_r_re[h_off..h_off + FFT_LEN];
                let h_im = &self.h_tail_r_im[h_off..h_off + FFT_LEN];
                for bin in 0..FFT_LEN {
                    self.acc_re[bin] += x_re[bin] * h_re[bin] - x_im[bin] * h_im[bin];
                    self.acc_im[bin] += x_re[bin] * h_im[bin] + x_im[bin] * h_re[bin];
                }
            }
            tables.ifft_in_place(&mut self.acc_re, &mut self.acc_im);
            for r in 0..PART_LEN {
                self.tail_out_r[r] = flush_denormal(self.acc_re[PART_LEN + r]);
            }
        }
    }
}

/// Shared Stereo Zero-Allocation 3D Vibro-Acoustic Body Convolver with click-free A/B preset crossfade.
pub struct BodyConvolver {
    sample_rate: f32,
    tables: Box<Radix2Tables128>,
    slots: [ConvolverSlot; 2],
    active_slot: usize,
    loaded_sig: u64,
    loaded_sr_bits: u32,
    enabled: bool,

    // Smooth crossfade progress (`1.0` = steady on `active_slot`, `< 1.0` = crossfading `1 - fade` old + `fade` new)
    xfade_pos: f32,
    xfade_inc: f32,

    // Pre-allocated internal resampling scratch buffers (zero heap allocs in `set_ir` / `initialize`!)
    resample_scratch: Vec<f32>,
    resample_scratch_r: Vec<f32>,
}

impl Default for BodyConvolver {
    fn default() -> Self {
        Self::new()
    }
}

impl BodyConvolver {
    pub fn new() -> Self {
        let sr = 48_000.0;
        Self {
            sample_rate: sr,
            tables: Box::new(Radix2Tables128::new()),
            slots: [ConvolverSlot::new(), ConvolverSlot::new()],
            active_slot: 0,
            loaded_sig: 0,
            loaded_sr_bits: sr.to_bits(),
            enabled: false,
            xfade_pos: 1.0,
            xfade_inc: 1.0 / (0.012 * sr),
            resample_scratch: vec![0.0; MAX_INTERNAL_TAPS],
            resample_scratch_r: vec![0.0; MAX_INTERNAL_TAPS],
        }
    }

    pub fn initialize(&mut self, sample_rate: f32) {
        let sr = sample_rate.clamp(8_000.0, 192_000.0);
        self.sample_rate = sr;
        self.xfade_inc = 1.0 / (0.012 * sr).max(16.0);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.slots[0].clear_state();
        self.slots[1].clear_state();
        self.xfade_pos = 1.0;
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled && self.slots[self.active_slot].active
    }

    /// Loads or hot-swaps a `BodyIrPatch` at `host_sample_rate` with ZERO heap allocations!
    /// Automatically resamples in-place (with `src_sr / dst_sr` LTI gain preservation) if
    /// `ir.sample_rate` differs from `host_sample_rate`, and crossfades smoothly if the
    /// previous convolver slot had active acoustic energy.
    pub fn set_ir(&mut self, ir: &BodyIrPatch, host_sample_rate: f32) {
        let sr = host_sample_rate.clamp(8_000.0, 192_000.0);
        self.sample_rate = sr;
        self.xfade_inc = 1.0 / (0.012 * sr).max(16.0);

        if !ir.enabled || ir.len == 0 {
            if self.enabled && self.slots[self.active_slot].has_energy {
                let next_slot = 1 - self.active_slot;
                self.slots[next_slot].disable();
                self.active_slot = next_slot;
                self.xfade_pos = 0.0;
            } else {
                self.slots[0].disable();
                self.slots[1].disable();
                self.xfade_pos = 1.0;
            }
            self.enabled = false;
            self.loaded_sig = 0;
            self.loaded_sr_bits = sr.to_bits();
            return;
        }

        // Skip redundant reload if exact same IR signature & sample rate is already active
        if self.enabled
            && self.loaded_sig == ir.signature_hash
            && self.loaded_sr_bits == sr.to_bits()
            && self.slots[self.active_slot].active
        {
            return;
        }

        let src_len = ir.len.min(ir.samples.len()).min(MAX_BODY_IR_TAPS);
        let src_sr = ir.sample_rate.clamp(8_000.0, 192_000.0);
        let src = &ir.samples[..src_len];
        let src_r = ir.samples_r.as_deref();

        let target_slot = if self.enabled && self.slots[self.active_slot].has_energy {
            1 - self.active_slot
        } else {
            self.active_slot
        };

        if (src_sr - sr).abs() < 1.0 {
            self.slots[target_slot].load_taps(src, src_r, &self.tables);
        } else {
            let out_len = ((src_len as f32 * sr / src_sr).round() as usize)
                .clamp(16, MAX_INTERNAL_TAPS);
            let ratio = src_sr / sr;
            let amp_scale = ratio;
            let max_idx = src_len - 1;
            for (i, dst) in self.resample_scratch.iter_mut().take(out_len).enumerate() {
                let src_pos = (i as f32) * ratio;
                let i0 = (src_pos.floor() as usize).min(max_idx);
                let i1 = (i0 + 1).min(max_idx);
                let frac = src_pos - (i0 as f32);
                *dst = (src[i0] + (src[i1] - src[i0]) * frac) * amp_scale;
            }
            let r_resampled = if let Some(sr_slice) = src_r.filter(|s| !s.is_empty()) {
                let r_max = sr_slice.len() - 1;
                for (i, dst) in self.resample_scratch_r.iter_mut().take(out_len).enumerate() {
                    let src_pos = (i as f32) * ratio;
                    let i0 = (src_pos.floor() as usize).min(r_max);
                    let i1 = (i0 + 1).min(r_max);
                    let frac = src_pos - (i0 as f32);
                    *dst = (sr_slice[i0] + (sr_slice[i1] - sr_slice[i0]) * frac) * amp_scale;
                }
                Some(&self.resample_scratch_r[..out_len])
            } else {
                None
            };
            self.slots[target_slot].load_taps(
                &self.resample_scratch[..out_len],
                r_resampled,
                &self.tables,
            );
        }

        if target_slot != self.active_slot {
            self.active_slot = target_slot;
            self.xfade_pos = 0.0;
        } else {
            self.xfade_pos = 1.0;
        }
        self.enabled = true;
        self.loaded_sig = ir.signature_hash;
        self.loaded_sr_bits = sr.to_bits();
    }

    /// Processes a single stereo sample through the 3D body FIR (zero latency, zero heap allocations).
    #[inline]
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        if self.xfade_pos >= 1.0 {
            if !self.enabled {
                return (0.0, 0.0);
            }
            return self.slots[self.active_slot].process_sample(in_l, in_r, &self.tables);
        }

        let fade = self.xfade_pos;
        let next_fade = (fade + self.xfade_inc).min(1.0);
        self.xfade_pos = next_fade;

        let cur_idx = self.active_slot;
        let old_idx = 1 - cur_idx;

        let (new_l, new_r) = if self.enabled {
            self.slots[cur_idx].process_sample(in_l, in_r, &self.tables)
        } else {
            (0.0, 0.0)
        };
        // Feed live `(in_l, in_r)` into retiring slot during the 12 ms crossfade so `fade = 0` is C0/C1 continuous!
        let (old_l, old_r) = self.slots[old_idx].process_sample(in_l, in_r, &self.tables);
        if next_fade >= 1.0 {
            self.slots[old_idx].disable();
        }

        // Smooth cosine equal-amplitude crossfade (`0.5 * (1 - cos(π * fade))`)
        let w_new = 0.5 * (1.0 - (std::f32::consts::PI * fade).cos());
        let w_old = 1.0 - w_new;
        (
            flush_denormal(old_l * w_old + new_l * w_new),
            flush_denormal(old_r * w_old + new_r * w_new),
        )
    }

    /// Convenience block processor (`in_l/in_r` -> `out_l/out_r`) with zero heap allocations.
    pub fn process_block(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        for i in 0..n {
            let (yl, yr) = self.process_stereo(in_l[i], in_r[i]);
            out_l[i] = yl;
            out_r[i] = yr;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolver_unit_impulse_reproduces_exact_4096_tap_ir_in_stereo() {
        let mut ir_samples = [0.0_f32; 4096];
        for (i, s) in ir_samples.iter_mut().enumerate() {
            let t = i as f32 / 48_000.0;
            // Multi-mode damped 3D body IR (98 Hz Helmholtz + 192 Hz spruce plate + 2150 Hz bridge hill)
            *s = (-t / 0.022).exp()
                * (0.55 * (TAU * 98.0 * t).sin()
                    + 0.30 * (TAU * 192.0 * t + 0.4).cos()
                    + 0.15 * (TAU * 2150.0 * t).sin());
        }
        let patch = BodyIrPatch::from_slice(&ir_samples, 48_000.0, 1.22, 0xCAFE_BABE);
        assert!(patch.enabled);
        assert_eq!(patch.len, 4096);

        let mut conv = BodyConvolver::new();
        conv.initialize(48_000.0);
        conv.set_ir(&patch, 48_000.0);

        // Feed unit delta on L (`1.0`) and scaled inverted delta on R (`-0.65`) across irregular sub-block sizes!
        let total = 4200;
        let mut in_l = vec![0.0_f32; total];
        let mut in_r = vec![0.0_f32; total];
        in_l[0] = 1.0;
        in_r[0] = -0.65;

        let mut out_l = vec![0.0_f32; total];
        let mut out_r = vec![0.0_f32; total];

        let chunk_sizes = [1_usize, 17, 64, 3, 128, 47, 256, 63];
        let mut offset = 0_usize;
        let mut c_idx = 0_usize;
        while offset < total {
            let step = chunk_sizes[c_idx % chunk_sizes.len()].min(total - offset);
            conv.process_block(
                &in_l[offset..offset + step],
                &in_r[offset..offset + step],
                &mut out_l[offset..offset + step],
                &mut out_r[offset..offset + step],
            );
            offset += step;
            c_idx += 1;
        }

        let mut max_err_l = 0.0_f32;
        let mut max_err_r = 0.0_f32;
        for i in 0..4096 {
            let err_l = (out_l[i] - ir_samples[i]).abs();
            let err_r = (out_r[i] - (-0.65 * ir_samples[i])).abs();
            max_err_l = max_err_l.max(err_l);
            max_err_r = max_err_r.max(err_r);
        }
        assert!(
            max_err_l < 2.0e-6 && max_err_r < 2.0e-6,
            "convolve(delta, ir) mismatch: max_err_l={max_err_l}, max_err_r={max_err_r}"
        );

        // Samples beyond tap 4095 must be exact zero!
        for i in 4096..total {
            assert!(
                out_l[i].abs() < 1.0e-6 && out_r[i].abs() < 1.0e-6,
                "Trailing sample {i} non-zero: ({}, {})",
                out_l[i],
                out_r[i]
            );
        }
    }

    #[test]
    fn convolver_resamples_across_44k1_48k_96k_and_crossfades_without_clicks() {
        // Realistic L2-normalized 3D soundbox IRs matching `simulate3DVibroAcousticIR` (`solidAcoustics3D.ts` line 2350)
        let mut ir_a_48k = [0.0_f32; 2048];
        let mut ir_b_48k = [0.0_f32; 2048];
        let mut sum_sq_a = 0.0_f32;
        let mut sum_sq_b = 0.0_f32;
        for i in 0..2048 {
            let t = i as f32 / 48_000.0;
            let sa = (-t / 0.018).exp() * (TAU * 220.0 * t).sin();
            let sb = (-t / 0.014).exp() * (TAU * 370.0 * t + 0.5).cos();
            ir_a_48k[i] = sa;
            ir_b_48k[i] = sb;
            sum_sq_a += sa * sa;
            sum_sq_b += sb * sb;
        }
        let norm_a = 0.25 / sum_sq_a.sqrt();
        let norm_b = 0.25 / sum_sq_b.sqrt();
        for i in 0..2048 {
            ir_a_48k[i] *= norm_a;
            ir_b_48k[i] *= norm_b;
        }
        let patch_a = BodyIrPatch::from_slice(&ir_a_48k, 48_000.0, 1.0, 101);
        let patch_b = BodyIrPatch::from_slice(&ir_b_48k, 48_000.0, 1.0, 202);

        for &sr in &[44_100.0_f32, 48_000.0, 96_000.0] {
            let mut conv = BodyConvolver::new();
            conv.initialize(sr);
            conv.set_ir(&patch_a, sr);

            // Drive continuous 220 Hz sine and hot-swap to distinct IR B mid-stream
            let mut prev_l = 0.0_f32;
            let mut max_step = 0.0_f32;
            let mut steady_rms = 0.0_f32;
            let n_frames = (0.08 * sr) as usize;
            for n in 0..n_frames {
                if n == n_frames / 2 {
                    conv.set_ir(&patch_b, sr);
                }
                let x = 0.25 * (TAU * 220.0 * (n as f32) / sr).sin();
                let (yl, yr) = conv.process_stereo(x, x);
                assert!(yl.is_finite() && yr.is_finite());
                if n > 8 {
                    max_step = max_step.max((yl - prev_l).abs());
                }
                if n > n_frames / 4 && n < n_frames / 2 {
                    steady_rms += yl * yl;
                }
                prev_l = yl;
            }
            steady_rms = (steady_rms / (n_frames / 4) as f32).sqrt();
            assert!(steady_rms > 0.02, "Expected resonant output at sr={sr}, got {steady_rms}");
            assert!(max_step < 0.15, "Hot-swap produced click at sr={sr}: max_step={max_step}");
        }
    }
}
