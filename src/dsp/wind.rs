// ---------------------------------------------------------------------------
// 1D Conical TMM Wind Bore, Nonlinear Reed/Lip/Jet & Flap-Valve Voice (`vst/src/dsp/wind.rs`)
// ---------------------------------------------------------------------------
//
// Direct sample-accurate port of `mesh/src/utils/windAcoustics.ts`
// (`solveConicalBoreTMM`, `solvePlayableWindVoice`) and the `NativeWindV18`
// synthesis graph in `mesh/src/utils/modalAudioWorklet.ts`:
//
//   1. Exact 1D Conical Transfer-Matrix (Caussé et al. 1984) input-impedance
//      solver `Z_in(f)` with Kirchhoff thermo-viscous boundary losses,
//      Levine–Schwinger unflanged bell radiation (+ mute baffle reactance), and
//      Keefe complex tonehole shunt admittances (`solve_conical_bore_tmm`).
//   2. Physical harmonic spectrum solver `H_1..H_28` weighted by `Z_in(n * f_0)`,
//      bell high-pass radiation, exciter falloff (`reed` / `brass_lip` /
//      `flute_jet`), mute nasal formant tilt, and side-breach damping.
//   3. Fletcher / Cullen sub-resonant autonomous flap-valve regime
//      (`autonomous_flap = ((0.68 * f_bore1 - emb_hz) / (0.32 * f_bore1)).clamp(0, 1)`):
//      - 26 Rosenberg asymmetric mucosal sawtooth-pulse harmonics (`1 / n^0.50`,
//        `rosen_phase = -1.12 + 0.085 * n` blended by `phase_coherence` with
//        `disp_phase = 0.35 * n`), strictly gated below `0.48 * sample_rate`!
//      - Dynamic vowel formant (`320..1280 Hz`, `Q = 4.8..7.0`, `+11.5..14.5 dB`)
//        swept at audio rate by an FM-cross-modulated triangle `squelch_osc`
//        (`squelch_rate_hz`, `squelch_sweep_hz`), lip `flutter_hz` / `flutter_frac`,
//        and synchronized per-cycle `puff_gate_depth` pulse rectifier noise gating!
//   4. Nonlinear `tanh(1.35 * x) / tanh(1.35)` soft-saturation waveshaper,
//      body peaking formant + dual-stage 24 dB/oct bell radiation lowpass with
//      Risset attack-bloom & release-tuck, turbulent vortex noise, and optional
//      shared 3D Vibro-Acoustic `BodyConvolver` send (`dry = 0.82, wet = 0.55`).
// ---------------------------------------------------------------------------

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use super::biquad::{flush_denormal, Biquad, OnePoleSmoother};

pub const SPEED_OF_SOUND_WARM_AIR: f32 = 349.0; // m/s at ~28 °C breath temperature
pub const AIR_DENSITY: f32 = 1.18; // kg/m³
pub const MAX_IMPEDANCE_BINS: usize = 600;
pub const MAX_WIND_HARMONICS: usize = 28;
pub const NUM_WIND_HARMONICS: usize = MAX_WIND_HARMONICS;
pub const MAX_REFLECTION_IR_TAPS: usize = 1024;
const SHOCK_BUF_LEN: usize = 512;
const SHOCK_BUF_MASK: usize = SHOCK_BUF_LEN - 1;
const SHOCK_D0: usize = 128;
const REFL_HIST_LEN: usize = 2048;
const REFL_HIST_MASK: usize = REFL_HIST_LEN - 1;
const JET_BUF_LEN: usize = 64;
const JET_BUF_MASK: usize = JET_BUF_LEN - 1;
const INV_TANH_1_35: f32 = 1.143_168_9; // 1.0 / tanh(1.35)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindBoreMode {
    /// 1D Conical Transfer-Matrix (TMM) impedance bore model.
    Tmm,
    /// Causal 3D cavity Reflection-Function FIR waveguide (Ocarinas & non-tubular Helmholtz cavities).
    Reflection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindExciter {
    Reed,     // Clarinet / Saxophone single or double reed (`reed` / `clarinet_reed` / `sax_reed`)
    BrassLip, // Lip-reed brass & compliant elastomer flap-valves (`brass_lip`)
    FluteJet, // Air-jet open-open flute/recorder (`flute_jet`)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoreShape {
    Cylindrical,
    Conical,
    FlaredHorn,
}

#[derive(Clone, Copy, Debug)]
pub struct ToneholeSpec {
    pub axial_fraction: f32,
    pub radius_mm: f32,
    pub open_amount: f32,
}

/// Real-time-safe, fixed-capacity wind bore patch (zero heap allocations on audio thread!).
#[derive(Clone)]
pub struct WindBorePatch {
    pub exciter: WindExciter,
    pub bore_shape: BoreShape,
    pub bell_cutoff_hz: f32,
    pub mute_factor: f32,
    pub breach_factor: f32,
    /// Native physical fundamental (Hz) of the 3D bore.
    pub reference_pitch_hz: f32,
    /// Default lip/reed natural embouchure frequency (Hz) from preset (`46 Hz` on Whoopee Flatulophone, `330 Hz` default).
    pub default_embouchure_hz: f32,
    /// If `true`, locks pitch strictly to the un-transposed physical bore modes (`solvePlayableWindVoice`
    /// overblowing / autonomous flap behavior); if `false` (default keyboard playable mode), locks concert
    /// MIDI pitch (`440 * 2^((note - 69)/12)`) while evaluating TMM bore impedance & sub-resonant flap physics!
    pub harmonic_lock_mode: bool,
    pub mode_count: usize,
    pub resonant_modes_hz: [f32; 8],
    pub mode_impedance_peaks: [f32; 8],
    pub has_impedance_grid: bool,
    pub grid_f_min: f32,
    pub grid_f_step: f32,
    pub grid_len: usize,
    pub grid_mag_norm: [f32; MAX_IMPEDANCE_BINS],
    pub default_breath_kpa: f32,
    pub pan_spread: f32,
    /// Brass nonlinear Burgers weak-shock steepening parameter `B ∈ [0.0, 1.0]` (0 for woodwinds/flutes).
    pub brassiness: f32,
    /// Bore wave propagation mode (`Tmm` for tubular winds, `Reflection` for 3D Helmholtz cavities/ocarinas).
    pub bore_mode: WindBoreMode,
    /// Labium air-jet window length in meters (default 8.4 mm for ocarina/flute).
    pub labium_length_m: f32,
    /// Optional causal reflection-function FIR `r[n]` (up to `MAX_REFLECTION_IR_TAPS` samples at native SR).
    pub reflection_ir: Option<Arc<Vec<f32>>>,
}

impl Default for WindBorePatch {
    fn default() -> Self {
        Self::default_clarinet()
    }
}

impl WindBorePatch {
    /// Default Bb/C Grenadilla Clarinet physical bore patch (solved via exact TMM!).
    pub fn default_clarinet() -> Self {
        let mut radii = [0.0074_f32; 36];
        for (k, r) in radii.iter_mut().enumerate() {
            let u = k as f32 / 35.0;
            *r = if u < 0.78 {
                0.0074
            } else {
                let v = (u - 0.78) / 0.22;
                0.0074 + 0.0206 * v.powf(2.4)
            };
        }
        Self::from_physical_geometry(
            WindExciter::Reed,
            BoreShape::Cylindrical,
            &radii,
            0.325,
            &[],
            0.0,
            0.0,
        )
    }

    /// Default 110 mm compliant rubber Whoopee Flatulophone spout (`whoopeeStomper.ts` / `08_whoopee_flatulophone.meshvst`):
    /// `f_bore1 ≈ 750 Hz`, entering Fletcher's sub-resonant autonomous relaxation-slap + Rosenberg squelch regime across C1..B4!
    pub fn default_whoopee_flatulophone() -> Self {
        let mut radii = [0.017_f32; 24];
        for (k, r) in radii.iter_mut().enumerate() {
            let u = k as f32 / 23.0;
            *r = if u < 0.78 {
                0.017
            } else {
                let v = (u - 0.78) / 0.22;
                0.017 + 0.018 * v.powf(1.8)
            };
        }
        let seam_slit = [ToneholeSpec {
            axial_fraction: 0.70,
            radius_mm: 4.5,
            open_amount: 0.45,
        }];
        let mut w = Self::from_physical_geometry(
            WindExciter::BrassLip,
            BoreShape::FlaredHorn,
            &radii,
            0.110,
            &seam_slit,
            0.0,
            0.12,
        );
        w.default_embouchure_hz = 46.0;
        w.default_breath_kpa = 2.8;
        w.brassiness = 0.0;
        w
    }

    /// Constructs a `WindBorePatch` directly from 3D cross-section radii + toneholes using
    /// the exact 1D Conical Transfer-Matrix wave solver (`solve_conical_bore_tmm`).
    pub fn from_physical_geometry(
        exciter: WindExciter,
        bore_shape: BoreShape,
        radii: &[f32],
        total_bore_length_m: f32,
        toneholes: &[ToneholeSpec],
        mute_factor: f32,
        breach_factor: f32,
    ) -> Self {
        let tmm = solve_conical_bore_tmm(
            radii,
            total_bore_length_m,
            toneholes,
            exciter == WindExciter::FluteJet,
            mute_factor,
        );

        let r_bell = if mute_factor > 0.05 && radii.len() >= 5 {
            radii[radii.len() - 5..]
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min)
        } else {
            radii.last().copied().unwrap_or(0.012)
        };
        let bell_cutoff_hz = (SPEED_OF_SOUND_WARM_AIR / (2.0 * PI * r_bell.max(0.004)))
            .clamp(420.0, 12_000.0);

        let mut modes = [0.0_f32; 8];
        let mut peaks = [8.0_f32; 8];
        let mode_count = tmm.peaks_hz.len().min(8);
        modes[..mode_count].copy_from_slice(&tmm.peaks_hz[..mode_count]);
        peaks[..mode_count].copy_from_slice(&tmm.peaks_mag[..mode_count]);

        let (final_mode_count, ref_hz) = if mode_count > 0 {
            (mode_count, modes[0])
        } else {
            let acoustic_len = total_bore_length_m.max(0.06) + 0.61 * r_bell;
            let denom = if bore_shape == BoreShape::Cylindrical && exciter != WindExciter::FluteJet
            {
                4.0
            } else {
                2.0
            };
            let f1 = (SPEED_OF_SOUND_WARM_AIR / (denom * acoustic_len)).clamp(55.0, 2000.0);
            if bore_shape == BoreShape::Cylindrical && exciter != WindExciter::FluteJet {
                modes[0] = f1;
                modes[1] = 3.0 * f1;
                modes[2] = 5.0 * f1;
                (3, f1)
            } else {
                modes[0] = f1;
                modes[1] = 2.0 * f1;
                modes[2] = 3.0 * f1;
                modes[3] = 4.0 * f1;
                (4, f1)
            }
        };

        let mut grid_mag = [1.0_f32; MAX_IMPEDANCE_BINS];
        let grid_len = tmm.mag_norm.len().min(MAX_IMPEDANCE_BINS);
        grid_mag[..grid_len].copy_from_slice(&tmm.mag_norm[..grid_len]);

        let brassiness = if exciter == WindExciter::BrassLip && bore_shape == BoreShape::FlaredHorn {
            0.42
        } else if exciter == WindExciter::BrassLip {
            0.25
        } else {
            0.0
        };

        Self {
            exciter,
            bore_shape,
            bell_cutoff_hz,
            mute_factor: mute_factor.clamp(0.0, 1.0),
            breach_factor: breach_factor.clamp(0.0, 1.0),
            reference_pitch_hz: ref_hz.clamp(45.0, 3500.0),
            default_embouchure_hz: 330.0,
            harmonic_lock_mode: false,
            mode_count: final_mode_count,
            resonant_modes_hz: modes,
            mode_impedance_peaks: peaks,
            has_impedance_grid: grid_len > 0,
            grid_f_min: tmm.f_min,
            grid_f_step: tmm.f_step,
            grid_len,
            grid_mag_norm: grid_mag,
            default_breath_kpa: 2.6,
            pan_spread: 0.18,
            brassiness,
            bore_mode: WindBoreMode::Tmm,
            labium_length_m: 0.0084,
            reflection_ir: None,
        }
    }

    #[inline]
    pub fn sample_impedance_at(&self, freq_hz: f32) -> f32 {
        if !self.has_impedance_grid || self.grid_len == 0 || self.grid_f_step <= 0.0 {
            return 1.0;
        }
        let pos = (freq_hz - self.grid_f_min) / self.grid_f_step;
        if pos <= 0.0 {
            return self.grid_mag_norm[0];
        }
        let max_idx = self.grid_len - 1;
        if pos >= max_idx as f32 {
            return self.grid_mag_norm[max_idx];
        }
        let i0 = pos as usize;
        let frac = pos - (i0 as f32);
        self.grid_mag_norm[i0] * (1.0 - frac) + self.grid_mag_norm[i0 + 1] * frac
    }

    #[inline]
    fn sample_impedance_grid_or_analytical(&self, fn_bore: f32, harmonic_num: usize) -> f32 {
        let grid_max_f =
            self.grid_f_min + (self.grid_len.saturating_sub(1) as f32) * self.grid_f_step;
        if fn_bore <= grid_max_f {
            self.sample_impedance_at(fn_bore)
        } else {
            let edge = self.sample_impedance_at(grid_max_f);
            if self.bore_shape == BoreShape::Cylindrical && self.exciter == WindExciter::Reed {
                if harmonic_num % 2 == 1 {
                    edge * (grid_max_f / fn_bore).sqrt()
                } else {
                    edge * 0.15
                }
            } else {
                edge * (grid_max_f / fn_bore).powf(0.45)
            }
        }
    }
}

/// Output of the 1D Conical TMM solver (`solveConicalBoreTMM` in `windAcoustics.ts`).
pub struct TmmSolution {
    pub f_min: f32,
    pub f_step: f32,
    pub mag_norm: Vec<f32>,
    pub peaks_hz: Vec<f32>,
    pub peaks_mag: Vec<f32>,
}

/// Solves the 1D Helmholtz wave equation via 2x2 spherical-wave conical acoustic transfer
/// matrices (Caussé et al. 1984) with Kirchhoff thermo-viscous boundary losses, Levine–Schwinger
/// radiation impedance, and Keefe complex tonehole shunt admittances.
/// Called at preset load / initialization time (never on the real-time audio loop).
pub fn solve_conical_bore_tmm(
    radii: &[f32],
    total_bore_length_m: f32,
    toneholes: &[ToneholeSpec],
    is_open_input_flute: bool,
    mute_factor: f32,
) -> TmmSolution {
    let n_nodes = radii.len().max(2);
    let n_segs = n_nodes - 1;
    let seg_len = total_bore_length_m.max(0.05) / (n_segs as f32);

    let mut holes_by_seg: Vec<Vec<(f32, f32, f32)>> = vec![Vec::new(); n_segs + 1];
    for th in toneholes {
        if th.open_amount <= 0.02 {
            continue;
        }
        let exact_seg = (th.axial_fraction * (n_segs as f32)).clamp(1.0, (n_segs as f32) - 1.001);
        let s0 = exact_seg.floor() as usize;
        let w1 = exact_seg - (s0 as f32);
        let r_h = (th.radius_mm / 1000.0).max(0.0015);
        let t_eff = 0.0028 + 1.45 * r_h;
        let open0 = th.open_amount * (1.0 - w1);
        let open1 = th.open_amount * w1;
        if open0 > 0.005 && s0 >= 1 && s0 < n_segs {
            holes_by_seg[s0].push((r_h, t_eff, open0));
        }
        if open1 > 0.005 && s0 + 1 >= 1 && s0 + 1 < n_segs {
            holes_by_seg[s0 + 1].push((r_h, t_eff, open1));
        }
    }

    let get_r = |idx: usize| -> f32 {
        radii
            .get(idx.min(radii.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0.007)
    };

    let r_mouth = get_r(0).max(0.002);
    let r_mid = get_r(n_nodes / 2).max(0.003);
    let z0_mouth = (AIR_DENSITY * SPEED_OF_SOUND_WARM_AIR) / (PI * r_mouth * r_mouth);
    let z_ref = (AIR_DENSITY * SPEED_OF_SOUND_WARM_AIR) / (PI * r_mouth * r_mid);
    let r_bell = get_r(n_nodes - 1).max(0.0025);
    let z0_bell = (AIR_DENSITY * SPEED_OF_SOUND_WARM_AIR) / (PI * r_bell * r_bell);

    let f_min = 55.0_f32;
    let f_step = 4.0_f32;
    let n_freqs = 560_usize;
    let mut mag_norm = vec![0.0_f32; n_freqs];

    let mute = mute_factor.clamp(0.0, 1.0);
    let mute_mass_boost = 1.0 + 2.4 * mute;
    let mute_resist_boost = 1.0 + 3.5 * mute * mute;

    for (m, out_mag) in mag_norm.iter_mut().enumerate() {
        let f = f_min + (m as f32) * f_step;
        let omega = TAU * f;
        let k = omega / SPEED_OF_SOUND_WARM_AIR;

        let ka = k * r_bell;
        let mut p_re = z0_bell * 0.25 * ka * ka * mute_resist_boost;
        let mut p_im = z0_bell * 0.6133 * ka * mute_mass_boost;
        let mut u_re = 1.0_f32;
        let mut u_im = 0.0_f32;

        for s in (0..n_segs).rev() {
            let r0 = get_r(s).max(0.0018);
            let r1 = get_r(s + 1).max(0.0018);
            let r_mean = 0.5 * (r0 + r1);

            let alpha = (1.05e-5 * f.sqrt()) / r_mean;
            let k_l = k * seg_len;
            let a_l = alpha * seg_len;
            let (sin_kl, cos_kl) = k_l.sin_cos();
            let cosh_al = a_l.cosh();
            let sinh_al = a_l.sinh();

            let s_re = sin_kl * cosh_al;
            let s_im = -cos_kl * sinh_al;
            let c_re = cos_kl * cosh_al;
            let c_im = sin_kl * sinh_al;

            let zc01 = (AIR_DENSITY * SPEED_OF_SOUND_WARM_AIR) / (PI * r0 * r1);

            let (a_re, a_im, b_re, b_im, cc_re, cc_im, d_re, d_im) = if (r1 - r0).abs() < 1.0e-5 {
                (
                    c_re,
                    c_im,
                    -zc01 * s_im,
                    zc01 * s_re,
                    -s_im / zc01,
                    s_re / zc01,
                    c_re,
                    c_im,
                )
            } else {
                let dr = r1 - r0;
                let x0 = (r0 * seg_len) / dr;
                let x1 = x0 + seg_len;
                let inv_kx0 = 1.0 / (k * x0);
                let inv_kx1 = 1.0 / (k * x1);
                let inv_k2x01 = inv_kx0 * inv_kx1;

                let a_re = (x1 / x0) * c_re - inv_kx0 * s_re;
                let a_im = (x1 / x0) * c_im - inv_kx0 * s_im;
                let d_re = (x0 / x1) * c_re + inv_kx1 * s_re;
                let d_im = (x0 / x1) * c_im + inv_kx1 * s_im;
                let b_re = -zc01 * s_im;
                let b_im = zc01 * s_re;

                let k1 = 1.0 + inv_k2x01;
                let k2 = seg_len / (k * x0 * x1);
                let m_re = k1 * s_re - k2 * c_re;
                let m_im = k1 * s_im - k2 * c_im;
                let cc_re = -m_im / zc01;
                let cc_im = m_re / zc01;

                (a_re, a_im, b_re, b_im, cc_re, cc_im, d_re, d_im)
            };

            let next_p_re = a_re * p_re - a_im * p_im + (b_re * u_re - b_im * u_im);
            let next_p_im = a_re * p_im + a_im * p_re + (b_re * u_im + b_im * u_re);
            let next_u_re = cc_re * p_re - cc_im * p_im + (d_re * u_re - d_im * u_im);
            let next_u_im = cc_re * p_im + cc_im * p_re + (d_re * u_im + d_im * u_re);

            p_re = next_p_re;
            p_im = next_p_im;
            u_re = next_u_re;
            u_im = next_u_im;

            for &(r_hole_m, t_eff_m, open) in &holes_by_seg[s] {
                let z0_hole = (AIR_DENSITY * SPEED_OF_SOUND_WARM_AIR) / (PI * r_hole_m * r_hole_m);
                let kh = k * r_hole_m;
                let z_hole_re = z0_hole * (0.25 * kh * kh + 0.018 / open.max(0.15));
                let z_hole_im = z0_hole * ((k * t_eff_m) / open.max(0.08));
                let denom = z_hole_re * z_hole_re + z_hole_im * z_hole_im + 1.0e-18;
                let y_re = z_hole_re / denom;
                let y_im = -z_hole_im / denom;
                u_re += y_re * p_re - y_im * p_im;
                u_im += y_re * p_im + y_im * p_re;
            }
        }

        if is_open_input_flute {
            let km = k * r_mouth;
            p_re += (z0_mouth * 0.25 * km * km) * u_re - (z0_mouth * 0.85 * km) * u_im;
            p_im += (z0_mouth * 0.25 * km * km) * u_im + (z0_mouth * 0.85 * km) * u_re;
            let p_mag = p_re.hypot(p_im) + 1.0e-12;
            let u_mag = u_re.hypot(u_im);
            *out_mag = (u_mag * z0_mouth) / p_mag;
        } else {
            let u_mag = u_re.hypot(u_im) + 1.0e-12;
            let p_mag = p_re.hypot(p_im);
            *out_mag = p_mag / (u_mag * z_ref);
        }
    }

    let mut peaks_hz = Vec::with_capacity(7);
    let mut peaks_mag = Vec::with_capacity(7);
    for m in 2..(n_freqs - 2) {
        let y0 = mag_norm[m - 1];
        let y1 = mag_norm[m];
        let y2 = mag_norm[m + 1];
        if y1 > y0
            && y1 >= y2
            && y1 > mag_norm[m - 2] * 1.01
            && y1 > mag_norm[m + 2] * 1.01
            && y1 > 0.35
        {
            let denom = y0 - 2.0 * y1 + y2;
            let delta = if denom.abs() > 1.0e-9 {
                (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let f_peak = f_min + (m as f32 + delta) * f_step;
            let pk_val = y1 - 0.25 * (y0 - y2) * delta;
            if peaks_hz.is_empty() || f_peak - *peaks_hz.last().unwrap() > 38.0 {
                peaks_hz.push(f_peak);
                peaks_mag.push(pk_val);
            } else if pk_val > *peaks_mag.last().unwrap() {
                *peaks_hz.last_mut().unwrap() = f_peak;
                *peaks_mag.last_mut().unwrap() = pk_val;
            }
            if peaks_hz.len() >= 7 {
                break;
            }
        }
    }

    TmmSolution {
        f_min,
        f_step,
        mag_norm,
        peaks_hz,
        peaks_mag,
    }
}

/// Real-time-safe solved parameters for a playing wind voice (`SolvedPlayableWindVoice` in `windAcoustics.ts`).
#[derive(Clone, Copy, Debug)]
pub struct SolvedWindVoiceParams {
    pub active: bool,
    pub pitch_hz: f32,
    pub amplitude: f32,
    pub drive: f32,
    pub formant_hz: f32,
    pub formant_gain_db: f32,
    pub formant_q: f32,
    pub bell_lowpass_hz: f32,
    pub bell_q: f32,
    pub noise_gain: f32,
    pub phase_coherence: f32,
    pub puff_gate_depth: f32,
    pub flutter_hz: Option<f32>,
    pub flutter_frac: Option<f32>,
    pub squelch_rate_hz: f32,
    pub squelch_sweep_hz: f32,
    pub active_harmonics: usize,
    pub harmonic_weights: [f32; MAX_WIND_HARMONICS],
}

impl SolvedWindVoiceParams {
    fn inactive(pitch_hz: f32) -> Self {
        let mut hw = [0.0_f32; MAX_WIND_HARMONICS];
        hw[0] = 1.0;
        hw[1] = 0.30;
        hw[2] = 0.15;
        hw[3] = 0.05;
        Self {
            active: false,
            pitch_hz,
            amplitude: 0.0,
            drive: 0.35,
            formant_hz: 850.0,
            formant_gain_db: 3.0,
            formant_q: 1.2,
            bell_lowpass_hz: 900.0,
            bell_q: 0.8,
            noise_gain: 0.0,
            phase_coherence: 0.0,
            puff_gate_depth: 0.0,
            flutter_hz: None,
            flutter_frac: None,
            squelch_rate_hz: 12.0,
            squelch_sweep_hz: 0.0,
            active_harmonics: 10,
            harmonic_weights: hw,
        }
    }
}

/// Pure zero-allocation port of `solvePlayableWindVoice` (`windAcoustics.ts` lines 1450–1665):
/// - Supports up to `28` harmonics (`26` Rosenberg saw-pulse harmonics in the Fletcher sub-resonant
///   `autonomous_flap > 0.2` regime, `10` TMM impedance-weighted harmonics on entrained bores).
/// - In keyboard concert mode (`!bore.harmonic_lock_mode`), locks fundamental `pitch_hz` strictly to
///   the played MIDI note `target_midi_hz` so both normal horns AND `Whoopee Flatulophone` play
///   exact concert-pitched melodies across the keyboard!
pub fn solve_playable_wind_voice(
    bore: &WindBorePatch,
    breath_kpa: f32,
    target_midi_hz: f32,
    embouchure_offset: f32, // [-1.0 .. +1.0] macro brightness/embouchure offset
    bell_cutoff_scale: f32, // [0.25 .. 2.5] macro bell/damping multiplier
) -> SolvedWindVoiceParams {
    let mute = bore.mute_factor.clamp(0.0, 1.0);
    let breach = bore.breach_factor.clamp(0.0, 1.0);
    let threshold_kpa = 0.22 + 0.18 * breach;

    if !breath_kpa.is_finite() || breath_kpa <= threshold_kpa || bore.mode_count == 0 {
        return SolvedWindVoiceParams::inactive(target_midi_hz.clamp(16.0, 12_000.0));
    }

    let b_norm = ((breath_kpa - threshold_kpa) / 3.8 + 0.22 * embouchure_offset).clamp(0.02, 1.45);
    let emb_hz = (target_midi_hz * 2.0_f32.powf(0.35 * embouchure_offset)).clamp(16.0, 8000.0);

    let f_bore1 = bore.resonant_modes_hz[0].max(55.0);
    // Fletcher / Cullen aero-elastic sub-resonant flap-valve transition (`windAcoustics.ts` line 1483):
    // Only engage autonomous Rosenberg flap-valve squelch on actual sub-resonant flap-valve presets
    // (where the preset's own natural `default_embouchure_hz < 0.68 * f_bore1`, e.g. Whoopee Flatulophone),
    // NOT when playing low/pedal notes on a normal brass cornet/horn!
    let is_flap_valve_preset = bore.default_embouchure_hz < 0.68 * f_bore1;
    let autonomous_flap = if bore.exciter == WindExciter::BrassLip && is_flap_valve_preset {
        ((0.68 * f_bore1 - emb_hz) / (0.32 * f_bore1).max(10.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut mode_idx = 0usize;
    let pitch_hz: f32;
    let z_eval_base_hz: f32;

    if bore.harmonic_lock_mode {
        let modes = &bore.resonant_modes_hz[..bore.mode_count];
        match bore.exciter {
            WindExciter::BrassLip => {
                let mut best_score = f32::NEG_INFINITY;
                for (i, &m_hz) in modes.iter().enumerate() {
                    let dist_oct = (m_hz / emb_hz).log2().abs();
                    let pk = bore.mode_impedance_peaks[i].max(1.2);
                    let score = -dist_oct * 4.5 + 0.18 * pk.log2();
                    if score > best_score {
                        best_score = score;
                        mode_idx = i;
                    }
                }
                let base_mode_hz = modes[mode_idx];
                let pull_oct = (0.08 * (emb_hz / base_mode_hz).log2()).clamp(-0.013, 0.013);
                let entrained_hz = base_mode_hz * 2.0_f32.powf(pull_oct);
                pitch_hz = ((1.0 - autonomous_flap) * entrained_hz + autonomous_flap * emb_hz)
                    .clamp(16.0, 3500.0);
            }
            WindExciter::FluteJet => {
                let jet_target = emb_hz * (0.82 + 0.32 * b_norm);
                if modes.len() > 2 && jet_target > modes[1] * 1.38 {
                    mode_idx = 2;
                } else if modes.len() > 1 && jet_target > modes[0] * 1.55 {
                    mode_idx = 1;
                }
                pitch_hz = modes[mode_idx].clamp(45.0, 3500.0);
            }
            WindExciter::Reed => {
                if modes.len() > 1 && emb_hz > modes[0] * 2.35 {
                    mode_idx = 1;
                }
                pitch_hz = modes[mode_idx].clamp(45.0, 3500.0);
            }
        }
        z_eval_base_hz = pitch_hz;
    } else {
        // Concert MIDI keyboard mode: lock oscillator fundamental strictly to `target_midi_hz`!
        pitch_hz = target_midi_hz.clamp(16.0, 12_500.0);
        z_eval_base_hz = bore.reference_pitch_hz.max(55.0);
    }

    let bell_cut =
        (bore.bell_cutoff_hz * bell_cutoff_scale.clamp(0.25, 3.0)).clamp(380.0, 12_000.0);

    let z_fund = if bore.has_impedance_grid {
        let probe_hz = if autonomous_flap > 0.2 {
            pitch_hz
        } else {
            z_eval_base_hz
        };
        bore.sample_impedance_at(probe_hz).max(1.5)
    } else {
        bore.mode_impedance_peaks[mode_idx].max(1.5)
    };

    let horn_q_health =
        ((1.0 + z_fund).log10() / 1.15).clamp(0.35, 1.15) * (1.0 - 0.24 * breach);
    let q_health =
        (1.0 - autonomous_flap) * horn_q_health + autonomous_flap * (0.98 - 0.10 * breach);
    let spout_formant_hz = (f_bore1 * 0.78).clamp(420.0, 1350.0);

    let n_max_harm = if autonomous_flap > 0.2 { 26 } else { 10 };
    let mut harmonic_weights = [0.0_f32; MAX_WIND_HARMONICS];
    let mut max_w = 1.0e-6_f32;

    for (n_idx, hw_out) in harmonic_weights.iter_mut().take(n_max_harm).enumerate() {
        let n_num = n_idx + 1;
        let n = n_num as f32;
        let fn_actual = n * pitch_hz;

        let w = if autonomous_flap > 0.2 {
            // Rosenberg asymmetric mucosal relaxation sawtooth-pulse (`windAcoustics.ts` lines 1537-1546)
            let saw_pulse = n.powf(-0.50) * (-0.0028 * (n - 1.0) * (n - 1.0)).exp();
            let df =
                (fn_actual - spout_formant_hz) / (spout_formant_hz * (0.48 + 0.25 * breach));
            let formant_boost = 1.0 + 1.6 * (-0.5 * df * df).exp();
            let zn = if bore.has_impedance_grid {
                bore.sample_impedance_at(fn_actual.min(2290.0))
            } else {
                2.5
            };
            let tmm_shape = 0.72 + 0.28 * (zn / 3.0).min(1.5);
            let mute_tilt = if mute > 0.02 {
                if n_num <= 2 {
                    1.0 - 0.55 * mute
                } else {
                    1.0 + 0.9 * mute * (-0.03 * (n - 7.0) * (n - 7.0)).exp()
                }
            } else {
                1.0
            };
            (saw_pulse * formant_boost * tmm_shape * mute_tilt).max(0.003)
        } else {
            let fn_bore = n * z_eval_base_hz;
            let z_coop = if bore.has_impedance_grid {
                let zn = bore.sample_impedance_grid_or_analytical(fn_bore, n_num);
                (zn / z_fund.max(2.0)).min(1.45)
            } else if bore.bore_shape == BoreShape::Cylindrical && bore.exciter == WindExciter::Reed
            {
                if n_num % 2 == 1 {
                    1.0 / n.sqrt()
                } else {
                    0.06
                }
            } else {
                1.0 / n.powf(0.45)
            };

            let exciter_falloff = match bore.exciter {
                WindExciter::FluteJet => n.powf(-1.85),
                WindExciter::BrassLip => {
                    let denom = (0.55 + 0.65 * b_norm).max(0.45);
                    (-0.085 * (n - 1.0) * (n - 1.0) / denom).exp()
                }
                WindExciter::Reed => n.powf(-1.05),
            };

            let rad_hp = fn_actual / fn_actual.hypot(bell_cut * (0.48 - 0.15 * breach));
            let mute_tilt = if mute > 0.02 {
                if n_idx == 0 {
                    1.0 - 0.52 * mute
                } else {
                    1.0 + mute * 1.15 * (-0.18 * (n - 3.5) * (n - 3.5)).exp()
                }
            } else {
                1.0
            };

            if n_idx == 0 {
                mute_tilt.max(0.25)
            } else {
                exciter_falloff * (0.16 + 0.95 * z_coop) * (0.55 + 0.65 * rad_hp) * mute_tilt
            }
            .max(0.001)
        };

        *hw_out = w;
        if w > max_w {
            max_w = w;
        }
    }

    for w in &mut harmonic_weights[..n_max_harm] {
        *w /= max_w;
    }

    let raw_blow_amp = 0.24 * (b_norm * 1.35).tanh();
    let amp = raw_blow_amp * q_health * (1.0 - 0.20 * mute);

    match bore.exciter {
        WindExciter::BrassLip => {
            if autonomous_flap > 0.2 {
                // Autonomous compliant slap-valve + wet resonant vowel-formant squelch (`windAcoustics.ts` lines 1588-1615)
                let dynamic_vowel_hz = (spout_formant_hz * (0.55 + 0.58 * b_norm)
                    + pitch_hz * 1.1)
                    .clamp(320.0, 1280.0);
                let formant_hz =
                    dynamic_vowel_hz * (1.0 - 0.35 * mute) + 1650.0 * (0.35 * mute);
                let squelch_cutoff_hz = (formant_hz
                    * (1.05 + 0.45 * b_norm + 0.25 * breach)
                    * bell_cutoff_scale.clamp(0.4, 2.2))
                .clamp(380.0, 3600.0);

                SolvedWindVoiceParams {
                    active: true,
                    pitch_hz,
                    amplitude: (raw_blow_amp * 1.65).min(0.42) * (1.0 - 0.15 * mute),
                    drive: (1.25 + 0.75 * b_norm).clamp(0.4, 2.4),
                    formant_hz,
                    formant_gain_db: 11.5 + 3.0 * mute,
                    formant_q: 4.8 + 2.2 * mute,
                    bell_lowpass_hz: squelch_cutoff_hz,
                    bell_q: 3.6 + 1.4 * mute,
                    noise_gain: raw_blow_amp * (0.004 + 0.018 * breach),
                    phase_coherence: autonomous_flap,
                    puff_gate_depth: raw_blow_amp
                        * (0.022 + 0.035 * breach)
                        * autonomous_flap,
                    flutter_hz: Some(13.5 + 10.5 * b_norm),
                    flutter_frac: Some(0.11 * autonomous_flap * (0.55 + 0.65 * b_norm)),
                    squelch_rate_hz: 9.5 + 14.0 * b_norm,
                    squelch_sweep_hz: (220.0 + 340.0 * b_norm) * autonomous_flap,
                    active_harmonics: n_max_harm,
                    harmonic_weights,
                }
            } else {
                let base_formant = (520.0 + pitch_hz * 1.35).clamp(720.0, 1680.0);
                let formant_hz =
                    base_formant * (1.0 - mute) + (base_formant * 1.85).min(2450.0) * mute;
                let raw_bell_lp = (bell_cut * (1.9 + 0.6 * mute + 0.4 * breach))
                    .min(pitch_hz * (1.75 + 2.8 * b_norm));
                let bell_lp = raw_bell_lp.max(pitch_hz * 1.35).clamp(620.0, 14_000.0);
                SolvedWindVoiceParams {
                    active: true,
                    pitch_hz,
                    amplitude: amp * 1.08,
                    drive: (0.54 + 0.34 * b_norm * q_health).clamp(0.2, 1.35),
                    formant_hz,
                    formant_gain_db: 5.0 + 4.5 * mute - 1.5 * breach,
                    formant_q: 1.2 + 2.2 * mute,
                    bell_lowpass_hz: bell_lp,
                    bell_q: 1.05 + 1.1 * mute,
                    noise_gain: raw_blow_amp * (0.016 + 0.16 * breach + 0.04 * mute),
                    phase_coherence: 0.0,
                    puff_gate_depth: 0.0,
                    flutter_hz: None,
                    flutter_frac: None,
                    squelch_rate_hz: 12.0,
                    squelch_sweep_hz: 0.0,
                    active_harmonics: n_max_harm,
                    harmonic_weights,
                }
            }
        }
        WindExciter::FluteJet => {
            let formant_hz = (pitch_hz * 1.5).clamp(360.0, 1800.0);
            let bell_lp = (pitch_hz * (2.1 + 2.2 * b_norm) * bell_cutoff_scale.clamp(0.4, 2.2))
                .max(pitch_hz * 1.35)
                .clamp(520.0, 14_000.0);
            SolvedWindVoiceParams {
                active: true,
                pitch_hz,
                amplitude: amp * 0.92,
                drive: (0.38 + 0.22 * b_norm).clamp(0.15, 1.1),
                formant_hz,
                formant_gain_db: 2.0,
                formant_q: 0.95,
                bell_lowpass_hz: bell_lp,
                bell_q: 0.72,
                noise_gain: amp * (0.11 + 0.10 * breach),
                phase_coherence: 0.0,
                puff_gate_depth: 0.0,
                flutter_hz: None,
                flutter_frac: None,
                squelch_rate_hz: 12.0,
                squelch_sweep_hz: 0.0,
                active_harmonics: n_max_harm,
                harmonic_weights,
            }
        }
        WindExciter::Reed => {
            let mult = if bore.bore_shape == BoreShape::Cylindrical {
                3.0
            } else {
                2.2
            };
            let base_formant = (pitch_hz * mult).clamp(480.0, 1850.0);
            let raw_bell_lp =
                (bell_cut * (1.35 + 0.45 * breach)).min(pitch_hz * (2.5 + 2.9 * b_norm));
            let bell_lp = raw_bell_lp.max(pitch_hz * 1.35).clamp(620.0, 14_000.0);
            SolvedWindVoiceParams {
                active: true,
                pitch_hz,
                amplitude: amp * 0.96,
                drive: (0.50 + 0.32 * b_norm * q_health).clamp(0.2, 1.3),
                formant_hz: base_formant * (1.0 + 0.45 * mute),
                formant_gain_db: 3.6 + 3.5 * mute,
                formant_q: 1.3 + 1.6 * mute,
                bell_lowpass_hz: bell_lp,
                bell_q: 0.88 + 0.8 * mute,
                noise_gain: amp * (0.030 + 0.12 * breach),
                phase_coherence: 0.0,
                puff_gate_depth: 0.0,
                flutter_hz: None,
                flutter_frac: None,
                squelch_rate_hz: 12.0,
                squelch_sweep_hz: 0.0,
                active_harmonics: n_max_harm,
                harmonic_weights,
            }
        }
    }
}

/// Real-time sample-accurate wind & flap-valve voice slot (zero heap allocations!).
pub struct WindVoice {
    pub active: bool,
    pub releasing: bool,
    pub sustained_by_pedal: bool,
    pub note: u8,
    pub velocity: f32,
    pub age_samples: u64,

    voice_index: usize,
    sample_rate: f32,
    phase: f32,
    vib_phase: f32,
    vib_drift_phase: f32,
    vib_rate_hz: f32,
    user_vib_rate_hz: f32,
    sustained_samples: u64,
    exciter: WindExciter,
    is_flutter: bool,
    squelch_phase: f32,
    squelch_rate_hz: f32,
    rng_state: u32,
    pink_lp: f32,
    prev_osc_sample: f32,

    // Smoothed physical synthesis parameters (`NativeWindV18` graph)
    freq_smoother: OnePoleSmoother,
    amp_smoother: OnePoleSmoother,
    drive_smoother: OnePoleSmoother,
    bell_lp_smoother: OnePoleSmoother,
    noise_gain_smoother: OnePoleSmoother,
    vib_depth_smoother: OnePoleSmoother,
    vib_macro_smoother: OnePoleSmoother,
    coh_smoother: OnePoleSmoother,
    puff_depth_smoother: OnePoleSmoother,
    squelch_depth_smoother: OnePoleSmoother,

    // Brass / flute attack chiff envelope
    chiff_env: f32,
    chiff_decay_coeff: f32,

    active_harmonics: usize,
    harmonic_weights: [f32; MAX_WIND_HARMONICS],
    harmonic_target: [f32; MAX_WIND_HARMONICS],

    body_formant: Biquad,
    bell_lowpass_1: Biquad,
    bell_lowpass_2: Biquad,
    noise_bandpass: Biquad,

    ctrl_counter: u8,
    cached_formant_hz: f32,
    cached_formant_db: f32,
    cached_formant_q: f32,
    cached_bell_q: f32,
    cached_breach: f32,
    use_body_ir: bool,
    pan_l: f32,
    pan_r: f32,

    // Burgers weak-shock brass nonlinear wave-steepening state (`windBoreProcessor.js`)
    brassiness: f32,
    shock_buf: [f32; SHOCK_BUF_LEN],
    shock_idx: usize,
    shock_dc: f32,

    // Causal Reflection-Function FIR cavity waveguide state (Ocarina / Helmholtz cavities)
    use_reflection_fir: bool,
    refl_ir: Box<[f32]>,
    refl_ir_len: usize,
    p_plus_hist: Box<[f32]>,
    p_plus_hist_idx: usize,
    jet_buf: [f32; JET_BUF_LEN],
    jet_idx: usize,
    jet_hp: f32,
    refl_rad_lp: f32,
    refl_dc_x1: f32,
    refl_dc_y1: f32,
    labium_length_m: f32,
}

impl WindVoice {
    pub fn new(voice_index: usize, sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut init_hw = [0.0_f32; MAX_WIND_HARMONICS];
        init_hw[..6].copy_from_slice(&[1.0, 0.3, 0.15, 0.05, 0.02, 0.01]);
        Self {
            active: false,
            releasing: false,
            sustained_by_pedal: false,
            note: 60,
            velocity: 0.0,
            age_samples: 0,
            voice_index,
            sample_rate: sr,
            phase: 0.0,
            vib_phase: (voice_index as f32) * 0.77,
            vib_drift_phase: (voice_index as f32) * 0.43,
            vib_rate_hz: 5.5 * (1.0 + ((voice_index % 5) as f32 - 2.0) * 0.015),
            user_vib_rate_hz: 5.5 * (1.0 + ((voice_index % 5) as f32 - 2.0) * 0.015),
            sustained_samples: 0,
            exciter: WindExciter::Reed,
            is_flutter: false,
            squelch_phase: (voice_index as f32) * 0.39,
            squelch_rate_hz: 12.0 + (voice_index % 4) as f32 * 1.3,
            rng_state: 0x1357_9BDF_u32
                .wrapping_add((voice_index as u32).wrapping_mul(0x9E37_79B9)),
            pink_lp: 0.0,
            prev_osc_sample: 0.0,
            freq_smoother: OnePoleSmoother::new(261.63),
            amp_smoother: OnePoleSmoother::new(0.0),
            drive_smoother: OnePoleSmoother::new(0.75),
            bell_lp_smoother: OnePoleSmoother::new(1200.0),
            noise_gain_smoother: OnePoleSmoother::new(0.0),
            vib_depth_smoother: OnePoleSmoother::new(0.0),
            vib_macro_smoother: OnePoleSmoother::new(0.0),
            coh_smoother: OnePoleSmoother::new(0.0),
            puff_depth_smoother: OnePoleSmoother::new(0.0),
            squelch_depth_smoother: OnePoleSmoother::new(0.0),
            chiff_env: 0.0,
            chiff_decay_coeff: (-1.0 / (0.018 * sr)).exp(),
            active_harmonics: 10,
            harmonic_weights: init_hw,
            harmonic_target: init_hw,
            body_formant: Biquad::new(),
            bell_lowpass_1: Biquad::new(),
            bell_lowpass_2: Biquad::new(),
            noise_bandpass: Biquad::new(),
            ctrl_counter: 0,
            cached_formant_hz: 850.0,
            cached_formant_db: 3.5,
            cached_formant_q: 1.2,
            cached_bell_q: 0.9,
            cached_breach: 0.0,
            use_body_ir: false,
            pan_l: 0.707,
            pan_r: 0.707,
            brassiness: 0.0,
            shock_buf: [0.0; SHOCK_BUF_LEN],
            shock_idx: 0,
            shock_dc: 0.0,
            use_reflection_fir: false,
            refl_ir: vec![0.0; MAX_REFLECTION_IR_TAPS].into_boxed_slice(),
            refl_ir_len: 0,
            p_plus_hist: vec![0.0; REFL_HIST_LEN].into_boxed_slice(),
            p_plus_hist_idx: 0,
            jet_buf: [0.0; JET_BUF_LEN],
            jet_idx: 0,
            jet_hp: 0.0,
            refl_rad_lp: 0.0,
            refl_dc_x1: 0.0,
            refl_dc_y1: 0.0,
            labium_length_m: 0.0084,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.chiff_decay_coeff = (-1.0 / (0.018 * self.sample_rate)).exp();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.age_samples = 0;
        self.sustained_samples = 0;
        self.prev_osc_sample = 0.0;
        self.pink_lp = 0.0;
        self.chiff_env = 0.0;
        self.amp_smoother.set_immediate(0.0);
        self.noise_gain_smoother.set_immediate(0.0);
        self.vib_depth_smoother.set_immediate(0.0);
        self.vib_macro_smoother.set_immediate(0.0);
        self.puff_depth_smoother.set_immediate(0.0);
        self.squelch_depth_smoother.set_immediate(0.0);
        self.body_formant.reset();
        self.bell_lowpass_1.reset();
        self.bell_lowpass_2.reset();
        self.noise_bandpass.reset();
        self.shock_buf.fill(0.0);
        self.shock_idx = 0;
        self.shock_dc = 0.0;
        self.p_plus_hist.fill(0.0);
        self.p_plus_hist_idx = 0;
        self.jet_buf.fill(0.0);
        self.jet_idx = 0;
        self.jet_hp = 0.0;
        self.refl_rad_lp = 0.0;
        self.refl_dc_x1 = 0.0;
        self.refl_dc_y1 = 0.0;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn trigger(
        &mut self,
        note: u8,
        velocity: f32,
        target_hz: f32,
        breath_kpa: f32,
        embouchure_offset: f32,
        bell_cutoff_scale: f32,
        vibrato_depth_macro: f32,
        attack_sec: f32,
        has_body_ir: bool,
        bore: &WindBorePatch,
    ) {
        let was_sounding = self.active && self.amp_smoother.current() > 1.0e-4;
        self.active = true;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.note = note;
        self.velocity = velocity.clamp(0.02, 1.0);
        self.age_samples = 0;
        self.use_body_ir = has_body_ir;

        let solved = solve_playable_wind_voice(
            bore,
            breath_kpa,
            target_hz,
            embouchure_offset,
            bell_cutoff_scale,
        );

        let sr = self.sample_rate;
        let atk_tau = attack_sec.clamp(0.003, 0.5);
        self.active_harmonics = solved.active_harmonics.clamp(10, MAX_WIND_HARMONICS);

        if !was_sounding {
            self.body_formant.reset();
            self.bell_lowpass_1.reset();
            self.bell_lowpass_2.reset();
            self.noise_bandpass.reset();
            self.prev_osc_sample = 0.0;
            self.freq_smoother.set_immediate(solved.pitch_hz);
            self.coh_smoother.set_immediate(solved.phase_coherence);
            self.harmonic_weights = solved.harmonic_weights;
            self.harmonic_target = solved.harmonic_weights;

            // `modalAudioWorklet.ts` line 629: lower warm start (`0.55 * bellLowpassHz`) in sub-resonant squelch mode!
            let warm_start_hz = if solved.phase_coherence > 0.2 {
                (solved.bell_lowpass_hz * 0.55).max(260.0)
            } else {
                (solved.pitch_hz * 1.45).max(420.0)
            };
            self.bell_lp_smoother.set_immediate(warm_start_hz);
            self.amp_smoother.set_immediate(0.0);
            self.noise_gain_smoother.set_immediate(0.0);
            self.vib_depth_smoother.set_immediate(0.0);
            self.puff_depth_smoother.set_immediate(0.0);
            self.squelch_depth_smoother.set_immediate(0.0);
        } else {
            self.freq_smoother.set_target(solved.pitch_hz, 0.006, sr);
            self.coh_smoother
                .set_target(solved.phase_coherence, 0.012, sr);
            self.harmonic_target = solved.harmonic_weights;
        }

        let note_pan = (((note as f32) - 64.0) / 48.0).clamp(-1.0, 1.0) * bore.pan_spread;
        let angle = (note_pan + 1.0) * (PI * 0.25);
        self.pan_l = angle.cos();
        self.pan_r = angle.sin();

        self.drive_smoother
            .set_target(0.65 + 0.45 * solved.drive, 0.016, sr);
        self.bell_lp_smoother
            .set_target(solved.bell_lowpass_hz, (atk_tau * 1.4).max(0.016), sr);
        self.amp_smoother.set_target(solved.amplitude, atk_tau, sr);
        self.noise_gain_smoother
            .set_target(solved.noise_gain, atk_tau * 0.9, sr);
        self.puff_depth_smoother
            .set_target(solved.puff_gate_depth, 0.010, sr);
        self.squelch_rate_hz = solved.squelch_rate_hz;
        self.squelch_depth_smoother
            .set_target(solved.squelch_sweep_hz, 0.020, sr);

        self.exciter = bore.exciter;
        self.is_flutter = solved.flutter_frac.is_some();
        if !was_sounding {
            self.sustained_samples = 0;
        }
        self.vib_rate_hz = solved.flutter_hz.unwrap_or(self.user_vib_rate_hz);
        let vib_hz = Self::compute_vibrato_hz(&solved, bore.exciter, vibrato_depth_macro);
        self.vib_depth_smoother.set_target(vib_hz, 0.035, sr);
        self.vib_macro_smoother
            .set_target(vibrato_depth_macro.clamp(0.0, 1.5), 0.035, sr);

        // Authentic brass lip attack chiff (suppressed in wet compliant flap-valve mode `coh > 0.2` per `modalAudioWorklet.ts` line 654!)
        if bore.exciter == WindExciter::BrassLip && solved.phase_coherence <= 0.2 {
            self.chiff_env = (solved.amplitude * 0.095).max(solved.noise_gain * 0.6);
        } else if bore.exciter == WindExciter::FluteJet {
            self.chiff_env = solved.amplitude * 0.065;
        } else {
            self.chiff_env = solved.amplitude * 0.015;
        }

        self.cached_formant_hz = solved.formant_hz;
        self.cached_formant_db = solved.formant_gain_db;
        self.cached_formant_q = solved.formant_q;
        self.cached_bell_q = solved.bell_q;
        self.cached_breach = bore.breach_factor;
        self.brassiness = bore.brassiness.clamp(0.0, 1.0);
        self.labium_length_m = bore.labium_length_m.clamp(0.003, 0.025);

        if bore.bore_mode == WindBoreMode::Reflection {
            if let Some(ir_arc) = bore.reflection_ir.as_deref() {
                if ir_arc.len() >= 8 {
                    let n = ir_arc.len().min(MAX_REFLECTION_IR_TAPS);
                    // Resample/stretch FIR time-axis proportionally to target_hz / reference_pitch_hz
                    // so an ocarina / Helmholtz cavity plays chromatically across the keyboard!
                    let pitch_ratio = (target_hz / bore.reference_pitch_hz.max(40.0)).clamp(0.35, 3.0);
                    let scaled_len = ((n as f32) / pitch_ratio)
                        .round()
                        .clamp(8.0, MAX_REFLECTION_IR_TAPS as f32) as usize;
                    for k in 0..scaled_len {
                        let src_pos = (k as f32) * pitch_ratio;
                        let i0 = (src_pos as usize).min(n - 1);
                        let i1 = (i0 + 1).min(n - 1);
                        let frac = src_pos - (i0 as f32);
                        // Scale tap energy by pitch_ratio to conserve loop-gain magnitude across pitch shifts
                        self.refl_ir[k] = (ir_arc[i0] + frac * (ir_arc[i1] - ir_arc[i0])) * pitch_ratio;
                    }
                    self.refl_ir_len = scaled_len;
                    self.use_reflection_fir = true;
                    if !was_sounding {
                        self.p_plus_hist.fill(0.0);
                        self.p_plus_hist_idx = 0;
                        self.jet_buf.fill(0.0);
                        self.jet_idx = 0;
                        self.jet_hp = 0.0;
                        self.refl_rad_lp = 0.0;
                        self.refl_dc_x1 = 0.0;
                        self.refl_dc_y1 = 0.0;
                    }
                } else {
                    self.use_reflection_fir = false;
                }
            } else {
                self.use_reflection_fir = false;
            }
        } else {
            self.use_reflection_fir = false;
        }

        self.update_filter_coeffs(
            self.bell_lp_smoother.current(),
            solved.pitch_hz,
            0.0,
            solved.phase_coherence,
        );
        self.ctrl_counter = 0;
    }

    #[inline]
    pub fn set_vibrato_rate(&mut self, rate_hz: f32) {
        let base = rate_hz.clamp(0.5, 14.0);
        let detune = 1.0 + ((self.voice_index % 5) as f32 - 2.0) * 0.015;
        self.user_vib_rate_hz = base * detune;
        if !self.is_flutter {
            self.vib_rate_hz = self.user_vib_rate_hz;
        }
    }

    #[inline]
    fn compute_vibrato_hz(
        solved: &SolvedWindVoiceParams,
        exciter: WindExciter,
        vibrato_depth_macro: f32,
    ) -> f32 {
        let vm = vibrato_depth_macro.clamp(0.0, 1.5);
        if vm <= 1.0e-5 {
            return 0.0;
        }
        if let Some(flut_frac) = solved.flutter_frac {
            let scale = (vm / 0.20).clamp(0.0, 3.0);
            solved.pitch_hz * flut_frac * scale
        } else {
            // Exciter-specific pitch pull:
            // - FluteJet: diaphragm air-speed vibrato is mostly AM/brightness with subtler pitch (±19 cents @ 100%)
            // - Reed: jaw/embouchure + breath pressure (±36 cents @ 100%)
            // - BrassLip: lip-tension + air-column pull (±42 cents @ 100%)
            let max_frac = match exciter {
                WindExciter::FluteJet => 0.011,
                WindExciter::Reed => 0.021,
                WindExciter::BrassLip => 0.024,
            };
            let frac = max_frac * vm.powf(1.25);
            solved.pitch_hz * frac * (solved.amplitude * 4.0).min(1.0)
        }
    }

    pub fn release(&mut self, release_sec: f32) {
        if !self.active || self.releasing {
            return;
        }
        self.releasing = true;
        let sr = self.sample_rate;
        let rel_tau = (release_sec * 0.38).clamp(0.006, 0.45);

        let tuck_hz = (self.freq_smoother.current() * 1.35).max(320.0);
        self.bell_lp_smoother.set_target(tuck_hz, rel_tau, sr);
        self.drive_smoother.set_target(0.45, rel_tau, sr);
        self.amp_smoother.set_target(0.0, rel_tau, sr);
        self.noise_gain_smoother
            .set_target(0.0, (rel_tau * 0.8).max(0.005), sr);
        self.puff_depth_smoother
            .set_target(0.0, (rel_tau * 0.8).max(0.005), sr);
        self.vib_depth_smoother
            .set_target(0.0, (rel_tau * 1.1).max(0.008), sr);
        self.squelch_depth_smoother
            .set_target(0.0, (rel_tau * 1.1).max(0.008), sr);
    }

    /// Updates continuous expression at block/control rate without allocating.
    #[allow(clippy::too_many_arguments)]
    pub fn update_continuous(
        &mut self,
        target_hz: f32,
        breath_kpa: f32,
        embouchure_offset: f32,
        bell_cutoff_scale: f32,
        vibrato_depth_macro: f32,
        has_body_ir: bool,
        bore: &WindBorePatch,
    ) {
        if !self.active {
            return;
        }
        let sr = self.sample_rate;
        self.use_body_ir = has_body_ir;

        let solved = solve_playable_wind_voice(
            bore,
            breath_kpa,
            target_hz,
            embouchure_offset,
            bell_cutoff_scale,
        );

        self.active_harmonics = self
            .active_harmonics
            .max(solved.active_harmonics)
            .min(MAX_WIND_HARMONICS);
        self.freq_smoother.set_target(solved.pitch_hz, 0.005, sr);
        self.coh_smoother
            .set_target(solved.phase_coherence, 0.012, sr);
        self.harmonic_target = solved.harmonic_weights;
        self.cached_formant_hz = solved.formant_hz;
        self.cached_formant_db = solved.formant_gain_db;
        self.cached_formant_q = solved.formant_q;
        self.cached_bell_q = solved.bell_q;
        self.cached_breach = bore.breach_factor;

        if !self.releasing {
            if solved.active {
                self.drive_smoother
                    .set_target(0.65 + 0.45 * solved.drive, 0.016, sr);
                self.bell_lp_smoother
                    .set_target(solved.bell_lowpass_hz, 0.018, sr);
                self.amp_smoother.set_target(solved.amplitude, 0.012, sr);
                self.noise_gain_smoother
                    .set_target(solved.noise_gain, 0.012, sr);
                self.puff_depth_smoother
                    .set_target(solved.puff_gate_depth, 0.010, sr);
                self.squelch_rate_hz = solved.squelch_rate_hz;
                self.squelch_depth_smoother
                    .set_target(solved.squelch_sweep_hz, 0.020, sr);

                self.exciter = bore.exciter;
                self.is_flutter = solved.flutter_frac.is_some();
                self.vib_rate_hz = solved.flutter_hz.unwrap_or(self.user_vib_rate_hz);
                let vib_hz = Self::compute_vibrato_hz(&solved, bore.exciter, vibrato_depth_macro);
                self.vib_depth_smoother.set_target(vib_hz, 0.035, sr);
                self.vib_macro_smoother
                    .set_target(vibrato_depth_macro.clamp(0.0, 1.5), 0.035, sr);
            } else {
                self.amp_smoother.set_target(0.0, 0.012, sr);
                self.noise_gain_smoother.set_target(0.0, 0.010, sr);
                self.puff_depth_smoother.set_target(0.0, 0.010, sr);
                self.squelch_depth_smoother.set_target(0.0, 0.012, sr);
            }
        }
    }

    #[inline]
    fn update_filter_coeffs(
        &mut self,
        bell_lp_hz: f32,
        pitch_hz: f32,
        squelch_mod_hz: f32,
        coh: f32,
    ) {
        let sr = self.sample_rate;
        let mod_formant_hz = (self.cached_formant_hz + squelch_mod_hz).clamp(120.0, 8000.0);
        let mod_bell_lp1 = (bell_lp_hz + squelch_mod_hz).clamp(160.0, 14_000.0);
        let bell_lp2 = (bell_lp_hz * if coh > 0.2 { 1.38 } else { 1.32 }).clamp(220.0, 16_000.0);

        self.body_formant.set_peaking(
            mod_formant_hz,
            self.cached_formant_q,
            self.cached_formant_db,
            sr,
        );
        self.bell_lowpass_1
            .set_lowpass(mod_bell_lp1, self.cached_bell_q, sr);
        self.bell_lowpass_2.set_lowpass(bell_lp2, 0.707, sr);

        let (noise_fc, noise_q) = if coh > 0.2 {
            let fc = (self.cached_formant_hz * (0.95 + 0.35 * self.cached_breach))
                .clamp(480.0, 1800.0);
            (fc, 1.8 + self.cached_breach * 0.8)
        } else {
            let fc = (pitch_hz * (2.3 + self.cached_breach * 1.4)).clamp(180.0, 3200.0);
            (fc, 1.1 + self.cached_breach * 0.9)
        };
        self.noise_bandpass.set_bandpass(noise_fc, noise_q, sr);
    }

    #[inline(always)]
    fn soft_saturate(x: f32) -> f32 {
        let u = (1.35 * x).clamp(-6.0, 6.0);
        u.tanh() * INV_TANH_1_35
    }

    /// Synthesizes a single stereo frame: returns `(dry_l, dry_r, body_send_l, body_send_r)`.
    #[inline]
    pub fn render_sample(&mut self) -> (f32, f32, f32, f32) {
        if !self.active {
            return (0.0, 0.0, 0.0, 0.0);
        }

        self.age_samples = self.age_samples.wrapping_add(1);
        self.sustained_samples = self.sustained_samples.wrapping_add(1);
        let sr = self.sample_rate;

        let base_freq = self.freq_smoother.next_sample();
        let amp = self.amp_smoother.next_sample();
        let drive = self.drive_smoother.next_sample();
        let bell_lp_hz = self.bell_lp_smoother.next_sample();
        let noise_gain = self.noise_gain_smoother.next_sample();
        let vib_depth_hz = self.vib_depth_smoother.next_sample();
        let vib_macro = self.vib_macro_smoother.next_sample();
        let coh = self.coh_smoother.next_sample().clamp(0.0, 1.0);
        let puff_depth = self.puff_depth_smoother.next_sample();
        let squelch_depth_hz = self.squelch_depth_smoother.next_sample();

        if self.releasing
            && amp < 1.5e-5
            && noise_gain < 1.5e-5
            && puff_depth < 1.5e-5
            && self.chiff_env < 1.5e-5
        {
            self.reset();
            return (0.0, 0.0, 0.0, 0.0);
        }

        // Physical diaphragm + embouchure vibrato with natural onset bloom and slow organic performer drift
        let vib_bloom = if self.is_flutter {
            1.0
        } else {
            let sus_sec = (self.sustained_samples as f32) / sr;
            if sus_sec >= 0.055 {
                ((sus_sec - 0.055) / 0.180).min(1.0)
            } else {
                0.0
            }
        };
        let drift_rate = 0.72 + (self.voice_index % 4) as f32 * 0.19;
        self.vib_drift_phase += drift_rate / sr;
        if self.vib_drift_phase >= 1.0 {
            self.vib_drift_phase -= 1.0;
        }
        let drift = (TAU * self.vib_drift_phase).sin();
        let inst_vib_rate = self.vib_rate_hz * (1.0 + 0.045 * drift);
        self.vib_phase += inst_vib_rate / sr;
        if self.vib_phase >= 1.0 {
            self.vib_phase -= 1.0;
        }
        let vib_sin = (TAU * self.vib_phase).sin() * (1.0 + 0.09 * drift);
        let vib_amount = (vib_macro * vib_bloom).clamp(0.0, 1.5);
        let vib_hz = vib_sin * vib_depth_hz * vib_bloom;

        // Coupled diaphragm breath-pressure modulation per wind exciter:
        // (amp_mod, drive_mod, bell_lp_mod, noise_mod)
        let (am_k, drv_k, lp_k, nz_k) = match self.exciter {
            WindExciter::FluteJet => (0.24, 0.28, 0.18, 0.40),
            WindExciter::Reed => (0.14, 0.30, 0.16, 0.22),
            WindExciter::BrassLip => (0.16, 0.26, 0.24, 0.20),
        };
        let breath_am = (1.0 + am_k * vib_amount * vib_sin).clamp(0.45, 1.55);
        let eff_drive = drive * (1.0 + drv_k * vib_amount * vib_sin).clamp(0.55, 1.65);
        let eff_bell_lp = (bell_lp_hz * (1.0 + lp_k * vib_amount * vib_sin)).clamp(140.0, sr * 0.44);
        let eff_noise_gain = noise_gain * (1.0 + nz_k * vib_amount * vib_sin).clamp(0.40, 1.85);

        let inst_squelch_rate = (self.squelch_rate_hz + 3.8 * vib_sin).max(0.5);
        self.squelch_phase += inst_squelch_rate / sr;
        if self.squelch_phase >= 1.0 {
            self.squelch_phase -= self.squelch_phase.floor();
        }
        let squelch_tri = 1.0 - 4.0 * (self.squelch_phase - 0.5).abs();
        let squelch_mod_hz = squelch_tri * squelch_depth_hz;

        // Refresh biquad coefficients every 16 samples (~3 kHz control rate) for smooth Risset bloom, vibrato bell sweep & squelch
        self.ctrl_counter = self.ctrl_counter.wrapping_add(1);
        if (self.ctrl_counter & 15) == 0 {
            self.update_filter_coeffs(eff_bell_lp, base_freq, squelch_mod_hz, coh);
            for h in 0..self.active_harmonics {
                self.harmonic_weights[h] +=
                    0.18 * (self.harmonic_target[h] - self.harmonic_weights[h]);
            }
        }

        let inst_freq = (base_freq + vib_hz).clamp(16.0, sr * 0.475);

        // Causal Reflection-Function FIR cavity waveguide (Ocarina / sculpted Helmholtz cavity)
        if self.use_reflection_fir && self.refl_ir_len >= 8 {
            let dt = 1.0 / sr;
            self.rng_state = self
                .rng_state
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            let white = ((self.rng_state as i32) as f32) * (1.0 / 2_147_483_648.0);
            let p_mouth = (amp * 3.8 * breath_am).clamp(0.0, 1.35) * (1.0 + 0.03 * white);

            // 1. Causal FIR convolution: p^-[n] = sum_{k=0}^{L-1} r[k] * p^+[n - 1 - k]
            let mut p_minus = 0.0_f32;
            let base = self.p_plus_hist_idx;
            for k in 0..self.refl_ir_len {
                let tap = self.p_plus_hist[(base.wrapping_sub(1 + k)) & REFL_HIST_MASK];
                p_minus += self.refl_ir[k] * tap;
            }

            // 2. Phase-balanced air-jet labium exciter (`windBoreProcessor.js` lines 642-660)
            let alpha_hp = (TAU * (inst_freq * 0.115).max(20.0) * dt).min(0.10);
            self.jet_hp += alpha_hp * (p_minus - self.jet_hp);
            let ac_bore = p_minus - self.jet_hp;
            let lab_scale = (self.labium_length_m / 0.0084).clamp(0.5, 1.8);
            let jet_delay = ((sr / (inst_freq * 14.0).max(120.0)) * lab_scale)
                .round()
                .clamp(2.0, 24.0) as usize;
            self.jet_buf[self.jet_idx] = ac_bore;
            let delayed_ac = self.jet_buf[(self.jet_idx.wrapping_sub(jet_delay)) & JET_BUF_MASK];
            self.jet_idx = (self.jet_idx + 1) & JET_BUF_MASK;

            let u_jet =
                (0.50 * ac_bore + 0.50 * delayed_ac) * (1.85 + 0.85 * p_mouth) + 0.065 * p_mouth * white;
            let jet = -p_mouth * 0.74 * (u_jet * 1.45).tanh();
            let p_in0 = (-0.78 * ac_bore + jet).clamp(-1.6, 1.6);

            self.p_plus_hist[self.p_plus_hist_idx] = p_in0;
            self.p_plus_hist_idx = (self.p_plus_hist_idx + 1) & REFL_HIST_MASK;

            // Volume velocity radiation + DC blocker + soft-knee limiter
            let u_flow = 0.5 * (p_in0 - p_minus);
            let bell_alpha = (TAU * eff_bell_lp.clamp(300.0, 6000.0) * dt).min(0.45);
            self.refl_rad_lp += bell_alpha * (u_flow - self.refl_rad_lp);
            let radiated = (u_flow - self.refl_rad_lp) * 0.85 + 0.72 * self.refl_rad_lp;
            let dc_out = radiated - self.refl_dc_x1 + 0.996 * self.refl_dc_y1;
            self.refl_dc_x1 = radiated;
            self.refl_dc_y1 = flush_denormal(dc_out);

            let scaled = dc_out * 0.85;
            let abs_s = scaled.abs();
            let tonal_refl = if abs_s > 0.78 {
                scaled.signum() * (0.78 + 0.20 * ((abs_s - 0.78) / 0.20).tanh())
            } else {
                scaled
            };

            if self.use_body_ir {
                let dry_mono = flush_denormal(tonal_refl * 0.82);
                let send_mono = flush_denormal(tonal_refl * 0.55);
                return (
                    dry_mono * self.pan_l,
                    dry_mono * self.pan_r,
                    send_mono * self.pan_l,
                    send_mono * self.pan_r,
                );
            } else {
                let dry_mono = flush_denormal(tonal_refl);
                return (dry_mono * self.pan_l, dry_mono * self.pan_r, 0.0, 0.0);
            }
        }

        self.phase += inst_freq / sr;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }

        // Strictly band-limited harmonic summation `H_1..H_28` gated below `0.48 * sr`!
        // Blends quadrature bore dispersion `dispPhase = 0.35 * n` with Rosenberg asymmetric mucosal
        // sawtooth-pulse phase `rosenPhase = -1.12 + 0.085 * n` (`cos(n*(2π*phase - 0.085) + 1.12)`).
        let nyquist_guard = 0.48 * sr;
        let nyquist_taper_start = 0.42 * sr;

        let theta_d1 = TAU * self.phase + 0.35;
        let (sin_d1, cos_d1) = theta_d1.sin_cos();
        let mut sin_dh = sin_d1;
        let mut cos_dh = cos_d1;

        let use_rosen = coh > 1.0e-4;
        let (sin_r_step, cos_r_step, mut sin_rh, mut cos_rh) = if use_rosen {
            let theta_r_step = TAU * self.phase - 0.085;
            let (sr_s, cr_s) = theta_r_step.sin_cos();
            let (sr_1, cr_1) = (theta_r_step + 1.12).sin_cos();
            (sr_s, cr_s, sr_1, cr_1)
        } else {
            (0.0, 1.0, 0.0, 1.0)
        };

        let mut osc_sum = 0.0_f32;
        let mut energy_norm = 0.0_f32;

        for (h_idx, &hw) in self
            .harmonic_weights
            .iter()
            .take(self.active_harmonics)
            .enumerate()
        {
            let h_num = (h_idx + 1) as f32;
            let fn_hz = h_num * inst_freq;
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
            let basis = if use_rosen {
                (1.0 - coh) * sin_dh + coh * cos_rh
            } else {
                sin_dh
            };
            osc_sum += w * basis;
            energy_norm += w * w;

            let next_sd = sin_dh * cos_d1 + cos_dh * sin_d1;
            let next_cd = cos_dh * cos_d1 - sin_dh * sin_d1;
            sin_dh = next_sd;
            cos_dh = next_cd;

            if use_rosen {
                let next_sr = sin_rh * cos_r_step + cos_rh * sin_r_step;
                let next_cr = cos_rh * cos_r_step - sin_rh * sin_r_step;
                sin_rh = next_sr;
                cos_rh = next_cr;
            }
        }

        let norm_osc = if energy_norm > 1.0e-8 {
            osc_sum * (0.78 / energy_norm.sqrt().max(0.65))
        } else {
            0.0
        };

        // 2x midpoint-smoothed `tanh(1.35 * x) / tanh(1.35)` waveshaper (modulated by diaphragm breath drive)
        let driven_cur = norm_osc * eff_drive;
        let driven_mid = 0.5 * (driven_cur + self.prev_osc_sample);
        self.prev_osc_sample = driven_cur;
        let shaped = if inst_freq > sr * 0.16 {
            let clean_blend = ((inst_freq / sr - 0.16) / 0.18).clamp(0.0, 1.0);
            let sat = 0.5 * (Self::soft_saturate(driven_mid) + Self::soft_saturate(driven_cur));
            sat * (1.0 - clean_blend) + driven_cur.clamp(-1.0, 1.0) * clean_blend
        } else {
            0.5 * (Self::soft_saturate(driven_mid) + Self::soft_saturate(driven_cur))
        };

        // Body formant -> 24 dB/oct dual-stage bell radiation lowpass + diaphragm amplitude swell
        let body = self.body_formant.process(shaped);
        let bell1 = self.bell_lowpass_1.process(body);
        let bell2 = self.bell_lowpass_2.process(bell1);
        let mut tonal_out = bell2 * amp * breath_am;

        // Burgers nonlinear weak-shock brass wave-steepening (`windBoreProcessor.js` lines 848-865):
        // Positive pressure crests advance relative to troughs, generating fortissimo even+odd
        // upper-harmonic brassy blare with zero DC offset or pitch drift.
        if self.exciter == WindExciter::BrassLip && self.brassiness > 0.02 && coh <= 0.2 {
            let shock_drive = self.brassiness * ((eff_drive - 0.65).max(0.0) * 1.45).min(1.5);
            self.shock_buf[self.shock_idx] = tonal_out;
            let x_center = self.shock_buf[(self.shock_idx.wrapping_sub(SHOCK_D0)) & SHOCK_BUF_MASK];
            self.shock_dc = flush_denormal(self.shock_dc + 0.004 * (x_center - self.shock_dc));
            let x_ac = x_center - self.shock_dc;
            let d_max = ((0.145 * sr) / inst_freq.max(80.0)).min((SHOCK_D0 - 2) as f32);
            let raw_shift = shock_drive * d_max * 9.0 * x_ac;
            let shift = d_max * (raw_shift / d_max.max(0.5)).tanh();
            let delay = (SHOCK_D0 as f32) - shift;
            let di = delay.floor() as usize;
            let frac = delay - (di as f32);
            let s0 = self.shock_buf[(self.shock_idx.wrapping_sub(di)) & SHOCK_BUF_MASK];
            let s1 = self.shock_buf[(self.shock_idx.wrapping_sub(di + 1)) & SHOCK_BUF_MASK];
            tonal_out = s0 + frac * (s1 - s0);
            self.shock_idx = (self.shock_idx + 1) & SHOCK_BUF_MASK;
        }

        // Per-cycle air-puff rectifier (`buildPuffGateCurve`: `x > 0.30 ? ((x - 0.30)/0.70)^1.35 : 0`)
        let puff_rect = if puff_depth > 1.0e-6 && norm_osc > 0.30 {
            ((norm_osc - 0.30) / 0.70).min(1.4).powf(1.35)
        } else {
            0.0
        };

        // Turbulent vortex air-leak / puff-gated breath noise
        self.rng_state = self
            .rng_state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        let white = ((self.rng_state as i32) as f32) * (1.0 / 2_147_483_648.0);
        self.pink_lp = flush_denormal(0.72 * self.pink_lp + 0.28 * white);
        self.chiff_env = flush_denormal(self.chiff_env * self.chiff_decay_coeff);
        let filtered_noise = self.noise_bandpass.process(self.pink_lp);
        let breath_turbulence =
            filtered_noise * (eff_noise_gain + puff_depth * puff_rect + self.chiff_env);

        if self.use_body_ir {
            // `NativeWindV18` lines 684-687: `dryBoreGain = 0.82, wetBodyIrGain = 0.55`
            let dry_mono = flush_denormal(tonal_out * 0.82 + breath_turbulence);
            let send_mono = flush_denormal(tonal_out * 0.55);
            (
                dry_mono * self.pan_l,
                dry_mono * self.pan_r,
                send_mono * self.pan_l,
                send_mono * self.pan_r,
            )
        } else {
            let dry_mono = flush_denormal(tonal_out + breath_turbulence);
            (dry_mono * self.pan_l, dry_mono * self.pan_r, 0.0, 0.0)
        }
    }

    #[inline]
    pub fn current_envelope_level(&self) -> f32 {
        if self.active {
            self.amp_smoother.current() + self.chiff_env
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whoopee_flatulophone_enters_autonomous_flap_rosenberg_squelch_regime() {
        let whoopee = WindBorePatch::default_whoopee_flatulophone();
        assert!(
            whoopee.resonant_modes_hz[0] > 450.0,
            "110 mm spout f_bore1 expected > 450 Hz, got {}",
            whoopee.resonant_modes_hz[0]
        );

        // Playing C2 (65.41 Hz) and C3 (130.81 Hz) on the 110 mm spout satisfies f_lip << 0.68 * f_bore1!
        let s_c2 = solve_playable_wind_voice(&whoopee, 3.0, 65.41, 0.0, 1.0);
        assert!(s_c2.active);
        assert!((s_c2.pitch_hz - 65.41).abs() < 1.0e-3);
        assert!(
            s_c2.phase_coherence > 0.85,
            "Expected autonomousFlap > 0.85 at C2, got {}",
            s_c2.phase_coherence
        );
        assert_eq!(s_c2.active_harmonics, 26);
        assert!(s_c2.harmonic_weights[15] > 0.05, "26 Rosenberg harmonics should carry upper buzz");
        assert!(s_c2.formant_gain_db >= 11.4 && s_c2.formant_q >= 4.7);
        assert!(s_c2.squelch_sweep_hz > 180.0 && s_c2.puff_gate_depth > 0.002);
        assert!(s_c2.flutter_hz.is_some() && s_c2.flutter_frac.is_some());
    }
}
