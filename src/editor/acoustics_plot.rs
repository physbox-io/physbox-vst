//! Real-time acoustic transfer & 3D Vibro-Acoustic Body IR visualization:
//! - Wind Bore: 1D TMM Input Impedance curve `|Z_in(f)| / Z_0` + Bell Cutoff `f_c` + Harmonics `H_1..H_10`
//!   (expanding up to `H_1..H_28` in Fletcher sub-resonant autonomous flap-valve / Rosenberg squelch presets!).
//! - Bowed String: 24 Helmholtz stick-slip string harmonics + continuous coupled 3D Soundbox transfer
//!   curve (`f_H` Helmholtz air peak, `f_top` spruce belly, `f_BH` Belgian bridge hill, dipole valley).
//! - Modal Percussion & Plucked Strings: Logarithmic structural mode stem plot (`freq_hz`, `gain`, `decay_sec`).
//! - 3D Vibro-Acoustic Body IR (`Spectrum` | `3D Body IR` mini-tab): Plots the pre-decimated 85.3 ms
//!   time-domain 3D FDTD Kirchhoff shell/air impulse response waveform `ir[t]` + radiation gain.

use nih_plug_egui::egui::{
    self, Align2, Color32, CornerRadius, FontFamily, FontId, Pos2, Rect, RichText, Sense, Shape,
    Stroke, StrokeKind, Ui, Vec2,
};

use super::theme::{
    paint_neon_circle_glow, paint_neon_frame_9slice, paint_neon_polyline, studio_card, with_alpha,
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_EMERALD, ACCENT_ROSE, ACCENT_VIOLET, BG_CARD_INNER,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

pub const MAX_WIND_PLOT_HARMONICS: usize = 28;
pub const BOWED_HARMONIC_COUNT: usize = 24;
pub const SOUNDBOX_CURVE_POINTS: usize = 112;
pub const BODY_IR_PLOT_BINS: usize = 192;

const BOWED_LOG_F_MIN_HZ: f32 = 35.0;
const BOWED_LOG_F_MAX_HZ: f32 = 14_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AcousticsMainTab {
    #[default]
    Spectrum,
    BodyIr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WindPlotTab {
    #[default]
    Split,
    ImpedanceOnly,
    HarmonicsOnly,
}

/// Active drag target inside the interactive Lab acoustics plot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotDragTarget {
    WindBellCutoff,
    WindImpedanceCurve,
    BowedHelmholtz,
    BowedTopPlate,
    BowedDipole,
    BowedBridgeHill,
    ModalMode(usize),
    ModalHelmholtz,
    ModalTopPlate,
}

/// Real-time physical preset edit emitted when dragging a curve or resonance node in the Lab plot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlotEditAction {
    SetWindBellCutoffHz(f32),
    SculptWindImpedance { freq_hz: f32, target_peak_ratio: f32 },
    SetBowedHelmholtz { freq_hz: f32, q: f32 },
    SetBowedTopPlateHz(f32),
    SetBowedDipole { freq_hz: f32, dip_db: f32 },
    SetBowedBridgeHill { freq_hz: f32, gain_db: f32 },
    EditModalMode { index: usize, freq_hz: f32, gain: f32 },
    SetModalHelmholtzHz(f32),
    SetModalTopPlateHz(f32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AcousticsPlotState {
    pub main_tab: AcousticsMainTab,
    pub wind_tab: WindPlotTab,
    pub active_drag: Option<PlotDragTarget>,
}

/// Pre-decimated min/max waveform envelope for a 3D FDTD Vibro-Acoustic `body_ir` (computed once on preset load).
#[derive(Debug, Clone, PartialEq)]
pub struct DecimatedBodyIr {
    /// Normalized `(min_val, max_val)` in `[-1.0, 1.0]` for each time slice.
    pub bins: Vec<(f32, f32)>,
    pub tap_count: usize,
    pub sample_rate: u32,
    pub duration_ms: f32,
    pub radiation_gain: f32,
    pub peak_abs: f32,
}

/// Precomputed 24 Helmholtz stick-slip harmonics + 112-point logarithmic 3D soundbox response curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BowedStringPlotPreview {
    pub string_harmonics: [f32; BOWED_HARMONIC_COUNT],
    pub radiated_harmonics: [f32; BOWED_HARMONIC_COUNT],
    pub soundbox_curve_norm: [f32; SOUNDBOX_CURVE_POINTS],
    pub f_min_n: f32,
    pub f_max_n: f32,
    pub regime_label: &'static str,
}

pub enum AcousticsPlotData<'a> {
    Wind {
        /// `(mag_norm_slice, f_min_hz, f_step_hz)` when available.
        impedance_grid: Option<(&'a [f32], f32, f32)>,
        resonant_modes_hz: &'a [f32],
        mode_peaks: &'a [f32],
        harmonic_weights: &'a [f32],
        bell_cutoff_hz: f32,
        fundamental_hz: f32,
        is_autonomous_flap: bool,
    },
    BowedString {
        fundamental_hz: f32,
        bow_beta: f32,
        regime_label: &'a str,
        string_harmonics: &'a [f32; BOWED_HARMONIC_COUNT],
        radiated_harmonics: &'a [f32; BOWED_HARMONIC_COUNT],
        soundbox_curve_norm: &'a [f32; SOUNDBOX_CURVE_POINTS],
        helmholtz_hz: Option<f32>,
        top_plate_hz: Option<f32>,
        bridge_hill_hz: Option<f32>,
        dipole_cancel_hz: Option<f32>,
        dipole_cancel_db: f32,
    },
    Modal {
        /// Slice of `(freq_hz, gain, decay_sec)`.
        modes: &'a [(f32, f32, f32)],
        fundamental_hz: f32,
        helmholtz_hz: Option<f32>,
        top_plate_hz: Option<f32>,
        quality_q: f32,
        is_string: bool,
    },
}

/// Decimates a 3D FDTD vibro-acoustic impulse response `samples` (e.g. 4096 taps @ 48 kHz = 85.3 ms)
/// into `target_bins` min/max envelope pairs so time-domain rendering runs in O(bins) with zero per-frame allocations.
pub fn decimate_body_ir_waveform(
    samples: &[f32],
    sample_rate: u32,
    radiation_gain: f32,
    target_bins: usize,
) -> Option<DecimatedBodyIr> {
    if samples.is_empty() || target_bins == 0 {
        return None;
    }
    let sr = sample_rate.max(8_000);
    let tap_count = samples.len();
    let duration_ms = (tap_count as f32) * 1000.0 / (sr as f32);

    let peak_abs = samples
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let inv_peak = if peak_abs > 1.0e-9 {
        1.0 / peak_abs
    } else {
        0.0
    };

    let n_bins = target_bins.min(tap_count).max(1);
    let mut bins = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let i0 = (b * tap_count) / n_bins;
        let i1 = (((b + 1) * tap_count) / n_bins).max(i0 + 1).min(tap_count);
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &s in &samples[i0..i1] {
            let v = if s.is_finite() { s * inv_peak } else { 0.0 };
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if !lo.is_finite() || !hi.is_finite() {
            bins.push((0.0, 0.0));
        } else {
            bins.push((lo.clamp(-1.0, 1.0), hi.clamp(-1.0, 1.0)));
        }
    }

    Some(DecimatedBodyIr {
        bins,
        tap_count,
        sample_rate: sr,
        duration_ms,
        radiation_gain: if radiation_gain.is_finite() {
            radiation_gain.max(0.0)
        } else {
            1.0
        },
        peak_abs,
    })
}

#[inline]
fn resonator_transfer_gain(freq_hz: f32, f_res: f32, q: f32, boost: f32) -> f32 {
    let r = freq_hz / f_res.max(20.0);
    let q_safe = q.max(0.8);
    let denom = ((1.0 - r * r).powi(2) + (r / q_safe).powi(2))
        .sqrt()
        .max(0.06);
    1.0 + (boost / q_safe.max(1.0)) * (1.0 / denom)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn soundbox_transfer_at_freq(
    freq_hz: f32,
    has_soundbox: bool,
    helmholtz_hz: Option<f32>,
    helmholtz_q: f32,
    top_plate_hz: f32,
    body_mode_hz: f32,
    bridge_hill_hz: f32,
    bridge_hill_gain_db: f32,
    dipole_cancel_hz: f32,
    dipole_cancel_db: f32,
    radiation_gain: f32,
) -> f32 {
    if !has_soundbox {
        return 0.50;
    }
    let mut box_h = resonator_transfer_gain(freq_hz, top_plate_hz.max(60.0), 7.5, 2.0);
    box_h *= resonator_transfer_gain(freq_hz, body_mode_hz.max(80.0), 8.5, 1.5);
    if bridge_hill_gain_db > 0.1 && bridge_hill_hz > 150.0 {
        box_h *= resonator_transfer_gain(freq_hz, bridge_hill_hz, 3.0, bridge_hill_gain_db * 0.45);
    }
    if let Some(fh) = helmholtz_hz.filter(|&f| f > 25.0) {
        box_h *= resonator_transfer_gain(freq_hz, fh, helmholtz_q.max(2.0), 3.2);
        if freq_hz < fh * 0.80 {
            let ratio = freq_hz / (fh * 0.80);
            box_h *= 0.45 + 0.55 * ratio * ratio;
        }
    } else if freq_hz < top_plate_hz * 0.85 {
        let ratio = freq_hz / (top_plate_hz * 0.85).max(20.0);
        box_h *= 0.52 + 0.48 * ratio * ratio;
    }

    // Baffle / dipole cancellation valley around `c_air / (1.85 * W_bout)`
    // (`dipole_cancel_db` may be specified as positive attenuation e.g. +7.5 dB or signed -3.6 dB)
    let dip_mag_db = dipole_cancel_db.abs();
    if dip_mag_db > 0.15 && dipole_cancel_hz > 120.0 {
        let oct_dist = (freq_hz.max(20.0) / dipole_cancel_hz).log2();
        let dip_db = -dip_mag_db.min(14.0) * (-0.5 * (oct_dist / 0.24).powi(2)).exp();
        box_h *= 10.0_f32.powf(dip_db / 20.0);
    }

    (box_h * 0.62 * radiation_gain.max(0.25)).min(2.4)
}

/// Computes the 24 Helmholtz stick-slip string harmonics + 112-point coupled 3D Soundbox response curve
/// (mirroring `solveBowedStringVoice` in `src/utils/stringAcoustics.ts`).
#[allow(clippy::too_many_arguments)]
pub fn compute_bowed_string_preview(
    open_fundamental_hz: f32,
    scale_length_m: f32,
    wave_impedance_z0: f32,
    brightness: f32,
    bow_velocity_mps: f32,
    bow_force_n: f32,
    bow_beta: f32,
    bow_ribbon_width_m: f32,
    has_soundbox: bool,
    helmholtz_hz: Option<f32>,
    helmholtz_q: f32,
    top_plate_hz: f32,
    body_mode_hz: f32,
    bridge_hill_hz: f32,
    bridge_hill_gain_db: f32,
    dipole_cancel_hz: f32,
    dipole_cancel_db: f32,
    radiation_gain: f32,
) -> BowedStringPlotPreview {
    let pitch_hz = open_fundamental_hz.clamp(24.0, 2000.0);
    let len_m = scale_length_m.clamp(0.08, 1.60);
    let z0 = wave_impedance_z0.clamp(0.02, 5.0);
    let bright = brightness.clamp(0.1, 1.0);
    let v_bow = bow_velocity_mps.abs().max(0.02);
    let force_n = bow_force_n.max(0.02);
    let beta = bow_beta.clamp(0.03, 0.5);

    let f_min_n = (0.042 * z0 * v_bow) / (beta * beta);
    let f_max_n = (4.6 * z0 * v_bow) / beta;
    let regime_label = if force_n < f_min_n {
        "Flautando"
    } else if force_n > f_max_n {
        "Raucous"
    } else {
        "Helmholtz"
    };

    let contact_pressure = (force_n / (6.5 * z0 * v_bow).max(0.012)).clamp(0.06, 6.0);
    let over_press = if force_n > f_max_n {
        ((force_n - f_max_n) / f_max_n.max(0.02)).min(1.6)
    } else {
        0.0
    };
    let freq_visco = 1.0 + ((pitch_hz - 110.0) / 380.0).max(0.0) * (1.15 - 0.8 * bright);
    let corner_decay =
        (0.052 / contact_pressure.powf(0.55)) * (1.12 - 0.24 * bright) * freq_visco;
    let ribbon_m = bow_ribbon_width_m.clamp(0.0015, len_m * 0.20);
    let ponticello_exp = ((0.38 * (0.13 - beta)) / 0.10).clamp(-0.46, 0.42);

    let mut string_harmonics = [0.0_f32; BOWED_HARMONIC_COUNT];
    let mut radiated_harmonics = [0.0_f32; BOWED_HARMONIC_COUNT];
    let mut max_str = 1.0e-6_f32;
    let mut max_rad = 1.0e-6_f32;

    for n in 1..=BOWED_HARMONIC_COUNT {
        let nf = n as f32;
        let fn_hz = nf * pitch_hz;
        if fn_hz > 18_500.0 {
            continue;
        }
        let corner_roll = (-corner_decay * (nf - 1.0)).exp();
        let node_phase = nf * beta - (nf * beta).round();
        let bow_comb = 1.0 - 0.85 * (-(node_phase / 0.08).powi(2)).exp();
        let ponticello_tilt = nf.powf(ponticello_exp);
        let u_ribbon = (nf * std::f32::consts::PI * ribbon_m) / len_m.max(0.025);
        let ribbon_sinc = if u_ribbon < 1.0e-3 {
            1.0
        } else {
            (u_ribbon.sin() / u_ribbon).abs().max(0.05)
        };
        let raucous_boost = if over_press > 0.0 && n >= 3 {
            1.0 + 0.35 * over_press * if n % 2 == 1 { 1.0 } else { 0.6 }
        } else {
            1.0
        };

        let pure_w =
            ((1.0 / nf) * corner_roll * bow_comb * ponticello_tilt * ribbon_sinc * raucous_boost)
                .min(1.6);
        let box_gain = soundbox_transfer_at_freq(
            fn_hz,
            has_soundbox,
            helmholtz_hz,
            helmholtz_q,
            top_plate_hz,
            body_mode_hz,
            bridge_hill_hz,
            bridge_hill_gain_db,
            dipole_cancel_hz,
            dipole_cancel_db,
            radiation_gain,
        );
        let rad_w = (pure_w * box_gain).min(1.8);

        string_harmonics[n - 1] = pure_w;
        radiated_harmonics[n - 1] = rad_w;
        max_str = max_str.max(pure_w);
        max_rad = max_rad.max(rad_w);
    }

    for w in &mut string_harmonics {
        *w /= max_str;
    }
    for w in &mut radiated_harmonics {
        *w /= max_rad;
    }

    let log_min = BOWED_LOG_F_MIN_HZ.ln();
    let log_max = BOWED_LOG_F_MAX_HZ.ln();
    let mut soundbox_curve_norm = [0.0_f32; SOUNDBOX_CURVE_POINTS];
    let mut max_curve = 1.0e-6_f32;
    for (i, slot) in soundbox_curve_norm.iter_mut().enumerate() {
        let t = i as f32 / (SOUNDBOX_CURVE_POINTS - 1) as f32;
        let f = (log_min + (log_max - log_min) * t).exp();
        let h = soundbox_transfer_at_freq(
            f,
            has_soundbox,
            helmholtz_hz,
            helmholtz_q,
            top_plate_hz,
            body_mode_hz,
            bridge_hill_hz,
            bridge_hill_gain_db,
            dipole_cancel_hz,
            dipole_cancel_db,
            radiation_gain,
        );
        *slot = h;
        max_curve = max_curve.max(h);
    }
    for v in &mut soundbox_curve_norm {
        *v = (*v / max_curve).clamp(0.0, 1.0);
    }

    BowedStringPlotPreview {
        string_harmonics,
        radiated_harmonics,
        soundbox_curve_norm,
        f_min_n,
        f_max_n,
        regime_label,
    }
}

/// Computes cooperative harmonic weights (`H_1..H_10` for entrained bores, or `H_1..H_26` up to `28`
/// in the Fletcher sub-resonant autonomous flap-valve / Rosenberg saw-pulse regime, mirroring `windAcoustics.ts`).
#[allow(clippy::too_many_arguments)]
pub fn compute_wind_harmonic_spectrum(
    impedance_grid: Option<(&[f32], f32, f32)>,
    fundamental_hz: f32,
    first_bore_mode_hz: Option<f32>,
    embouchure_hz: f32,
    bell_cutoff_hz: f32,
    is_cylindrical_reed: bool,
    is_flute: bool,
    is_brass: bool,
    mute_factor: f32,
    breach_factor: f32,
) -> ([f32; MAX_WIND_PLOT_HARMONICS], usize, bool) {
    let f_bore1 = first_bore_mode_hz.unwrap_or(fundamental_hz).clamp(40.0, 4000.0);
    let emb_hz = embouchure_hz.clamp(16.0, 2400.0);
    let autonomous_flap = if is_brass {
        ((0.68 * f_bore1 - emb_hz) / (0.32 * f_bore1).max(10.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let is_flap = autonomous_flap > 0.2;

    let f0 = if is_flap {
        ((1.0 - autonomous_flap) * f_bore1 + autonomous_flap * emb_hz).clamp(20.0, 3500.0)
    } else {
        fundamental_hz.clamp(35.0, 3500.0)
    };
    let bell_cut = bell_cutoff_hz.clamp(420.0, 8000.0);
    let mute = mute_factor.clamp(0.0, 1.0);
    let breach = breach_factor.clamp(0.0, 1.0);

    let sample_grid = |freq: f32| -> Option<f32> {
        let (mags, f_min, f_step) = impedance_grid?;
        if mags.is_empty() || f_step <= 0.0 {
            return None;
        }
        let pos = ((freq - f_min) / f_step).clamp(0.0, (mags.len() - 1) as f32);
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(mags.len() - 1);
        let frac = pos - i0 as f32;
        Some(mags[i0] * (1.0 - frac) + mags[i1] * frac)
    };

    let n_harm = if is_flap { 26usize } else { 10usize };
    let z_fund = sample_grid(f0).unwrap_or(10.0).max(1.8);
    let spout_formant_hz = (f_bore1 * 0.78).clamp(420.0, 1350.0);

    let mut out = [0.0f32; MAX_WIND_PLOT_HARMONICS];
    let mut max_w = 1e-6f32;

    for n in 1..=n_harm {
        let nf = n as f32;
        let fn_hz = nf * f0;

        let w = if is_flap {
            // Rosenberg asymmetric mucosal/rubber relaxation sawtooth-pulse + spout formant boost
            let saw_pulse = nf.powf(-0.50) * (-0.0028 * (nf - 1.0) * (nf - 1.0)).exp();
            let df = (fn_hz - spout_formant_hz) / (spout_formant_hz * (0.48 + 0.25 * breach));
            let formant_boost = 1.0 + 1.6 * (-0.5 * df * df).exp();
            let zn = sample_grid(fn_hz.min(2290.0)).unwrap_or(2.5);
            let tmm_shape = 0.72 + 0.28 * (zn / 3.0).min(1.5);
            let mute_tilt = if mute > 0.02 {
                if n <= 2 {
                    1.0 - 0.55 * mute
                } else {
                    1.0 + 0.9 * mute * (-0.03 * (nf - 7.0) * (nf - 7.0)).exp()
                }
            } else {
                1.0
            };
            (saw_pulse * formant_boost * tmm_shape * mute_tilt).max(0.003)
        } else {
            let z_coop = if let Some(zn) = sample_grid(fn_hz) {
                (zn / z_fund.max(2.0)).min(1.45)
            } else if is_cylindrical_reed {
                if n % 2 == 1 {
                    1.0 / nf.sqrt()
                } else {
                    0.06
                }
            } else {
                1.0 / nf.powf(0.45)
            };

            let exciter_falloff = if is_flute {
                nf.powf(-1.85)
            } else if is_brass {
                (-0.085 * (nf - 1.0) * (nf - 1.0) / 0.85).exp()
            } else {
                nf.powf(-1.05)
            };

            let rad_hp = fn_hz / fn_hz.hypot(bell_cut * (0.48 - 0.15 * breach));
            let mute_tilt = if mute > 0.02 {
                if n == 1 {
                    1.0 - 0.52 * mute
                } else {
                    1.0 + mute * 1.15 * (-0.18 * (nf - 3.5) * (nf - 3.5)).exp()
                }
            } else {
                1.0
            };

            if n == 1 {
                mute_tilt.max(0.25)
            } else {
                exciter_falloff * (0.16 + 0.95 * z_coop) * (0.55 + 0.65 * rad_hp) * mute_tilt
            }
            .max(0.002)
        };

        out[n - 1] = w;
        max_w = max_w.max(w);
    }

    for w in &mut out[..n_harm] {
        *w /= max_w;
    }
    (out, n_harm, is_flap)
}

/// Backwards-compatible 10-harmonic helper for standard entrained wind bores.
pub fn compute_wind_harmonic_preview(
    impedance_grid: Option<(&[f32], f32, f32)>,
    fundamental_hz: f32,
    bell_cutoff_hz: f32,
    is_cylindrical_reed: bool,
    is_flute: bool,
    is_brass: bool,
    mute_factor: f32,
) -> [f32; 10] {
    let (full, _, _) = compute_wind_harmonic_spectrum(
        impedance_grid,
        fundamental_hz,
        Some(fundamental_hz),
        fundamental_hz,
        bell_cutoff_hz,
        is_cylindrical_reed,
        is_flute,
        is_brass,
        mute_factor,
        0.0,
    );
    let mut out = [0.0f32; 10];
    out.copy_from_slice(&full[..10]);
    out
}

pub fn show_acoustics_plot_card(
    ui: &mut Ui,
    data: &AcousticsPlotData<'_>,
    body_ir: Option<&DecimatedBodyIr>,
    plot_state: &mut AcousticsPlotState,
    card_height: f32,
    accent: Color32,
    neon_frame_tex: Option<egui::TextureId>,
) -> Option<PlotEditAction> {
    let show_ir_view = body_ir.is_some() && plot_state.main_tab == AcousticsMainTab::BodyIr;
    let mut edit_action: Option<PlotEditAction> = None;

    let card_resp = studio_card().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.set_min_height((card_height - 20.0).max(145.0));

        ui.horizontal(|ui| {
            let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
            ui.painter()
                .circle_filled(dot_rect.center(), 3.2, ACCENT_EMERALD);

            let title = if show_ir_view {
                "3D VIBRO-ACOUSTIC BODY IMPULSE RESPONSE"
            } else {
                match data {
                    AcousticsPlotData::Wind {
                        is_autonomous_flap: true,
                        ..
                    } => "FLAP-VALVE BORE & ROSENBERG SQUELCH",
                    AcousticsPlotData::Wind { .. } => "BORE IMPEDANCE Z_IN(f) & HARMONICS",
                    AcousticsPlotData::BowedString { .. } => {
                        "HELMHOLTZ STICK-SLIP & 3D SOUNDBOX"
                    }
                    AcousticsPlotData::Modal {
                        is_string: true, ..
                    } => "STRING HARMONIC & SOUNDBOX MODES",
                    AcousticsPlotData::Modal {
                        is_string: false, ..
                    } => "MODAL RESONATOR SPECTRUM",
                }
            };
            ui.label(
                RichText::new(title)
                    .font(FontId::new(10.5, FontFamily::Proportional))
                    .strong()
                    .color(TEXT_SECONDARY),
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;

                // Mini-tab toggle (`Spectrum` | `3D Body IR`) whenever preset carries a 3D `body_ir`!
                if body_ir.is_some() {
                    for (tab, lbl) in [
                        (AcousticsMainTab::BodyIr, "3D Body IR"),
                        (AcousticsMainTab::Spectrum, "Spectrum"),
                    ] {
                        let selected = plot_state.main_tab == tab;
                        let btn = egui::Button::new(
                            RichText::new(lbl)
                                .font(FontId::new(9.5, FontFamily::Monospace))
                                .color(if selected {
                                    ACCENT_EMERALD
                                } else {
                                    TEXT_MUTED
                                }),
                        )
                        .min_size(Vec2::new(58.0, 18.0));
                        if ui.add(btn).clicked() {
                            plot_state.main_tab = tab;
                        }
                    }
                }

                // Wind sub-tabs when viewing Spectrum on a WindBore preset
                if let (
                    false,
                    AcousticsPlotData::Wind {
                        harmonic_weights, ..
                    },
                ) = (show_ir_view, data)
                {
                    let harm_lbl = format!("H1..{}", harmonic_weights.len().max(10));
                    for (tab, lbl) in [
                        (WindPlotTab::HarmonicsOnly, harm_lbl.as_str()),
                        (WindPlotTab::ImpedanceOnly, "Z_in"),
                        (WindPlotTab::Split, "Split"),
                    ] {
                        let selected = plot_state.wind_tab == tab;
                        let btn = egui::Button::new(
                            RichText::new(lbl)
                                .font(FontId::new(9.0, FontFamily::Monospace))
                                .color(if selected { ACCENT_CYAN } else { TEXT_MUTED }),
                        )
                        .min_size(Vec2::new(34.0, 18.0));
                        if ui.add(btn).clicked() {
                            plot_state.wind_tab = tab;
                        }
                    }
                }
            });
        });

        ui.add_space(4.0);

        let plot_h = ui.available_height().max(112.0);
        let plot_w = ui.available_width().max(180.0);
        let (plot_rect, plot_resp) =
            ui.allocate_exact_size(Vec2::new(plot_w, plot_h), Sense::click_and_drag());

        let pointer_pos = plot_resp.interact_pointer_pos();
        let hover_pos = plot_resp.hover_pos();
        let drag_started = plot_resp.drag_started() || plot_resp.clicked();
        let is_dragging = plot_resp.dragged() || plot_resp.is_pointer_button_down_on();
        if !is_dragging && !drag_started {
            plot_state.active_drag = None;
        }

        if !ui.is_rect_visible(plot_rect) {
            return;
        }

        let painter = ui.painter_at(plot_rect);
        painter.rect_filled(plot_rect, CornerRadius::same(6), BG_CARD_INNER);
        painter.rect_stroke(
            plot_rect,
            CornerRadius::same(6),
            Stroke::new(1.0_f32, BORDER_SUBTLE),
            StrokeKind::Inside,
        );

        if let (true, Some(ir)) = (show_ir_view, body_ir) {
            draw_body_ir_waveform(&painter, plot_rect.shrink(8.0), ir);
            return;
        }

        match data {
            AcousticsPlotData::Wind {
                impedance_grid,
                resonant_modes_hz,
                mode_peaks,
                harmonic_weights,
                bell_cutoff_hz,
                fundamental_hz,
                is_autonomous_flap,
            } => match plot_state.wind_tab {
                WindPlotTab::Split => {
                    let split_x = plot_rect.left() + plot_rect.width() * 0.56;
                    let left_rect = Rect::from_min_max(
                        plot_rect.min,
                        Pos2::new(split_x - 3.0, plot_rect.bottom()),
                    );
                    let right_rect = Rect::from_min_max(
                        Pos2::new(split_x + 3.0, plot_rect.top()),
                        plot_rect.max,
                    );
                    painter.line_segment(
                        [
                            Pos2::new(split_x, plot_rect.top() + 6.0),
                            Pos2::new(split_x, plot_rect.bottom() - 6.0),
                        ],
                        Stroke::new(1.0_f32, BORDER_SUBTLE),
                    );
                    edit_action = draw_wind_impedance(
                        &painter,
                        left_rect.shrink(8.0),
                        *impedance_grid,
                        resonant_modes_hz,
                        mode_peaks,
                        *bell_cutoff_hz,
                        *fundamental_hz,
                        &mut plot_state.active_drag,
                        hover_pos,
                        pointer_pos,
                        drag_started,
                        is_dragging,
                    );
                    draw_harmonic_bars(
                        &painter,
                        right_rect.shrink(8.0),
                        harmonic_weights,
                        *is_autonomous_flap,
                    );
                }
                WindPlotTab::ImpedanceOnly => {
                    edit_action = draw_wind_impedance(
                        &painter,
                        plot_rect.shrink(8.0),
                        *impedance_grid,
                        resonant_modes_hz,
                        mode_peaks,
                        *bell_cutoff_hz,
                        *fundamental_hz,
                        &mut plot_state.active_drag,
                        hover_pos,
                        pointer_pos,
                        drag_started,
                        is_dragging,
                    );
                }
                WindPlotTab::HarmonicsOnly => {
                    draw_harmonic_bars(
                        &painter,
                        plot_rect.shrink(8.0),
                        harmonic_weights,
                        *is_autonomous_flap,
                    );
                }
            },
            AcousticsPlotData::BowedString {
                fundamental_hz,
                bow_beta,
                regime_label,
                string_harmonics,
                radiated_harmonics,
                soundbox_curve_norm,
                helmholtz_hz,
                top_plate_hz,
                bridge_hill_hz,
                dipole_cancel_hz,
                dipole_cancel_db,
            } => {
                edit_action = draw_bowed_string_spectrum(
                    &painter,
                    plot_rect.shrink(8.0),
                    *fundamental_hz,
                    *bow_beta,
                    regime_label,
                    string_harmonics,
                    radiated_harmonics,
                    soundbox_curve_norm,
                    *helmholtz_hz,
                    *top_plate_hz,
                    *bridge_hill_hz,
                    *dipole_cancel_hz,
                    *dipole_cancel_db,
                    &mut plot_state.active_drag,
                    hover_pos,
                    pointer_pos,
                    drag_started,
                    is_dragging,
                );
            }
            AcousticsPlotData::Modal {
                modes,
                fundamental_hz,
                helmholtz_hz,
                top_plate_hz,
                quality_q,
                ..
            } => {
                edit_action = draw_modal_spectrum(
                    &painter,
                    plot_rect.shrink(8.0),
                    modes,
                    *fundamental_hz,
                    *helmholtz_hz,
                    *top_plate_hz,
                    *quality_q,
                    &mut plot_state.active_drag,
                    hover_pos,
                    pointer_pos,
                    drag_started,
                    is_dragging,
                );
            }
        }
    });

    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        card_resp.response.rect,
        11,
        accent,
        0.30,
    );

    edit_action
}

fn draw_body_ir_waveform(painter: &egui::Painter, rect: Rect, ir: &DecimatedBodyIr) {
    if rect.width() < 24.0 || rect.height() < 24.0 {
        return;
    }

    painter.text(
        Pos2::new(rect.left(), rect.top()),
        Align2::LEFT_TOP,
        format!(
            "3D FDTD ir[t] · {} taps @ {:.1} kHz ({:.1} ms)",
            ir.tap_count,
            ir.sample_rate as f32 * 0.001,
            ir.duration_ms
        ),
        FontId::new(9.5, FontFamily::Monospace),
        TEXT_MUTED,
    );
    painter.text(
        Pos2::new(rect.right(), rect.top()),
        Align2::RIGHT_TOP,
        format!("Rad Gain {:.2}×", ir.radiation_gain),
        FontId::new(9.5, FontFamily::Monospace),
        ACCENT_EMERALD,
    );

    let inner = Rect::from_min_max(
        Pos2::new(rect.left(), rect.top() + 14.0),
        Pos2::new(rect.right(), rect.bottom() - 13.0),
    );
    let cy = inner.center().y;
    let half_h = (inner.height() * 0.46).max(6.0);

    // Subtle vertical time markers (`0`, `20`, `40`, `60`, `85.3 ms`)
    let dur = ir.duration_ms.max(1.0);
    for t_ms in [20.0_f32, 40.0, 60.0, 80.0] {
        if t_ms < dur * 0.96 {
            let tx = t_ms / dur;
            let x = egui::lerp(inner.left()..=inner.right(), tx);
            painter.line_segment(
                [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(34, 46, 68, 120)),
            );
            painter.text(
                Pos2::new(x, rect.bottom()),
                Align2::CENTER_BOTTOM,
                format!("{t_ms:.0}ms"),
                FontId::new(8.5, FontFamily::Monospace),
                TEXT_MUTED,
            );
        }
    }

    // Zero-crossing horizontal axis
    painter.line_segment(
        [Pos2::new(inner.left(), cy), Pos2::new(inner.right(), cy)],
        Stroke::new(1.0_f32, BORDER_SUBTLE),
    );

    let n = ir.bins.len();
    if n > 0 {
        let mut upper_pts = Vec::with_capacity(n);
        let mut lower_pts = Vec::with_capacity(n);
        for (i, &(lo, hi)) in ir.bins.iter().enumerate() {
            let t = if n <= 1 {
                0.0
            } else {
                i as f32 / (n - 1) as f32
            };
            let x = egui::lerp(inner.left()..=inner.right(), t);
            let y_top = cy - hi.clamp(-1.0, 1.0) * half_h;
            let y_bot = cy - lo.clamp(-1.0, 1.0) * half_h;
            painter.line_segment(
                [
                    Pos2::new(x, y_top),
                    Pos2::new(x, y_bot.max(y_top + 1.0)),
                ],
                Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 135)),
            );
            upper_pts.push(Pos2::new(x, y_top));
            lower_pts.push(Pos2::new(x, y_bot));
        }
        painter.add(Shape::line(upper_pts, Stroke::new(1.3_f32, ACCENT_CYAN)));
        painter.add(Shape::line(
            lower_pts,
            Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(16, 185, 129, 175)),
        ));

        // Initial bridge/shell excitation impulse marker at t = 0
        draw_dashed_vline(painter, inner.left(), inner.top(), inner.bottom(), ACCENT_AMBER);
    }

    painter.text(
        Pos2::new(rect.left(), rect.bottom()),
        Align2::LEFT_BOTTOM,
        "0 ms",
        FontId::new(8.5, FontFamily::Monospace),
        TEXT_MUTED,
    );
    painter.text(
        Pos2::new(rect.right(), rect.bottom()),
        Align2::RIGHT_BOTTOM,
        format!("{:.1} ms", ir.duration_ms),
        FontId::new(8.5, FontFamily::Monospace),
        TEXT_MUTED,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_bowed_string_spectrum(
    painter: &egui::Painter,
    rect: Rect,
    fundamental_hz: f32,
    bow_beta: f32,
    regime_label: &str,
    string_harmonics: &[f32; BOWED_HARMONIC_COUNT],
    radiated_harmonics: &[f32; BOWED_HARMONIC_COUNT],
    soundbox_curve_norm: &[f32; SOUNDBOX_CURVE_POINTS],
    helmholtz_hz: Option<f32>,
    top_plate_hz: Option<f32>,
    bridge_hill_hz: Option<f32>,
    dipole_cancel_hz: Option<f32>,
    dipole_cancel_db: f32,
    active_drag: &mut Option<PlotDragTarget>,
    hover_pos: Option<Pos2>,
    pointer_pos: Option<Pos2>,
    drag_started: bool,
    is_dragging: bool,
) -> Option<PlotEditAction> {
    if rect.width() < 24.0 || rect.height() < 24.0 {
        return None;
    }

    painter.text(
        Pos2::new(rect.left(), rect.top()),
        Align2::LEFT_TOP,
        format!(
            "24 Harmonics · f0={:.1}Hz · β={:.3} ({}) · Drag nodes to sculpt",
            fundamental_hz, bow_beta, regime_label
        ),
        FontId::new(9.0, FontFamily::Monospace),
        TEXT_MUTED,
    );

    let inner = Rect::from_min_max(
        Pos2::new(rect.left(), rect.top() + 15.0),
        Pos2::new(rect.right(), rect.bottom() - 13.0),
    );

    let log_min = BOWED_LOG_F_MIN_HZ.ln();
    let log_max = BOWED_LOG_F_MAX_HZ.ln();
    let map_freq_x = |f: f32| -> f32 {
        let t = ((f.clamp(BOWED_LOG_F_MIN_HZ, BOWED_LOG_F_MAX_HZ).ln() - log_min)
            / (log_max - log_min))
            .clamp(0.0, 1.0);
        egui::lerp(inner.left()..=inner.right(), t)
    };
    let unmap_x_freq = |x: f32| -> f32 {
        let t = ((x - inner.left()) / inner.width().max(1.0)).clamp(0.0, 1.0);
        (log_min + t * (log_max - log_min)).exp()
    };
    let sample_curve_y = |f: f32| -> f32 {
        let t = ((f.clamp(BOWED_LOG_F_MIN_HZ, BOWED_LOG_F_MAX_HZ).ln() - log_min)
            / (log_max - log_min))
            .clamp(0.0, 1.0);
        let idx = ((t * (SOUNDBOX_CURVE_POINTS - 1) as f32).round() as usize)
            .min(SOUNDBOX_CURVE_POINTS - 1);
        inner.bottom() - soundbox_curve_norm[idx].clamp(0.0, 1.0) * (inner.height() * 0.90)
    };

    // Build draggable handle descriptors for the 4 soundbox resonances
    let mut handles: Vec<(PlotDragTarget, Pos2, Color32)> = Vec::with_capacity(4);
    if let Some(fh) = helmholtz_hz.filter(|&f| f >= BOWED_LOG_F_MIN_HZ) {
        handles.push((PlotDragTarget::BowedHelmholtz, Pos2::new(map_freq_x(fh), sample_curve_y(fh)), ACCENT_VIOLET));
    }
    if let Some(ft) = top_plate_hz.filter(|&f| f >= BOWED_LOG_F_MIN_HZ) {
        handles.push((PlotDragTarget::BowedTopPlate, Pos2::new(map_freq_x(ft), sample_curve_y(ft)), ACCENT_AMBER));
    }
    if let Some(fdip) = dipole_cancel_hz.filter(|&f| f >= 120.0) {
        handles.push((PlotDragTarget::BowedDipole, Pos2::new(map_freq_x(fdip), sample_curve_y(fdip)), ACCENT_ROSE));
    }
    if let Some(fbh) = bridge_hill_hz.filter(|&f| f >= 200.0) {
        handles.push((PlotDragTarget::BowedBridgeHill, Pos2::new(map_freq_x(fbh), sample_curve_y(fbh)), ACCENT_EMERALD));
    }

    if drag_started {
        if let Some(p) = pointer_pos {
            if inner.expand(12.0).contains(p) {
                let mut best: Option<(PlotDragTarget, f32)> = None;
                for &(tgt, pos, _) in &handles {
                    let d = pos.distance(p);
                    if d <= 22.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                        best = Some((tgt, d));
                    }
                }
                if let Some((tgt, _)) = best {
                    *active_drag = Some(tgt);
                }
            }
        }
    }

    let mut edit_action = None;
    if is_dragging {
        if let (Some(tgt), Some(p)) = (*active_drag, pointer_pos) {
            let y_norm = ((inner.bottom() - p.y) / inner.height().max(1.0)).clamp(0.0, 1.0);
            let f = unmap_x_freq(p.x);
            edit_action = match tgt {
                PlotDragTarget::BowedHelmholtz => Some(PlotEditAction::SetBowedHelmholtz {
                    freq_hz: f.clamp(45.0, 320.0),
                    q: (3.0 + y_norm * 18.0).clamp(3.0, 22.0),
                }),
                PlotDragTarget::BowedTopPlate => {
                    Some(PlotEditAction::SetBowedTopPlateHz(f.clamp(90.0, 680.0)))
                }
                PlotDragTarget::BowedDipole => Some(PlotEditAction::SetBowedDipole {
                    freq_hz: f.clamp(220.0, 2400.0),
                    dip_db: ((1.0 - y_norm) * 14.0).clamp(0.5, 14.0),
                }),
                PlotDragTarget::BowedBridgeHill => Some(PlotEditAction::SetBowedBridgeHill {
                    freq_hz: f.clamp(750.0, 5200.0),
                    gain_db: (y_norm * 14.0).clamp(0.5, 14.0),
                }),
                _ => None,
            };
        }
    }

    painter.line_segment(
        [
            Pos2::new(inner.left(), inner.bottom()),
            Pos2::new(inner.right(), inner.bottom()),
        ],
        Stroke::new(1.0_f32, BORDER_SUBTLE),
    );

    // 1. Coupled 3D Soundbox response curve (`f_H`, `f_top`, dipole valley, `f_BH` bridge hill)
    let mut curve_pts = Vec::with_capacity(SOUNDBOX_CURVE_POINTS);
    for (i, &norm_h) in soundbox_curve_norm.iter().enumerate() {
        let t = i as f32 / (SOUNDBOX_CURVE_POINTS - 1) as f32;
        let x = egui::lerp(inner.left()..=inner.right(), t);
        let y = inner.bottom() - norm_h.clamp(0.0, 1.0) * (inner.height() * 0.90);
        curve_pts.push(Pos2::new(x, y));
        if i % 3 == 0 {
            painter.line_segment(
                [Pos2::new(x, inner.bottom()), Pos2::new(x, y)],
                Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(245, 158, 11, 22)),
            );
        }
    }
    paint_neon_polyline(painter, curve_pts, ACCENT_AMBER, 1.8);

    // 2. Structural & cavity resonance markers
    if let Some(fh) = helmholtz_hz.filter(|&f| f >= BOWED_LOG_F_MIN_HZ) {
        let x = map_freq_x(fh);
        draw_dashed_vline(painter, x, inner.top(), inner.bottom(), ACCENT_VIOLET);
        painter.text(
            Pos2::new((x + 2.5).min(inner.right() - 34.0), inner.top()),
            Align2::LEFT_TOP,
            format!("f_H {:.0}", fh),
            FontId::new(8.2, FontFamily::Monospace),
            ACCENT_VIOLET,
        );
    }
    if let Some(ft) = top_plate_hz.filter(|&f| f >= BOWED_LOG_F_MIN_HZ) {
        let x = map_freq_x(ft);
        draw_dashed_vline(painter, x, inner.top(), inner.bottom(), ACCENT_AMBER);
        painter.text(
            Pos2::new((x + 2.5).min(inner.right() - 40.0), inner.top() + 10.0),
            Align2::LEFT_TOP,
            format!("f_top {:.0}", ft),
            FontId::new(8.2, FontFamily::Monospace),
            ACCENT_AMBER,
        );
    }
    if let Some(fdip) = dipole_cancel_hz.filter(|&f| f >= 120.0 && dipole_cancel_db.abs() >= 0.5) {
        let x = map_freq_x(fdip);
        draw_dashed_vline(painter, x, inner.top() + 18.0, inner.bottom(), ACCENT_ROSE);
        painter.text(
            Pos2::new((x + 2.5).min(inner.right() - 38.0), inner.bottom() - 12.0),
            Align2::LEFT_BOTTOM,
            format!("dip {:.0}", fdip),
            FontId::new(8.0, FontFamily::Monospace),
            ACCENT_ROSE,
        );
    }
    if let Some(fbh) = bridge_hill_hz.filter(|&f| f >= 200.0) {
        let x = map_freq_x(fbh);
        draw_dashed_vline(painter, x, inner.top(), inner.bottom(), ACCENT_EMERALD);
        painter.text(
            Pos2::new((x + 2.5).min(inner.right() - 46.0), inner.top()),
            Align2::LEFT_TOP,
            format!("f_BH {:.1}k", fbh * 0.001),
            FontId::new(8.2, FontFamily::Monospace),
            ACCENT_EMERALD,
        );
    }

    // 3. 24 Helmholtz stick-slip string harmonics (ghost wire stem + bright coupled stem)
    for n in 1..=BOWED_HARMONIC_COUNT {
        let fn_hz = (n as f32) * fundamental_hz;
        if !(BOWED_LOG_F_MIN_HZ..=BOWED_LOG_F_MAX_HZ).contains(&fn_hz) {
            continue;
        }
        let x = map_freq_x(fn_hz);
        let pure_g = string_harmonics[n - 1].clamp(0.0, 1.0);
        let rad_g = radiated_harmonics[n - 1].clamp(0.0, 1.0);

        let y_pure = inner.bottom() - pure_g * inner.height();
        let y_rad = inner.bottom() - rad_g * inner.height();

        // Subtle pure stick-slip string guide stem
        painter.line_segment(
            [Pos2::new(x, inner.bottom()), Pos2::new(x, y_pure)],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(148, 163, 184, 60)),
        );

        let col = if n == 1 {
            ACCENT_EMERALD
        } else {
            ACCENT_CYAN
        };
        painter.line_segment(
            [Pos2::new(x, inner.bottom()), Pos2::new(x, y_rad)],
            Stroke::new(1.9_f32, col),
        );
        painter.circle_filled(Pos2::new(x, y_rad), if n == 1 { 3.0 } else { 2.2 }, col);
    }

    // Paint draggable neon node handles on the soundbox curve
    for &(tgt, pos, col) in &handles {
        let hovered = hover_pos.map(|p| p.distance(pos) <= 14.0).unwrap_or(false);
        let dragged = *active_drag == Some(tgt);
        let r = if dragged {
            6.2
        } else if hovered {
            5.4
        } else {
            4.2
        };
        paint_neon_circle_glow(painter, pos, r, col, if dragged || hovered { 1.1 } else { 0.55 });
        painter.circle_filled(pos, r, col);
        painter.circle_stroke(
            pos,
            r,
            Stroke::new(
                if dragged || hovered { 1.8_f32 } else { 1.1_f32 },
                Color32::WHITE,
            ),
        );
    }

    for (f_lbl, txt) in [
        (65.4, "C2"),
        (200.0, "200Hz"),
        (1000.0, "1kHz"),
        (5000.0, "5kHz"),
    ] {
        let x = map_freq_x(f_lbl);
        painter.text(
            Pos2::new(x, rect.bottom()),
            Align2::CENTER_BOTTOM,
            txt,
            FontId::new(8.5, FontFamily::Monospace),
            TEXT_PRIMARY.gamma_multiply(0.55),
        );
    }

    edit_action
}

#[allow(clippy::too_many_arguments)]
fn draw_wind_impedance(
    painter: &egui::Painter,
    rect: Rect,
    impedance_grid: Option<(&[f32], f32, f32)>,
    resonant_modes_hz: &[f32],
    mode_peaks: &[f32],
    bell_cutoff_hz: f32,
    fundamental_hz: f32,
    active_drag: &mut Option<PlotDragTarget>,
    hover_pos: Option<Pos2>,
    pointer_pos: Option<Pos2>,
    drag_started: bool,
    is_dragging: bool,
) -> Option<PlotEditAction> {
    if rect.width() < 24.0 || rect.height() < 24.0 {
        return None;
    }
    let plot_bottom = rect.bottom() - 13.0;
    let plot_top = rect.top() + 12.0;
    let inner = Rect::from_min_max(
        Pos2::new(rect.left(), plot_top),
        Pos2::new(rect.right(), plot_bottom),
    );

    let f_min = impedance_grid
        .map(|(_, f0, _)| f0)
        .unwrap_or(50.0)
        .max(20.0);
    let f_max = impedance_grid
        .and_then(|(mags, f0, step)| {
            if mags.len() > 1 {
                Some(f0 + step * (mags.len() - 1) as f32)
            } else {
                None
            }
        })
        .unwrap_or_else(|| {
            (bell_cutoff_hz * 1.6)
                .max(fundamental_hz * 8.0)
                .clamp(1800.0, 4500.0)
        });

    const N_PTS: usize = 96;
    let mut vals = [0.0f32; N_PTS];
    let mut max_z = 2.0f32;

    for (i, slot) in vals.iter_mut().enumerate() {
        let t = i as f32 / (N_PTS - 1) as f32;
        let f = f_min + (f_max - f_min) * t;
        let z = if let Some((mags, g_min, g_step)) = impedance_grid {
            if !mags.is_empty() && g_step > 0.0 {
                let pos = ((f - g_min) / g_step).clamp(0.0, (mags.len() - 1) as f32);
                let i0 = pos.floor() as usize;
                let i1 = (i0 + 1).min(mags.len() - 1);
                let frac = pos - i0 as f32;
                mags[i0] * (1.0 - frac) + mags[i1] * frac
            } else {
                1.0
            }
        } else {
            let mut acc = 0.8f32;
            for (idx, &mf) in resonant_modes_hz.iter().enumerate() {
                let pk = mode_peaks
                    .get(idx)
                    .copied()
                    .unwrap_or(9.0 / (idx as f32 + 1.0).sqrt());
                let bw = (mf * 0.045).max(18.0);
                let df = (f - mf) / bw;
                acc += pk / (1.0 + df * df);
            }
            if f > bell_cutoff_hz {
                acc *= (bell_cutoff_hz / f).powf(0.85);
            }
            acc
        };
        max_z = max_z.max(z);
        *slot = z;
    }

    // Interactive hit-testing for draggable `f_c` Bell Cutoff handle OR direct impedance curve sculpting
    let cut_tx = ((bell_cutoff_hz - f_min) / (f_max - f_min).max(1.0)).clamp(0.0, 1.0);
    let x_cut_handle = egui::lerp(inner.left()..=inner.right(), cut_tx);
    let cut_handle_pos = Pos2::new(x_cut_handle, inner.top() + 18.0);

    if drag_started {
        if let Some(p) = pointer_pos {
            if inner.expand(10.0).contains(p) {
                if (p.x - x_cut_handle).abs() <= 14.0 {
                    *active_drag = Some(PlotDragTarget::WindBellCutoff);
                } else {
                    *active_drag = Some(PlotDragTarget::WindImpedanceCurve);
                }
            }
        }
    }

    let mut edit_action = None;
    if is_dragging {
        if let (Some(tgt), Some(p)) = (*active_drag, pointer_pos) {
            let tx = ((p.x - inner.left()) / inner.width().max(1.0)).clamp(0.0, 1.0);
            let f_ptr = f_min + tx * (f_max - f_min);
            match tgt {
                PlotDragTarget::WindBellCutoff => {
                    edit_action = Some(PlotEditAction::SetWindBellCutoffHz(
                        f_ptr.clamp(380.0, 7500.0),
                    ));
                }
                PlotDragTarget::WindImpedanceCurve => {
                    let y_norm =
                        ((inner.bottom() - p.y) / inner.height().max(1.0)).clamp(0.04, 1.15);
                    edit_action = Some(PlotEditAction::SculptWindImpedance {
                        freq_hz: f_ptr.clamp(f_min, f_max),
                        target_peak_ratio: y_norm,
                    });
                }
                _ => {}
            }
        }
    }

    // Bell cutoff vertical marker + draggable glowing amber handle
    if bell_cutoff_hz >= f_min && bell_cutoff_hz <= f_max {
        let cut_hovered = hover_pos
            .map(|p| inner.expand(6.0).contains(p) && (p.x - x_cut_handle).abs() <= 14.0)
            .unwrap_or(false);
        let cut_dragged = *active_drag == Some(PlotDragTarget::WindBellCutoff);
        draw_dashed_vline(painter, x_cut_handle, inner.top(), inner.bottom(), ACCENT_AMBER);
        let hr = if cut_dragged {
            6.0
        } else if cut_hovered {
            5.2
        } else {
            4.0
        };
        paint_neon_circle_glow(
            painter,
            cut_handle_pos,
            hr,
            ACCENT_AMBER,
            if cut_dragged || cut_hovered { 1.1 } else { 0.55 },
        );
        painter.circle_filled(cut_handle_pos, hr, ACCENT_AMBER);
        painter.circle_stroke(
            cut_handle_pos,
            hr,
            Stroke::new(1.4_f32, Color32::WHITE),
        );
        painter.text(
            Pos2::new(
                (x_cut_handle + 6.0).min(inner.right() - 48.0),
                inner.top() + 1.0,
            ),
            Align2::LEFT_TOP,
            format!("f_c {:.0}Hz", bell_cutoff_hz),
            FontId::new(8.8, FontFamily::Monospace),
            ACCENT_AMBER,
        );
    }

    // Impedance curve polyline + subtle vertical fill lines
    let mut curve_pts = Vec::with_capacity(N_PTS);
    for (i, &z) in vals.iter().enumerate() {
        let t = i as f32 / (N_PTS - 1) as f32;
        let x = egui::lerp(inner.left()..=inner.right(), t);
        let norm_y = (z / max_z).clamp(0.0, 1.0);
        let y = inner.bottom() - norm_y * inner.height();
        curve_pts.push(Pos2::new(x, y));
        if i % 2 == 0 {
            painter.line_segment(
                [Pos2::new(x, inner.bottom()), Pos2::new(x, y)],
                Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 28)),
            );
        }
    }
    paint_neon_polyline(painter, curve_pts, ACCENT_CYAN, 1.8);

    // Highlight first 5 resonant mode dots
    for (idx, &mf) in resonant_modes_hz.iter().take(5).enumerate() {
        if mf >= f_min && mf <= f_max {
            let tx = (mf - f_min) / (f_max - f_min);
            let x = egui::lerp(inner.left()..=inner.right(), tx);
            let sample_idx = ((tx * (N_PTS - 1) as f32).round() as usize).min(N_PTS - 1);
            let norm_y = (vals[sample_idx] / max_z).clamp(0.0, 1.0);
            let y = inner.bottom() - norm_y * inner.height();
            painter.circle_filled(
                Pos2::new(x, y),
                if idx == 0 { 3.4 } else { 2.5 },
                ACCENT_EMERALD,
            );
        }
    }

    painter.text(
        Pos2::new(rect.left(), rect.top()),
        Align2::LEFT_TOP,
        "|Z_in(f)| / Z_0 · Drag curve / f_c",
        FontId::new(9.0, FontFamily::Monospace),
        TEXT_MUTED,
    );
    painter.text(
        Pos2::new(rect.left(), rect.bottom()),
        Align2::LEFT_BOTTOM,
        format!("{:.0} Hz", f_min),
        FontId::new(9.0, FontFamily::Monospace),
        TEXT_MUTED,
    );
    painter.text(
        Pos2::new(rect.right(), rect.bottom()),
        Align2::RIGHT_BOTTOM,
        format!("{:.1} kHz", f_max * 0.001),
        FontId::new(9.0, FontFamily::Monospace),
        TEXT_MUTED,
    );

    edit_action
}

fn draw_harmonic_bars(
    painter: &egui::Painter,
    rect: Rect,
    weights: &[f32],
    is_autonomous_flap: bool,
) {
    if rect.width() < 24.0 || rect.height() < 24.0 || weights.is_empty() {
        return;
    }
    let count = weights.len().min(MAX_WIND_PLOT_HARMONICS);
    let heading = if is_autonomous_flap || count > 10 {
        format!("Saw-Pulse H1..H{count}")
    } else {
        format!("Harmonics H1..H{count}")
    };
    painter.text(
        Pos2::new(rect.left(), rect.top()),
        Align2::LEFT_TOP,
        heading,
        FontId::new(9.5, FontFamily::Monospace),
        TEXT_MUTED,
    );

    let inner = Rect::from_min_max(
        Pos2::new(rect.left(), rect.top() + 14.0),
        Pos2::new(rect.right(), rect.bottom() - 13.0),
    );
    let slot_w = inner.width() / (count as f32);
    let bar_w = (slot_w * 0.68).clamp(2.0, 18.0);
    let radius = if bar_w >= 5.0 { 2 } else { 1 };

    for (i, &w) in weights.iter().take(count).enumerate() {
        let norm = w.clamp(0.0, 1.0);
        let cx = inner.left() + slot_w * (i as f32 + 0.5);
        let h = (norm * inner.height()).max(2.0);
        let bar_rect = Rect::from_min_max(
            Pos2::new(cx - bar_w * 0.5, inner.bottom() - h),
            Pos2::new(cx + bar_w * 0.5, inner.bottom()),
        );
        let col = if i == 0 {
            ACCENT_EMERALD
        } else if is_autonomous_flap {
            if i % 2 == 0 {
                ACCENT_ROSE
            } else {
                ACCENT_AMBER
            }
        } else if i % 2 == 0 {
            ACCENT_CYAN
        } else {
            ACCENT_AMBER
        };
        painter.rect_filled(bar_rect, CornerRadius::same(radius), col);

        let n = i + 1;
        let show_tick = if count <= 10 {
            n <= 5 || n == count
        } else {
            n == 1 || n == 8 || n == 16 || n == count
        };
        if show_tick {
            painter.text(
                Pos2::new(cx, rect.bottom()),
                Align2::CENTER_BOTTOM,
                format!("{n}"),
                FontId::new(8.2, FontFamily::Monospace),
                TEXT_MUTED,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_modal_spectrum(
    painter: &egui::Painter,
    rect: Rect,
    modes: &[(f32, f32, f32)],
    fundamental_hz: f32,
    helmholtz_hz: Option<f32>,
    top_plate_hz: Option<f32>,
    quality_q: f32,
    active_drag: &mut Option<PlotDragTarget>,
    hover_pos: Option<Pos2>,
    pointer_pos: Option<Pos2>,
    drag_started: bool,
    is_dragging: bool,
) -> Option<PlotEditAction> {
    if rect.width() < 24.0 || rect.height() < 24.0 {
        return None;
    }

    painter.text(
        Pos2::new(rect.left(), rect.top()),
        Align2::LEFT_TOP,
        format!(
            "Modes ({}) · f0 = {:.1} Hz · Q = {:.0} · Drag modes to sculpt",
            modes.len(),
            fundamental_hz,
            quality_q
        ),
        FontId::new(9.0, FontFamily::Monospace),
        TEXT_MUTED,
    );

    let inner = Rect::from_min_max(
        Pos2::new(rect.left(), rect.top() + 15.0),
        Pos2::new(rect.right(), rect.bottom() - 13.0),
    );

    let log_min = 40.0f32.ln();
    let log_max = 14000.0f32.ln();
    let map_freq_x = |f: f32| -> f32 {
        let t = ((f.clamp(40.0, 14000.0).ln() - log_min) / (log_max - log_min)).clamp(0.0, 1.0);
        egui::lerp(inner.left()..=inner.right(), t)
    };
    let unmap_x_freq = |x: f32| -> f32 {
        let t = ((x - inner.left()) / inner.width().max(1.0)).clamp(0.0, 1.0);
        (log_min + t * (log_max - log_min)).exp()
    };

    let max_gain = modes.iter().map(|m| m.1).fold(0.05f32, f32::max).max(1.0);
    let max_decay = modes.iter().map(|m| m.2).fold(0.2f32, f32::max);

    // Hit-test draggable mode stem caps + optional f_H / f_top handles
    if drag_started {
        if let Some(p) = pointer_pos {
            if inner.expand(12.0).contains(p) {
                let mut best: Option<(PlotDragTarget, f32)> = None;
                for (idx, &(freq_hz, gain, _)) in modes.iter().enumerate() {
                    let pos = Pos2::new(
                        map_freq_x(freq_hz),
                        inner.bottom() - (gain / max_gain).clamp(0.04, 1.0) * inner.height(),
                    );
                    let d = pos.distance(p);
                    if d <= 18.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                        best = Some((PlotDragTarget::ModalMode(idx), d));
                    }
                }
                if best.is_none() {
                    if let Some(fh) = helmholtz_hz.filter(|&f| f > 25.0) {
                        let d = (p.x - map_freq_x(fh)).abs();
                        if d <= 12.0 {
                            best = Some((PlotDragTarget::ModalHelmholtz, d));
                        }
                    }
                }
                if best.is_none() {
                    if let Some(ft) = top_plate_hz.filter(|&f| f > 25.0) {
                        let d = (p.x - map_freq_x(ft)).abs();
                        if d <= 12.0 {
                            best = Some((PlotDragTarget::ModalTopPlate, d));
                        }
                    }
                }
                if let Some((tgt, _)) = best {
                    *active_drag = Some(tgt);
                }
            }
        }
    }

    let mut edit_action = None;
    if is_dragging {
        if let (Some(tgt), Some(p)) = (*active_drag, pointer_pos) {
            let f = unmap_x_freq(p.x);
            let y_norm = ((inner.bottom() - p.y) / inner.height().max(1.0)).clamp(0.03, 1.0);
            edit_action = match tgt {
                PlotDragTarget::ModalMode(index) => Some(PlotEditAction::EditModalMode {
                    index,
                    freq_hz: f.clamp(45.0, 12_000.0),
                    gain: (y_norm * max_gain).clamp(0.03, 1.5),
                }),
                PlotDragTarget::ModalHelmholtz => {
                    Some(PlotEditAction::SetModalHelmholtzHz(f.clamp(45.0, 420.0)))
                }
                PlotDragTarget::ModalTopPlate => {
                    Some(PlotEditAction::SetModalTopPlateHz(f.clamp(90.0, 900.0)))
                }
                _ => None,
            };
        }
    }

    // Baseline
    painter.line_segment(
        [
            Pos2::new(inner.left(), inner.bottom()),
            Pos2::new(inner.right(), inner.bottom()),
        ],
        Stroke::new(1.0_f32, BORDER_SUBTLE),
    );

    // Optional coupled soundbox resonances
    if let Some(fh) = helmholtz_hz.filter(|&f| f > 25.0) {
        let x = map_freq_x(fh);
        draw_dashed_vline(painter, x, inner.top(), inner.bottom(), ACCENT_VIOLET);
        painter.circle_filled(Pos2::new(x, inner.top() + 8.0), 3.6, ACCENT_VIOLET);
        painter.text(
            Pos2::new(x + 5.0, inner.top()),
            Align2::LEFT_TOP,
            format!("f_H {:.0}", fh),
            FontId::new(8.5, FontFamily::Monospace),
            ACCENT_VIOLET,
        );
    }
    if let Some(ft) = top_plate_hz.filter(|&f| f > 25.0) {
        let x = map_freq_x(ft);
        draw_dashed_vline(painter, x, inner.top(), inner.bottom(), ACCENT_AMBER);
        painter.circle_filled(Pos2::new(x, inner.top() + 18.0), 3.6, ACCENT_AMBER);
        painter.text(
            Pos2::new(x + 5.0, inner.top() + 10.0),
            Align2::LEFT_TOP,
            format!("f_top {:.0}", ft),
            FontId::new(8.5, FontFamily::Monospace),
            ACCENT_AMBER,
        );
    }

    for (idx, &(freq_hz, gain, decay_sec)) in modes.iter().enumerate() {
        let x = map_freq_x(freq_hz);
        let norm_g = (gain / max_gain).clamp(0.04, 1.0);
        let y = inner.bottom() - norm_g * inner.height();
        let pos = Pos2::new(x, y);
        let sustain_t = (decay_sec / max_decay).clamp(0.0, 1.0);
        let col = if idx == 0 {
            ACCENT_EMERALD
        } else if sustain_t > 0.55 {
            ACCENT_CYAN
        } else {
            ACCENT_AMBER
        };

        let hovered = hover_pos.map(|p| p.distance(pos) <= 12.0).unwrap_or(false);
        let dragged = *active_drag == Some(PlotDragTarget::ModalMode(idx));
        let r = if dragged {
            5.8
        } else if hovered {
            4.8
        } else {
            3.6
        };

        painter.line_segment(
            [Pos2::new(x, inner.bottom()), pos],
            Stroke::new(7.0_f32, with_alpha(col, 32)),
        );
        painter.line_segment(
            [Pos2::new(x, inner.bottom()), pos],
            Stroke::new(if dragged || hovered { 2.8_f32 } else { 2.2_f32 }, col),
        );
        if dragged || hovered {
            paint_neon_circle_glow(painter, pos, r, col, 1.0);
        }
        painter.circle_filled(pos, r, col);
        painter.circle_stroke(
            pos,
            r,
            Stroke::new(if dragged || hovered { 1.5_f32 } else { 0.8_f32 }, with_alpha(Color32::WHITE, 210)),
        );
    }

    for (f_lbl, txt) in [(100.0, "100Hz"), (1000.0, "1kHz"), (10000.0, "10kHz")] {
        let x = map_freq_x(f_lbl);
        painter.text(
            Pos2::new(x, rect.bottom()),
            Align2::CENTER_BOTTOM,
            txt,
            FontId::new(8.5, FontFamily::Monospace),
            TEXT_PRIMARY.gamma_multiply(0.55),
        );
    }

    edit_action
}

fn draw_dashed_vline(painter: &egui::Painter, x: f32, y0: f32, y1: f32, color: Color32) {
    let dash = 4.0;
    let gap = 3.5;
    let mut y = y0;
    let stroke = Stroke::new(1.1_f32, color);
    while y < y1 {
        let yn = (y + dash).min(y1);
        painter.line_segment([Pos2::new(x, y), Pos2::new(x, yn)], stroke);
        y += dash + gap;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimates_4096_tap_48khz_3d_body_ir_waveform_preserving_peaks_and_duration() {
        let mut ir = vec![0.0_f32; 4096];
        for (i, s) in ir.iter_mut().enumerate() {
            let t = i as f32 / 48_000.0;
            *s = 0.45 * (-t * 42.0).exp() * (2.0 * std::f32::consts::PI * 195.0 * t).sin();
        }
        ir[6] = 0.85; // Sharp initial bridge impulse peak
        ir[19] = -0.68;

        let dec = decimate_body_ir_waveform(&ir, 48_000, 1.24, BODY_IR_PLOT_BINS)
            .expect("4096-tap IR should decimate");
        assert_eq!(dec.tap_count, 4096);
        assert_eq!(dec.sample_rate, 48_000);
        assert!((dec.duration_ms - 85.333).abs() < 0.05);
        assert!((dec.radiation_gain - 1.24).abs() < 1e-5);
        assert!((dec.peak_abs - 0.85).abs() < 1e-5);
        assert_eq!(dec.bins.len(), BODY_IR_PLOT_BINS);

        // First bin must capture normalized peak = +1.0, and tail bin must decay near 0
        assert!((dec.bins[0].1 - 1.0).abs() < 1e-4);
        let last = dec.bins.last().copied().unwrap();
        assert!(last.1.abs() < 0.08 && last.0.abs() < 0.08);

        assert!(decimate_body_ir_waveform(&[], 48_000, 1.0, 64).is_none());
    }

    #[test]
    fn computes_24_helmholtz_bowed_harmonics_and_3d_soundbox_curve() {
        let preview = compute_bowed_string_preview(
            65.41, // C2 cello open string
            0.64,  // 640 mm scale
            0.42,  // Z_0 (kg/s)
            0.50,  // gut brightness
            0.315, // bow velocity (m/s)
            0.95,  // bow force (N)
            0.094, // C-bout bow beta
            0.009, // 9 mm ribbon
            true,
            Some(98.0), // f_H
            9.5,
            196.0, // f_top
            310.0, // f_body
            2150.0, // f_BH Belgian bridge hill
            5.5,
            680.0, // dipole cancel valley
            -3.6,
            1.22,
        );
        assert_eq!(preview.regime_label, "Helmholtz");
        assert!(preview.f_min_n < 0.95 && preview.f_max_n > 0.95);
        assert!(preview.string_harmonics[0] > 0.95);
        assert!(preview.radiated_harmonics.iter().any(|&w| w > 0.95));
        assert!(preview
            .soundbox_curve_norm
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn wind_autonomous_flap_valve_computes_26_rosenberg_harmonics() {
        // Sub-resonant Whoopee Flatulophone: 110 mm spout (`f_bore1 ≈ 760 Hz`) driven at `emb_hz = 46 Hz`
        let (weights_flap, count_flap, is_flap) = compute_wind_harmonic_spectrum(
            None,
            46.0,
            Some(760.0),
            46.0,
            1450.0,
            false,
            false,
            true,
            0.0,
            0.1,
        );
        assert!(is_flap);
        assert_eq!(count_flap, 26);
        assert!(weights_flap[0] > 0.3);
        assert!(weights_flap[15] > 0.02, "upper Rosenberg buzz harmonics must be active");

        // Normal Brass Cornet (`f_bore1 ≈ 233 Hz`, `emb_hz = 233 Hz`): 10 entrained harmonics
        let (_, count_horn, is_horn_flap) = compute_wind_harmonic_spectrum(
            None,
            233.0,
            Some(233.0),
            233.0,
            1250.0,
            false,
            false,
            true,
            0.0,
            0.0,
        );
        assert!(!is_horn_flap);
        assert_eq!(count_horn, 10);
    }
}
