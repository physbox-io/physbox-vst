// ---------------------------------------------------------------------------
// Zero-Allocation Stribeck-Coupled Axisymmetric Shell Doublet ODE Engine
// (`vst/src/dsp/rim_singing.rs`)
// ---------------------------------------------------------------------------
//
// Real-time Rust port of Mesh's `public/rimSingingProcessor.js` physical model
// for rubbed quartz crystal singing bowls, Tibetan singing bowls, and wineglasses:
//   - 3 degenerate flexural shell mode doublets (n = 2, 3, 4 -> 6 coupled ODEs)
//     parameterized by the 3D Love-Kirchhoff eigenfrequencies f_k, generalized
//     modal masses m_k, and quality factors Q_k, scaled proportionally to any
//     played MIDI note frequency.
//   - Moving rim contact angle θ_c(t) = ∫ (v_slip / R_rim) dt rotates the
//     quadrupole/hexapole nodal lines continuously around the rim, producing
//     natural stereo revolving shimmer with zero fake detuned oscillators.
//   - Nonlinear Stribeck friction force self-excites the shell from micro-asperity
//     noise while a MIDI key is held (`normal_force_n > 0`), self-limits cleanly
//     into a pure quartz limit cycle, and rings out freely via exact unforced
//     modal decay on Note Off (`normal_force_n = 0`).
//   - Zero heap allocations during `note_on`, `note_off`, `set_choke`, or
//     `render_sample` (`nih_plug` `assert_process_allocs` clean!).
// ---------------------------------------------------------------------------

pub const MAX_RIM_MODES: usize = 3;
pub const MAX_RIM_VOICES: usize = 12;

#[derive(Clone, Copy, Debug)]
pub struct RimModeSpec {
    pub n: i32,
    pub freq_hz: f32,
    pub modal_mass_kg: f32,
    pub quality_q: f32,
    pub gain: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct RimSingingPatch {
    pub fundamental_hz: f32,
    pub rim_radius_m: f32,
    pub default_normal_force_n: f32,
    pub default_slip_speed_mps: f32,
    pub mu_friction: f32,
    pub roughness: f32,
    pub doublet_split_frac: f32,
    pub mode_count: usize,
    pub modes: [RimModeSpec; MAX_RIM_MODES],
}

impl RimSingingPatch {
    /// Default 11.4" Frosted Pearl-White Quartz Crystal Bowl (C4 = 261.63 Hz, Love-Kirchhoff modes).
    pub fn default_crystal_bowl() -> Self {
        Self {
            fundamental_hz: 261.63,
            rim_radius_m: 0.145,
            default_normal_force_n: 1.65,
            default_slip_speed_mps: 0.205,
            mu_friction: 0.34,
            roughness: 0.06,
            doublet_split_frac: 0.00055,
            mode_count: 3,
            modes: [
                RimModeSpec { n: 2, freq_hz: 261.63, modal_mass_kg: 0.38, quality_q: 880.0, gain: 1.0 },
                RimModeSpec { n: 3, freq_hz: 566.80, modal_mass_kg: 0.30, quality_q: 650.0, gain: 0.28 },
                RimModeSpec { n: 4, freq_hz: 1001.0, modal_mass_kg: 0.25, quality_q: 366.0, gain: 0.09 },
            ],
        }
    }
}

#[derive(Clone)]
pub struct RimSingingVoice {
    pub active: bool,
    pub note: u8,
    pub held: bool,
    pub age_samples: u64,
    sr: f64,
    mode_count: usize,
    n: [i32; MAX_RIM_MODES],
    omega_c: [f64; MAX_RIM_MODES],
    omega_s: [f64; MAX_RIM_MODES],
    inv_mass: [f64; MAX_RIM_MODES],
    damp_c: [f64; MAX_RIM_MODES],
    damp_s: [f64; MAX_RIM_MODES],
    rad_gain: [f64; MAX_RIM_MODES],

    qc: [f64; MAX_RIM_MODES],
    vc: [f64; MAX_RIM_MODES],
    qs: [f64; MAX_RIM_MODES],
    vs: [f64; MAX_RIM_MODES],

    base_fn: f64,
    target_fn: f64,
    cur_fn: f64,
    base_slip: f64,
    target_slip: f64,
    cur_slip: f64,
    rim_radius_m: f64,
    mu_dyn: f64,
    d_mu: f64,
    roughness: f64,
    theta_c: f64,
    choked: bool,
    pan_l: f64,
    pan_r: f64,

    dc_x1_l: f64,
    dc_y1_l: f64,
    dc_x1_r: f64,
    dc_y1_r: f64,
    rng: u32,
}

impl RimSingingVoice {
    pub fn new(slot_index: usize, sample_rate: f32) -> Self {
        Self {
            active: false,
            note: 0,
            held: false,
            age_samples: 0,
            sr: (sample_rate as f64).max(8000.0),
            mode_count: MAX_RIM_MODES,
            n: [2, 3, 4],
            omega_c: [1644.0, 3561.0, 6289.0],
            omega_s: [1644.9, 3563.0, 6292.0],
            inv_mass: [1.0 / 0.38, 1.0 / 0.30, 1.0 / 0.25],
            damp_c: [0.99998; MAX_RIM_MODES],
            damp_s: [0.99998; MAX_RIM_MODES],
            rad_gain: [1.0, 0.28, 0.09],
            qc: [0.0; MAX_RIM_MODES],
            vc: [0.0; MAX_RIM_MODES],
            qs: [0.0; MAX_RIM_MODES],
            vs: [0.0; MAX_RIM_MODES],
            base_fn: 1.65,
            target_fn: 0.0,
            cur_fn: 0.0,
            base_slip: 0.20,
            target_slip: 0.20,
            cur_slip: 0.20,
            rim_radius_m: 0.145,
            mu_dyn: 0.23,
            d_mu: 0.20,
            roughness: 0.06,
            theta_c: (slot_index as f64) * 0.71,
            choked: false,
            pan_l: 0.707,
            pan_r: 0.707,
            dc_x1_l: 0.0,
            dc_y1_l: 0.0,
            dc_x1_r: 0.0,
            dc_y1_r: 0.0,
            rng: 0x51a7_c3d9u32.wrapping_add((slot_index as u32).wrapping_mul(0x9e37_79b9)),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sr = (sample_rate as f64).max(8000.0);
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.held = false;
        self.age_samples = 0;
        self.target_fn = 0.0;
        self.cur_fn = 0.0;
        self.choked = false;
        self.qc = [0.0; MAX_RIM_MODES];
        self.vc = [0.0; MAX_RIM_MODES];
        self.qs = [0.0; MAX_RIM_MODES];
        self.vs = [0.0; MAX_RIM_MODES];
        self.dc_x1_l = 0.0;
        self.dc_y1_l = 0.0;
        self.dc_x1_r = 0.0;
        self.dc_y1_r = 0.0;
    }

    /// Starts rubbing the quartz/bronze bowl rim at `target_freq_hz` with velocity-scaled pressure.
    pub fn trigger(
        &mut self,
        note: u8,
        target_freq_hz: f32,
        velocity: f32,
        drive: f32,
        damping_scale: f32,
        patch: &RimSingingPatch,
    ) {
        let same_note_ringing = self.active && self.note == note;
        self.active = true;
        self.note = note;
        self.held = true;
        self.choked = false;
        self.age_samples = 0;

        let sr = self.sr;
        let dt = 1.0 / sr;
        let nyquist = sr * 0.44;
        let base_f0 = (patch.fundamental_hz as f64).clamp(40.0, 2400.0);
        let pitch_ratio = ((target_freq_hz as f64).clamp(45.0, 3200.0)) / base_f0;
        let count = patch.mode_count.clamp(1, MAX_RIM_MODES);
        self.mode_count = count;

        let split = (patch.doublet_split_frac as f64).clamp(0.0001, 0.006);
        let q_scale = (1.0 / (damping_scale as f64).clamp(0.25, 4.0)).clamp(0.25, 3.0);

        for k in 0..count {
            let m = patch.modes[k];
            self.n[k] = m.n.clamp(2, 6);
            let fc = ((m.freq_hz as f64) * pitch_ratio).clamp(35.0, nyquist);
            let fs = (fc * (1.0 + split * (1.0 + 0.25 * (k as f64)))).min(nyquist);
            let wc = std::f64::consts::TAU * fc;
            let ws = std::f64::consts::TAU * fs;
            self.omega_c[k] = wc;
            self.omega_s[k] = ws;

            // Physical mass scales inversely with pitch^(1.2) for smaller/larger bowls
            let mass_scale = pitch_ratio.powf(-1.1).clamp(0.22, 3.5);
            let mass_kg = ((m.modal_mass_kg as f64) * mass_scale).clamp(0.04, 4.0);
            self.inv_mass[k] = 1.0 / mass_kg;

            let qk = ((m.quality_q as f64) * q_scale).clamp(60.0, 4500.0);
            self.damp_c[k] = (-wc * dt / (2.0 * qk)).exp();
            self.damp_s[k] = (-ws * dt / (2.0 * qk)).exp();
            self.rad_gain[k] = (m.gain as f64).clamp(0.01, 1.0);
        }

        if !same_note_ringing {
            self.qc = [0.0; MAX_RIM_MODES];
            self.vc = [0.0; MAX_RIM_MODES];
            self.qs = [0.0; MAX_RIM_MODES];
            self.vs = [0.0; MAX_RIM_MODES];
            self.dc_x1_l = 0.0;
            self.dc_y1_l = 0.0;
            self.dc_x1_r = 0.0;
            self.dc_y1_r = 0.0;
        }

        let vel = (velocity as f64).clamp(0.08, 1.0);
        let drv = (drive as f64).clamp(0.35, 2.2);
        self.base_fn = (patch.default_normal_force_n as f64).clamp(0.4, 6.0) * (0.55 + 0.65 * vel) * drv;
        self.target_fn = self.base_fn;
        self.base_slip = (patch.default_slip_speed_mps as f64).clamp(0.08, 0.50);
        self.target_slip = self.base_slip * (0.85 + 0.30 * vel);
        self.cur_slip = self.target_slip;
        self.rim_radius_m = ((patch.rim_radius_m as f64) * pitch_ratio.powf(-0.5)).clamp(0.04, 0.30);

        let mu = (patch.mu_friction as f64).clamp(0.14, 1.2);
        self.mu_dyn = mu * 0.68;
        self.d_mu = (mu * 0.60).max(0.08);
        self.roughness = (patch.roughness as f64).clamp(0.04, 0.85);

        // Gentle stereo spread across the keyboard (low bowls slightly left, high bowls slightly right)
        let norm_pan = (((note as f64) - 60.0) / 28.0).clamp(-0.65, 0.65);
        let angle = (norm_pan + 1.0) * 0.25 * std::f64::consts::PI;
        self.pan_l = angle.cos();
        self.pan_r = angle.sin();
    }

    /// Lifts the suede wand off the rim (`target_fn = 0`) so the quartz shell rings out freely!
    pub fn release(&mut self) {
        self.held = false;
        self.target_fn = 0.0;
    }

    /// Expressive modulation (e.g. CC1 mod wheel / aftertouch) adjusts rub pressure & orbit speed live.
    pub fn set_expression(&mut self, expr: f32) {
        if !self.held {
            return;
        }
        let e = (expr as f64).clamp(0.0, 1.5);
        self.target_fn = self.base_fn * (0.45 + 0.85 * e);
        self.target_slip = self.base_slip * (0.78 + 0.45 * e);
    }

    /// Hand-mute / choke applies soft viscoelastic damping to the ringing bowl.
    pub fn set_choke(&mut self, choked: bool) {
        self.choked = choked;
        if choked {
            self.target_fn = 0.0;
        }
    }

    #[inline]
    fn next_noise(&mut self) -> f64 {
        let mut x = self.rng;
        if x == 0 {
            x = 0x51a7_c3d9;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x as i32) as f64 / 2_147_483_648.0
    }

    #[inline]
    pub fn render_sample(&mut self) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        self.age_samples = self.age_samples.saturating_add(1);

        let dt = 1.0 / self.sr;
        let smooth_alpha = 1.0 - (-dt / 0.018).exp();
        self.cur_fn += smooth_alpha * (self.target_fn - self.cur_fn);
        self.cur_slip += smooth_alpha * (self.target_slip - self.cur_slip);

        let inv_r = 1.0 / self.rim_radius_m.max(0.03);
        let v_stribeck = 0.24;
        let inv_vs_sq = 1.0 / (v_stribeck * v_stribeck);
        let inv_v_reg = 1.0 / 0.028;

        let mut delta_f = 0.0;
        if self.cur_fn > 1e-4 && self.cur_slip > 0.008 && !self.choked {
            self.theta_c += self.cur_slip * inv_r * dt;
            if self.theta_c > std::f64::consts::TAU {
                self.theta_c -= std::f64::consts::TAU;
            }

            let mut v_rim = 0.0;
            for k in 0..self.mode_count {
                let ang = (self.n[k] as f64) * self.theta_c;
                v_rim += self.vc[k] * ang.cos() + self.vs[k] * ang.sin();
            }

            let v_rel = self.cur_slip - v_rim;
            let mu_rel = self.mu_dyn + self.d_mu * (-(v_rel * v_rel) * inv_vs_sq).exp();
            let f_rel = self.cur_fn * (v_rel * inv_v_reg).tanh() * mu_rel;

            let mu_dc = self.mu_dyn + self.d_mu * (-(self.cur_slip * self.cur_slip) * inv_vs_sq).exp();
            let f_dc = self.cur_fn * (self.cur_slip * inv_v_reg).tanh() * mu_dc;

            let asperity = self.next_noise() * self.cur_fn * (0.04 + 0.08 * self.roughness);
            delta_f = (f_rel - f_dc) * 7.2 + asperity;
        }

        let choke_mul = if self.choked { (-18.0 * dt).exp() } else { 1.0 };
        let mut rad_c_sum = 0.0;
        let mut rad_s_sum = 0.0;
        let mut max_energy = 0.0f64;

        for k in 0..self.mode_count {
            let wc = self.omega_c[k];
            let ws = self.omega_s[k];
            let inv_m = self.inv_mass[k];

            let (fc, fs) = if delta_f != 0.0 {
                let ang = (self.n[k] as f64) * self.theta_c;
                let patch_coupling = if k == 0 { 1.0 } else if k == 1 { 0.14 } else { 0.04 };
                (delta_f * patch_coupling * ang.cos(), delta_f * patch_coupling * ang.sin())
            } else {
                (0.0, 0.0)
            };

            let pad_damp = if self.cur_fn > 1e-4 {
                (-self.cur_fn * (0.35 + 0.65 * (k as f64)) * dt).exp()
            } else {
                1.0
            };

            let mut vc = (self.vc[k] + dt * (fc * inv_m - wc * wc * self.qc[k]))
                * self.damp_c[k]
                * pad_damp
                * choke_mul;
            let mut qc = self.qc[k] + dt * vc;

            let mut vs = (self.vs[k] + dt * (fs * inv_m - ws * ws * self.qs[k]))
                * self.damp_s[k]
                * pad_damp
                * choke_mul;
            let mut qs = self.qs[k] + dt * vs;

            if !vc.is_finite() || !qc.is_finite() {
                vc = 0.0;
                qc = 0.0;
            }
            if !vs.is_finite() || !qs.is_finite() {
                vs = 0.0;
                qs = 0.0;
            }

            self.vc[k] = vc;
            self.qc[k] = qc;
            self.vs[k] = vs;
            self.qs[k] = qs;

            rad_c_sum += self.rad_gain[k] * vc;
            rad_s_sum += self.rad_gain[k] * vs;

            let e = vc * vc + vs * vs;
            if e > max_energy {
                max_energy = e;
            }
        }

        // Stereo radiation: cos-doublet & sin-doublet project with subtle L/R azimuth offset
        // so the revolving quadrupole nodal line shimmers across the stereo field!
        let out_scale = 1.65 * 0.85;
        let raw_l = ((rad_c_sum + 0.28 * rad_s_sum) * out_scale).tanh() * 0.48 * self.pan_l;
        let raw_r = ((0.28 * rad_c_sum + rad_s_sum) * out_scale).tanh() * 0.48 * self.pan_r;

        let yl = raw_l - self.dc_x1_l + 0.996 * self.dc_y1_l;
        self.dc_x1_l = raw_l;
        self.dc_y1_l = yl;

        let yr = raw_r - self.dc_x1_r + 0.996 * self.dc_y1_r;
        self.dc_x1_r = raw_r;
        self.dc_y1_r = yr;

        if self.target_fn < 1e-4 && self.cur_fn < 1e-4 && max_energy < 1e-13 {
            self.active = false;
        }

        (yl as f32, yr as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{DspEngine, DspMacroParams};
    use crate::preset::{factory_presets, ArticulationMode, MeshAcousticPreset};

    #[test]
    fn crystal_singing_bowl_factory_preset_self_excites_and_rings_out_freely() {
        let presets = factory_presets();
        let bowl = presets
            .iter()
            .find(|p| p.id == "crystal_singing_bowl")
            .expect("09_crystal_singing_bowl.meshvst must be registered");
        assert!(bowl.rim_singing.is_some());
        assert_eq!(bowl.effective_default_articulation(), ArticulationMode::RimRub);

        let mut engine = DspEngine::new();
        engine.initialize(48_000.0);
        engine.set_patch(bowl.to_active_dsp_patch_for_rate(48_000.0));

        let macros = DspMacroParams::default();
        engine.note_on(60, 0.85, &macros);

        let mut l = vec![0.0_f32; 256];
        let mut r = vec![0.0_f32; 256];
        let mut steady_sq = 0.0_f64;
        let mut steady_n = 0usize;
        // 2.0 s of rubbed sustain
        for blk in 0..375 {
            engine.process_block(&mut l, &mut r, &macros);
            if blk >= 250 {
                for &s in &l {
                    steady_sq += (s as f64) * (s as f64);
                    steady_n += 1;
                }
            }
        }
        let steady_rms = (steady_sq / steady_n as f64).sqrt();
        assert!(steady_rms > 0.02, "expected audible Stribeck singing, got rms={steady_rms}");

        // Release note and verify natural free ring-out 1.0 s later
        engine.note_off(60, &macros);
        let mut ring_sq = 0.0_f64;
        let mut ring_n = 0usize;
        for blk in 0..250 {
            engine.process_block(&mut l, &mut r, &macros);
            if blk >= 180 {
                for &s in &l {
                    ring_sq += (s as f64) * (s as f64);
                    ring_n += 1;
                }
            }
        }
        let ring_rms = (ring_sq / ring_n as f64).sqrt();
        assert!(ring_rms > 0.008, "expected long natural quartz ring-out, got rms={ring_rms}");
    }

    #[test]
    fn meshvst_forward_compat_ignores_unknown_fields_and_articulations() {
        let presets = factory_presets();
        let bowl = presets.iter().find(|p| p.id == "crystal_singing_bowl").unwrap();
        let mut val: serde_json::Value = serde_json::to_value(bowl).unwrap();
        val["future_aero_engine"] = serde_json::json!({ "jet_velocity_mps": 18.5 });
        val["default_articulation"] = serde_json::json!("future_harmonic_scrape");
        let parsed = MeshAcousticPreset::from_json_str(&val.to_string())
            .expect("unknown future fields and articulation modes must deserialize cleanly");
        assert_eq!(parsed.default_articulation, Some(ArticulationMode::Custom));
    }
}
