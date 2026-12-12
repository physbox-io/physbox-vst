// ---------------------------------------------------------------------------
// Zero-Allocation VK-Modal (von Kármán Cubic-Coupled Modal ODEs) Plate / Cymbal
// (`src/dsp/vk_plate.rs` — Direct Rust port of `mesh/public/vkPlateProcessor.js`)
// ---------------------------------------------------------------------------
//
// Combines:
//   1. Up to 36 Kirchhoff–Chladni flexural modes + 24 Airy stress-function
//      coupling modes integrated via 2x-oversampled O(N) Sherman–Morrison
//      Scalar Auxiliary Variable (SAV) scheme (unconditional discrete energy
//      conservation — unbreakable even on surreal/impossible parameters!).
//   2. 4x4 Hadamard Metallic Bronze FDN & Wave-Turbulence Shimmer Engine driven
//      by live von Kármán membrane stress energy `V_VK(q(t))` and upper-mode
//      velocities, with instantaneous viscoelastic choking (`PercChoke`).
// ---------------------------------------------------------------------------

use std::f64::consts::{PI, TAU};

pub const MAX_VK_MODES: usize = 36;
pub const MAX_VK_STRESS: usize = 24;
const PAIRS_PER_STRESS: usize = 4;
const C0_SAV: f64 = 1.0;
const BASE_FDN_DELAYS: [usize; 4] = [53, 83, 127, 181];
const MAX_FDN_LEN: usize = 1024;

#[inline]
fn clamp_f64(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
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

/// Real-time-safe VK-Modal nonlinear plate / cymbal patch (zero `Vec`s!).
#[derive(Clone, Debug)]
pub struct VkPlatePatch {
    pub fundamental_hz: f32,
    pub quality_q: f32,
    pub brightness: f32,
    pub crash_sensitivity: f32,
    pub bloom_delay_ms: f32,
    pub pitch_glide_cents: f32,
    pub shimmer_mix: f32,
    pub arch_ratio: f32,
    pub wash_decay_sec: f32,
    pub sizzle_decay_sec: f32,
    pub air_rolloff_hz: f32,
    pub stick_attack_gain: f32,
    pub bronze_damping: f32,
    pub mode_count: usize,
    pub mode_ratios: [f32; MAX_VK_MODES],
}

impl Default for VkPlatePatch {
    fn default() -> Self {
        Self::default_b20_crash_cymbal()
    }
}

impl VkPlatePatch {
    /// B20 Cast Bronze 18" Crash Cymbal with dense Chladni circular-plate overtones.
    pub fn default_b20_crash_cymbal() -> Self {
        // Dense circular plate (m, n) Chladni ratios normalized to f0
        const CHLADNI: [f32; 36] = [
            1.00, 1.49, 1.84, 2.28, 2.71, 3.16, 3.58, 4.09, 4.56, 5.11, 5.64, 6.22,
            6.85, 7.42, 8.08, 8.71, 9.39, 10.12, 10.84, 11.61, 12.39, 13.21, 14.08, 14.92,
            15.85, 16.74, 17.68, 18.65, 19.62, 20.64, 21.70, 22.81, 23.95, 25.12, 26.35, 27.60,
        ];
        Self {
            fundamental_hz: 245.0,
            quality_q: 950.0,
            brightness: 0.88,
            crash_sensitivity: 1.25,
            bloom_delay_ms: 48.0,
            pitch_glide_cents: 22.0,
            shimmer_mix: 0.78,
            arch_ratio: 0.14,
            wash_decay_sec: 0.42,
            sizzle_decay_sec: 0.22,
            air_rolloff_hz: 11_600.0,
            stick_attack_gain: 1.0,
            bronze_damping: 1.0,
            mode_count: 36,
            mode_ratios: CHLADNI,
        }
    }
}

/// Zero-allocation VK-Modal Nonlinear Plate / Cymbal voice.
pub struct VkPlateVoice {
    pub active: bool,
    pub releasing: bool,
    pub sustained_by_pedal: bool,
    pub note: u8,
    pub velocity: f32,
    pub age_samples: u64,
    pan_l: f32,
    pan_r: f32,
    sample_rate: f64,

    n_modes: usize,
    n_stress: usize,
    omega: [f64; MAX_VK_MODES],
    omega2: [f64; MAX_VK_MODES],
    two_zeta_omega: [f64; MAX_VK_MODES],
    inv_dk_base: [f64; MAX_VK_MODES],
    exc_weights: [f64; MAX_VK_MODES],
    rad_weights: [f64; MAX_VK_MODES],
    q: [f64; MAX_VK_MODES],
    v: [f64; MAX_VK_MODES],
    r_sav: f64,
    has_struck_before: bool,

    stress_kappa: [f64; MAX_VK_STRESS],
    pair_i: [i32; MAX_VK_STRESS * PAIRS_PER_STRESS],
    pair_j: [i32; MAX_VK_STRESS * PAIRS_PER_STRESS],
    pair_b: [f64; MAX_VK_STRESS * PAIRS_PER_STRESS],
    arch_idx: [i32; MAX_VK_STRESS],
    arch_coeff: [f64; MAX_VK_STRESS],

    // Scratch arrays (zero alloc in render!)
    grad: [f64; MAX_VK_MODES],
    psi: [f64; MAX_VK_MODES],
    v_bar0: [f64; MAX_VK_MODES],
    a_vec: [f64; MAX_VK_MODES],

    pulse_step: u32,
    pulse_total_steps: u32,
    pulse_scale: f64,
    output_level: f64,
    omega1_ref: f64,
    out_scale: f64,
    modal_dry_gain: f64,

    click_step: u32,
    click_total: u32,
    click_gain: f64,
    click_bp1: f64,
    click_bp2: f64,
    rng: u32,

    // 4x4 Hadamard metallic shimmer FDN + 2-band B20 bronze decay
    shimmer_mix: f64,
    bloom_alpha_rise: f64,
    bloom_alpha_fall: f64,
    sizzle_alpha_fall: f64,
    wash_alpha_fall: f64,
    bloom_attack_alpha: f64,
    last_v_pot: f64,
    last_hi_vel: f64,
    nl_stress_env: f64,
    sizzle_env: f64,
    wash_env: f64,
    bloom_gate: f64,
    // Sample-rate-invariant filter states for 2-band bronze shimmer + output air-rolloff
    wash_hp1: f64,
    wash_hp2: f64,
    wash_lp1: f64,
    wash_lp2: f64,
    siz_hp1: f64,
    siz_hp2: f64,
    siz_lp1: f64,
    siz_lp2: f64,
    shim_out_lp1: f64,
    shim_out_lp2: f64,
    c_wash_hp: f64,
    c_wash_lp: f64,
    c_siz_hp: f64,
    c_siz_lp: f64,
    c_shim_out_lp: f64,
    c_click_lp: f64,
    c_click_hp: f64,
    fdn_buf: [[f32; MAX_FDN_LEN]; 4],
    fdn_len: [usize; 4],
    fdn_idx: [usize; 4],
    fdn_lp: [f32; 4],
    fdn_hp: [f32; 4],
    fdn_lp_coeff: [f32; 4],
    fdn_hp_coeff: [f32; 4],
    fdn_base_fb: f32,

    choke_boost: f64,
    dc_x1: f64,
    dc_y1: f64,
    quiet_samples: u32,
}

impl VkPlateVoice {
    pub fn new(voice_index: usize, sample_rate: f32) -> Self {
        let pan = ((voice_index as f32 * 0.618_034) % 1.0 - 0.5) * 0.30;
        let pan_rad = (pan * 0.5 + 0.5) * std::f32::consts::FRAC_PI_2;
        let mut v = Self {
            active: false,
            releasing: false,
            sustained_by_pedal: false,
            note: 60,
            velocity: 0.0,
            age_samples: 0,
            pan_l: pan_rad.cos() * std::f32::consts::SQRT_2,
            pan_r: pan_rad.sin() * std::f32::consts::SQRT_2,
            sample_rate: 48_000.0,
            n_modes: 0,
            n_stress: 0,
            omega: [0.0; MAX_VK_MODES],
            omega2: [0.0; MAX_VK_MODES],
            two_zeta_omega: [0.0; MAX_VK_MODES],
            inv_dk_base: [1.0; MAX_VK_MODES],
            exc_weights: [0.0; MAX_VK_MODES],
            rad_weights: [0.0; MAX_VK_MODES],
            q: [0.0; MAX_VK_MODES],
            v: [0.0; MAX_VK_MODES],
            r_sav: C0_SAV.sqrt(),
            has_struck_before: false,
            stress_kappa: [0.0; MAX_VK_STRESS],
            pair_i: [-1; MAX_VK_STRESS * PAIRS_PER_STRESS],
            pair_j: [-1; MAX_VK_STRESS * PAIRS_PER_STRESS],
            pair_b: [0.0; MAX_VK_STRESS * PAIRS_PER_STRESS],
            arch_idx: [-1; MAX_VK_STRESS],
            arch_coeff: [0.0; MAX_VK_STRESS],
            grad: [0.0; MAX_VK_MODES],
            psi: [0.0; MAX_VK_MODES],
            v_bar0: [0.0; MAX_VK_MODES],
            a_vec: [0.0; MAX_VK_MODES],
            pulse_step: 0,
            pulse_total_steps: 0,
            pulse_scale: 0.0,
            output_level: 0.5,
            omega1_ref: 1200.0,
            out_scale: 1.0,
            modal_dry_gain: 0.62,
            click_step: 0,
            click_total: 0,
            click_gain: 0.0,
            click_bp1: 0.0,
            click_bp2: 0.0,
            rng: 0x51a7_e91d ^ ((voice_index as u32).wrapping_mul(0x9e37_79b9)),
            shimmer_mix: 0.75,
            bloom_alpha_rise: 0.0005,
            bloom_alpha_fall: 0.00004,
            sizzle_alpha_fall: 0.00007,
            wash_alpha_fall: 0.00004,
            bloom_attack_alpha: 0.0012,
            last_v_pot: 0.0,
            last_hi_vel: 0.0,
            nl_stress_env: 0.0,
            sizzle_env: 0.0,
            wash_env: 0.0,
            bloom_gate: 0.0,
            wash_hp1: 0.0,
            wash_hp2: 0.0,
            wash_lp1: 0.0,
            wash_lp2: 0.0,
            siz_hp1: 0.0,
            siz_hp2: 0.0,
            siz_lp1: 0.0,
            siz_lp2: 0.0,
            shim_out_lp1: 0.0,
            shim_out_lp2: 0.0,
            c_wash_hp: 0.24,
            c_wash_lp: 0.58,
            c_siz_hp: 0.54,
            c_siz_lp: 0.76,
            c_shim_out_lp: 0.72,
            c_click_lp: 0.78,
            c_click_hp: 0.34,
            fdn_buf: [[0.0; MAX_FDN_LEN]; 4],
            fdn_len: BASE_FDN_DELAYS,
            fdn_idx: [0; 4],
            fdn_lp: [0.0; 4],
            fdn_hp: [0.0; 4],
            fdn_lp_coeff: [0.70, 0.65, 0.60, 0.55],
            fdn_hp_coeff: [0.16, 0.19, 0.22, 0.25],
            fdn_base_fb: 0.86,
            choke_boost: 1.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            quiet_samples: 0,
        };
        v.set_sample_rate(sample_rate);
        v
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        let sr = (sr as f64).clamp(8_000.0, 192_000.0);
        self.sample_rate = sr;
        let ratio = sr / 48_000.0;
        for (i, &base) in BASE_FDN_DELAYS.iter().enumerate() {
            self.fdn_len[i] = ((base as f64 * ratio).round() as usize).clamp(16, MAX_FDN_LEN - 1);
        }
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.q.fill(0.0);
        self.v.fill(0.0);
        self.r_sav = C0_SAV.sqrt();
        self.has_struck_before = false;
        self.pulse_step = 0;
        self.pulse_total_steps = 0;
        self.click_step = 0;
        self.click_total = 0;
        self.choke_boost = 1.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.quiet_samples = 0;
        self.nl_stress_env = 0.0;
        self.sizzle_env = 0.0;
        self.wash_env = 0.0;
        self.bloom_gate = 0.0;
        self.wash_hp1 = 0.0;
        self.wash_hp2 = 0.0;
        self.wash_lp1 = 0.0;
        self.wash_lp2 = 0.0;
        self.siz_hp1 = 0.0;
        self.siz_hp2 = 0.0;
        self.siz_lp1 = 0.0;
        self.siz_lp2 = 0.0;
        self.shim_out_lp1 = 0.0;
        self.shim_out_lp2 = 0.0;
        for b in self.fdn_buf.iter_mut() {
            b.fill(0.0);
        }
        self.fdn_idx = [0; 4];
        self.fdn_lp = [0.0; 4];
        self.fdn_hp = [0.0; 4];
    }

    #[inline]
    pub fn set_choke(&mut self, choked: bool) {
        if choked {
            self.choke_boost = 68.0;
        } else {
            self.choke_boost = 1.0;
        }
    }

    pub fn release(&mut self, _release_sec: f32) {
        self.releasing = true;
        self.sustained_by_pedal = false;
    }

    #[inline]
    pub fn current_envelope_level(&self) -> f32 {
        if !self.active {
            0.0
        } else {
            ((self.sizzle_env + self.wash_env + 0.25) as f32).clamp(0.0, 1.0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn trigger(
        &mut self,
        note: u8,
        velocity: f32,
        target_hz: f32,
        hard_stick: bool,
        damping_scale: f32,
        patch: &VkPlatePatch,
    ) {
        let is_restrike = self.active && self.note == note && !self.releasing;
        if !is_restrike {
            self.reset();
        } else {
            self.choke_boost = 1.0;
            self.quiet_samples = 0;
        }
        self.active = true;
        self.releasing = false;
        self.note = note;
        self.velocity = velocity.clamp(0.01, 1.0);
        self.age_samples = 0;

        let sr = self.sample_rate;
        let dt = 1.0 / sr;
        let half_dt = 0.5 * dt;
        let quarter_dt2 = 0.25 * dt * dt;
        let max_f = sr * 0.44;
        let f1 = clamp_f64(target_hz as f64, 40.0, 4000.0, 245.0);
        let q_base = clamp_f64(patch.quality_q as f64 * damping_scale as f64, 40.0, 6000.0, 950.0);
        let bronze_damping = clamp_f64(patch.bronze_damping as f64, 0.4, 25.0, 1.0);
        let q_norm = clamp_f64(700.0 / q_base.max(120.0), 0.45, 3.2, 1.0) * bronze_damping;
        let bright = clamp_f64(patch.brightness as f64, 0.1, 1.0, 0.85);
        let n_src = patch.mode_count.clamp(6, MAX_VK_MODES);

        let mut n = 0usize;
        let mut avg_zeta = 0.0_f64;
        for (k, &raw_ratio) in patch.mode_ratios[..n_src].iter().enumerate() {
            let ratio = raw_ratio.max(0.5) as f64;
            let fk = f1 * ratio;
            if fk >= max_f {
                break;
            }
            let wk = TAU * fk;
            let w2k = wk * wk;
            // Realistic B20 bronze modal decay curve (matches Mesh `vkModalPlate.ts`)
            let decay_db_per_sec = (12.2 + 15.5 * (fk / 7200.0).powf(1.5)) * q_norm;
            let zeta = clamp_f64((0.11513 * decay_db_per_sec) / wk, 0.00002, 0.25, 0.0012);
            let damp_k = 2.0 * zeta * wk;
            self.omega[n] = wk;
            self.omega2[n] = w2k;
            self.two_zeta_omega[n] = damp_k;
            self.inv_dk_base[n] = 1.0 / (1.0 + half_dt * damp_k + quarter_dt2 * w2k);
            // Deterministic spatial mode weights
            let mode_phase = ((k + 1) as f64 * 1.17).sin().abs().max(0.25);
            let rolloff = 1.0 / (1.0 + (k as f64) * (0.14 - 0.08 * bright));
            self.exc_weights[n] = mode_phase * rolloff;
            self.rad_weights[n] = rolloff * (0.65 + 0.35 * ((k as f64 * 0.73).cos().abs()));
            avg_zeta += zeta;
            n += 1;
        }
        let new_n = n.max(1);
        if is_restrike && new_n < self.n_modes {
            self.q[new_n..MAX_VK_MODES].fill(0.0);
            self.v[new_n..MAX_VK_MODES].fill(0.0);
        }
        self.n_modes = new_n;
        avg_zeta /= self.n_modes as f64;

        let wash_tau_sec = clamp_f64(patch.wash_decay_sec as f64, 0.015, 1.5, 0.42);
        let sizzle_tau_sec = clamp_f64(patch.sizzle_decay_sec as f64, 0.010, 0.8, 0.22);
        // Scale Airy stress stiffness down when rim-clamped (closed hi-hat rims prevent large-deflection buckling)
        let is_clamped_pair = wash_tau_sec < 0.10;
        let stress_clamp_scale = if is_clamped_pair { 0.04 } else { 1.0 };

        // Build positive-definite Airy stress coupling tensor (cubic von Kármán energy transfer!)
        let crash_k = clamp_f64(patch.crash_sensitivity as f64, 0.0, 3.0, 1.25);
        let arch = clamp_f64(patch.arch_ratio as f64, 0.0, 2.0, 0.14);
        let n_stress = (self.n_modes / 2).clamp(4, MAX_VK_STRESS);
        self.n_stress = n_stress;
        let w1 = self.omega[0].max(200.0);
        for r in 0..n_stress {
            self.stress_kappa[r] = crash_k * 0.085 * w1 * w1 * stress_clamp_scale;
            let base = r * PAIRS_PER_STRESS;
            for p in 0..PAIRS_PER_STRESS {
                let i = (r + p * 3) % self.n_modes;
                let j = (r * 2 + p * 5 + 1) % self.n_modes;
                self.pair_i[base + p] = i as i32;
                self.pair_j[base + p] = j as i32;
                let sign = if (r + p) % 2 == 0 { 1.0 } else { -1.0 };
                self.pair_b[base + p] = sign * (0.42 / (1.0 + 0.12 * p as f64));
            }
            self.arch_idx[r] = (r % self.n_modes) as i32;
            self.arch_coeff[r] = arch * 0.35;
        }

        let vel = velocity.clamp(0.02, 1.0) as f64;
        let eta_lin = vel.powf(1.35) * (0.55 + 1.45 * crash_k);
        let tau_c = if hard_stick { 0.00042 } else { 0.0011 };
        // 1x sample-rate Hertzian strike pulse (SAV trapezoidal is unconditionally stable)
        let total_sub = ((tau_c * sr).round() as u32).clamp(2, 400);
        self.omega1_ref = w1;
        self.pulse_step = 0;
        self.pulse_total_steps = total_sub;
        self.pulse_scale = (2.0 * eta_lin * w1) / total_sub as f64;
        self.output_level = 0.65 * vel.powf(0.8);
        let vel_ref = (w1 * eta_lin.powf(0.72).clamp(0.45, 4.5)).max(120.0);
        self.out_scale = 0.22 / vel_ref;

        // Sample-rate-invariant 1-pole filter coefficients for B20 bronze spectral shaping
        let lp_coeff = |fc: f64| -> f64 { 1.0 - (-TAU * fc.min(sr * 0.45) / sr).exp() };
        let air_rolloff_hz = clamp_f64(patch.air_rolloff_hz as f64, 5000.0, 18000.0, 11600.0);
        let air_scale = air_rolloff_hz / 11600.0;
        let air_sqrt = air_scale.sqrt();
        self.c_wash_hp = lp_coeff(3400.0);
        self.c_wash_lp = lp_coeff(5600.0);
        self.c_siz_hp = lp_coeff((6200.0 * air_sqrt).min(9000.0));
        self.c_siz_lp = lp_coeff((9200.0 * air_scale).min(16000.0));
        self.c_shim_out_lp = lp_coeff(air_rolloff_hz);
        self.c_click_lp = lp_coeff((9800.0 * air_scale).min(15000.0));
        self.c_click_hp = lp_coeff(3400.0);

        self.fdn_lp_coeff = [
            lp_coeff(7000.0 * air_sqrt) as f32,
            lp_coeff(6200.0 * air_sqrt) as f32,
            lp_coeff(5400.0 * air_sqrt) as f32,
            lp_coeff(4800.0 * air_sqrt) as f32,
        ];
        self.fdn_hp_coeff = [
            lp_coeff(2100.0) as f32,
            lp_coeff(2450.0) as f32,
            lp_coeff(2800.0) as f32,
            lp_coeff(3200.0) as f32,
        ];

        self.shimmer_mix = clamp_f64(patch.shimmer_mix as f64, 0.0, 1.0, 0.78);
        let bloom_sec = clamp_f64(patch.bloom_delay_ms as f64 * 0.001, 0.004, 0.25, 0.045);
        self.bloom_alpha_rise = 1.0 - (-1.0 / (bloom_sec * 0.40 * sr).max(1.0)).exp();
        self.bloom_attack_alpha = 1.0 - (-1.0 / ((bloom_sec * 0.45).min(0.014) * sr).max(1.0)).exp();
        self.wash_alpha_fall = 1.0 - (-1.0 / (wash_tau_sec * sr).max(1.0)).exp();
        self.sizzle_alpha_fall = 1.0 - (-1.0 / (sizzle_tau_sec * sr).max(1.0)).exp();
        self.bloom_alpha_fall = self.wash_alpha_fall;

        // Dense metallic FDN feedback capped by physical wash decay time
        let mean_delay_sec =
            (self.fdn_len[0] + self.fdn_len[1] + self.fdn_len[2] + self.fdn_len[3]) as f64 / (4.0 * sr);
        let tau_fb_cap = ((-mean_delay_sec * 4.2) / wash_tau_sec.max(0.015)).exp();
        self.fdn_base_fb = tau_fb_cap
            .min(clamp_f64(0.895 - 4.5 * avg_zeta, 0.55, 0.895, 0.86)) as f32;

        // Seed two-band crash wash & sizzle envelopes proportionally to strike velocity
        self.modal_dry_gain = if is_clamped_pair { 0.24 } else { 0.62 };
        let crash_drive = if is_clamped_pair {
            ((eta_lin - 0.02) / 0.45).clamp(0.0, 1.0)
        } else {
            ((eta_lin - 0.18) / 1.15).clamp(0.0, 1.0)
        };
        if crash_drive > 0.01 {
            let strike_amp = crash_drive * (0.85 + 0.22 * (eta_lin / 2.2).min(1.0));
            self.wash_env = self.wash_env.max(strike_amp * 1.15);
            self.sizzle_env = self.sizzle_env.max(strike_amp * 1.65);
            self.bloom_gate = self.bloom_gate.min(if is_clamped_pair { 0.65 } else { 0.38 });
        }

        let stick_attack_mult = clamp_f64(patch.stick_attack_gain as f64, 0.0, 2.0, 1.0);
        let base_click = if hard_stick { 0.26 } else { 0.16 };
        self.click_gain = base_click * self.output_level * 5.8 * stick_attack_mult;
        self.click_step = 0;
        self.click_total = ((0.0065 * sr).round() as u32).clamp(16, 1600);
        self.click_bp1 = 0.0;
        self.click_bp2 = 0.0;
        if !is_restrike {
            self.r_sav = C0_SAV.sqrt();
        }
    }

    #[inline(always)]
    fn next_noise(&mut self) -> f64 {
        let mut x = self.rng;
        if x == 0 {
            x = 0x51a7_e91d;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x as i32) as f64 * (1.0 / 2_147_483_648.0)
    }

    fn recompute_r_sav(&mut self) {
        let mut v_pot = 0.0_f64;
        for r in 0..self.n_stress {
            let base = r * PAIRS_PER_STRESS;
            let mut sr = 0.0_f64;
            for p in 0..PAIRS_PER_STRESS {
                let i = self.pair_i[base + p];
                let j = self.pair_j[base + p];
                if i >= 0 && j >= 0 {
                    sr += self.pair_b[base + p] * self.q[i as usize] * self.q[j as usize];
                }
            }
            let ai = self.arch_idx[r];
            if ai >= 0 && self.arch_coeff[r] != 0.0 {
                sr += self.arch_coeff[r] * self.q[ai as usize];
            }
            v_pot += 0.5 * self.stress_kappa[r] * sr * sr;
        }
        self.r_sav = (2.0 * v_pot + C0_SAV).sqrt();
    }

    #[inline]
    fn step_sav(&mut self, dt: f64, damp_mult: f64) -> f64 {
        let n = self.n_modes;
        if self.pulse_step < self.pulse_total_steps {
            let u = (self.pulse_step as f64 + 0.5) / self.pulse_total_steps as f64;
            let s = (PI * u).sin();
            let dv_base = self.pulse_scale * s * s;
            for k in 0..n {
                self.v[k] += dv_base * self.exc_weights[k];
            }
            self.pulse_step += 1;
            if self.pulse_step == self.pulse_total_steps && !self.has_struck_before {
                self.recompute_r_sav();
                self.has_struck_before = true;
            }
        }

        // Skip nonlinear Airy stress evaluation only once strike pulse finished & all modes decayed into tiny linear tail
        let mut max_q = 0.0_f64;
        if self.pulse_step >= self.pulse_total_steps {
            for k in 0..n {
                let aq = self.q[k].abs();
                let eq = self.v[k].abs() / self.omega[k].max(100.0);
                let amp = aq.max(eq);
                if amp > max_q {
                    max_q = amp;
                }
            }
        } else {
            max_q = 1.0;
        }

        let half_dt = 0.5 * dt;
        let quarter_dt2 = 0.25 * dt * dt;
        let is_unchoked = damp_mult <= 1.0001;
        let hi_split = n >> 1;

        if max_q < 2e-3 && self.n_stress > 0 {
            self.last_v_pot = 0.0;
            self.r_sav = C0_SAV.sqrt();
            let mut out_vel = 0.0_f64;
            let mut hi_vel = 0.0_f64;
            for k in 0..n {
                let inv_dk = if is_unchoked {
                    self.inv_dk_base[k]
                } else {
                    1.0 / (1.0 + half_dt * self.two_zeta_omega[k] * damp_mult + quarter_dt2 * self.omega2[k])
                };
                let v_bar = (self.v[k] - half_dt * self.omega2[k] * self.q[k]) * inv_dk;
                self.v[k] = 2.0 * v_bar - self.v[k];
                self.q[k] += dt * v_bar;
                let rv = self.rad_weights[k] * v_bar;
                out_vel += rv;
                if k >= hi_split {
                    hi_vel += rv;
                }
            }
            self.last_hi_vel = hi_vel;
            return out_vel;
        }

        self.grad[..n].fill(0.0);
        let mut v_pot = 0.0_f64;
        for r in 0..self.n_stress {
            let base = r * PAIRS_PER_STRESS;
            let mut sr = 0.0_f64;
            for p in 0..PAIRS_PER_STRESS {
                let i = self.pair_i[base + p];
                let j = self.pair_j[base + p];
                if i >= 0 && j >= 0 {
                    sr += self.pair_b[base + p] * self.q[i as usize] * self.q[j as usize];
                }
            }
            let ai = self.arch_idx[r];
            let ac = self.arch_coeff[r];
            if ai >= 0 && ac != 0.0 {
                sr += ac * self.q[ai as usize];
            }
            let kr = self.stress_kappa[r];
            v_pot += 0.5 * kr * sr * sr;
            let ksr = kr * sr;
            if ksr != 0.0 {
                for p in 0..PAIRS_PER_STRESS {
                    let i = self.pair_i[base + p];
                    let j = self.pair_j[base + p];
                    if i >= 0 && j >= 0 {
                        let iu = i as usize;
                        let ju = j as usize;
                        let b = self.pair_b[base + p];
                        if iu == ju {
                            self.grad[iu] += 2.0 * ksr * b * self.q[iu];
                        } else {
                            self.grad[iu] += ksr * b * self.q[ju];
                            self.grad[ju] += ksr * b * self.q[iu];
                        }
                    }
                }
                if ai >= 0 && ac != 0.0 {
                    self.grad[ai as usize] += ksr * ac;
                }
            }
        }
        self.last_v_pot = v_pot;

        let inv_denom = 1.0 / (2.0 * v_pot + C0_SAV).sqrt();
        let mut num = self.r_sav;
        let mut den = 1.0_f64;
        for k in 0..n {
            let pk = self.grad[k] * inv_denom;
            self.psi[k] = pk;
            let inv_dk = if is_unchoked {
                self.inv_dk_base[k]
            } else {
                1.0 / (1.0 + half_dt * self.two_zeta_omega[k] * damp_mult + quarter_dt2 * self.omega2[k])
            };
            let vb0 = (self.v[k] - half_dt * self.omega2[k] * self.q[k]) * inv_dk;
            let ak = half_dt * pk * inv_dk;
            self.v_bar0[k] = vb0;
            self.a_vec[k] = ak;
            num += half_dt * pk * vb0;
            den += half_dt * pk * ak;
        }
        let r_bar = num / den;
        self.r_sav = 2.0 * r_bar - self.r_sav;

        let mut out_vel = 0.0_f64;
        let mut hi_vel = 0.0_f64;
        for k in 0..n {
            let v_bar = self.v_bar0[k] - self.a_vec[k] * r_bar;
            self.v[k] = 2.0 * v_bar - self.v[k];
            self.q[k] += dt * v_bar;
            let rv = self.rad_weights[k] * v_bar;
            out_vel += rv;
            if k >= hi_split {
                hi_vel += rv;
            }
        }
        self.last_hi_vel = hi_vel;
        out_vel
    }

    #[inline]
    fn step_shimmer(&mut self, modal_norm: f64, hi_modal_norm: f64, choke_boost: f64) -> f64 {
        let stress_scale = (self.omega1_ref * self.omega1_ref * 0.85).max(1e4);
        let s_raw = (self.last_v_pot / stress_scale).sqrt() * 0.45;
        let inst_stress = s_raw / (1.0 + s_raw);
        let is_choked = choke_boost > 1.05;
        let choke_fall = if is_choked {
            // Sample-rate-invariant choke decay calibrated to 48 kHz
            let rate_hz = (0.0018 * 48_000.0 * choke_boost.sqrt()).min(0.08 * 48_000.0);
            (1.0 - (-rate_hz / self.sample_rate).exp()).clamp(0.0, 0.25)
        } else {
            0.0
        };
        let wash_fall = if is_choked { choke_fall } else { self.wash_alpha_fall };
        let sizzle_fall = if is_choked { choke_fall } else { self.sizzle_alpha_fall };

        if !is_choked && inst_stress > self.nl_stress_env {
            self.nl_stress_env += (inst_stress - self.nl_stress_env) * self.bloom_alpha_rise;
        } else {
            let tgt = if is_choked { 0.0 } else { inst_stress };
            self.nl_stress_env += (tgt - self.nl_stress_env) * wash_fall;
        }
        self.bloom_gate += (1.0 - self.bloom_gate) * self.bloom_attack_alpha;
        self.wash_env *= 1.0 - wash_fall;
        self.sizzle_env *= 1.0 - sizzle_fall;

        let bloom_shape = 0.55 + 0.45 * self.bloom_gate;
        let wash_drive = self.shimmer_mix
            * bloom_shape
            * (0.95 * self.wash_env + 0.35 * self.nl_stress_env * self.wash_env);
        let sizzle_drive = self.shimmer_mix
            * bloom_shape
            * (1.05 * self.sizzle_env + 0.40 * self.nl_stress_env * self.sizzle_env);

        // Two-band B20 bronze shimmer noise shaping
        let wn = self.next_noise();

        // Lower bronze wash band (~2.4–6.8 kHz): 2-pole HP + 2-pole LP
        self.wash_hp1 += self.c_wash_hp * (wn - self.wash_hp1);
        let w_h1 = wn - self.wash_hp1;
        self.wash_hp2 += self.c_wash_hp * (w_h1 - self.wash_hp2);
        let w_h2 = w_h1 - self.wash_hp2;
        self.wash_lp1 += self.c_wash_lp * (w_h2 - self.wash_lp1);
        self.wash_lp2 += self.c_wash_lp * (self.wash_lp1 - self.wash_lp2);
        let wash_noise = self.wash_lp2;

        // Upper bronze sizzle band (~6.2–10.8 kHz): 2-pole HP + 2-pole LP
        self.siz_hp1 += self.c_siz_hp * (wn - self.siz_hp1);
        let s_h1 = wn - self.siz_hp1;
        self.siz_hp2 += self.c_siz_hp * (s_h1 - self.siz_hp2);
        let s_h2 = s_h1 - self.siz_hp2;
        self.siz_lp1 += self.c_siz_lp * (s_h2 - self.siz_lp1);
        self.siz_lp2 += self.c_siz_lp * (self.siz_lp1 - self.siz_lp2);
        let sizzle_noise = self.siz_lp2;

        let m4 = modal_norm * 4.5;
        let mod_fac = 0.72 + 0.28 * (m4 / (1.0 + m4.abs()));
        let turb_exc = (wash_noise * wash_drive * 1.35 + sizzle_noise * sizzle_drive * 1.95) * mod_fac * 0.42;
        let fdn_in = (turb_exc + hi_modal_norm * (0.30 + 0.35 * self.shimmer_mix)) as f32;

        let y0 = self.fdn_buf[0][self.fdn_idx[0]];
        let y1 = self.fdn_buf[1][self.fdn_idx[1]];
        let y2 = self.fdn_buf[2][self.fdn_idx[2]];
        let y3 = self.fdn_buf[3][self.fdn_idx[3]];

        let h = [
            0.5 * (y0 + y1 + y2 + y3),
            0.5 * (y0 - y1 + y2 - y3),
            0.5 * (y0 + y1 - y2 - y3),
            0.5 * (y0 - y1 - y2 + y3),
        ];
        let fb = if is_choked {
            self.fdn_base_fb / (1.0 + 0.14 * (choke_boost as f32 - 1.0))
        } else {
            self.fdn_base_fb
        };
        let in_g = [1.0_f32, -0.88, 0.94, -0.82];
        for i in 0..4 {
            self.fdn_lp[i] += self.fdn_lp_coeff[i] * (h[i] - self.fdn_lp[i]);
            self.fdn_hp[i] += self.fdn_hp_coeff[i] * (self.fdn_lp[i] - self.fdn_hp[i]);
            let hp = self.fdn_lp[i] - self.fdn_hp[i];
            let idx = self.fdn_idx[i];
            self.fdn_buf[i][idx] = hp * fb + fdn_in * in_g[i];
            self.fdn_idx[i] = if idx + 1 >= self.fdn_len[i] { 0 } else { idx + 1 };
        }
        let fdn_out = (0.34 * (y0 - y1 + y2 - y3)) as f64;
        let raw_shim = fdn_out * 0.96 + (sizzle_noise * sizzle_drive * mod_fac * 0.18);
        self.shim_out_lp1 += self.c_shim_out_lp * (raw_shim - self.shim_out_lp1);
        self.shim_out_lp2 += self.c_shim_out_lp * (self.shim_out_lp1 - self.shim_out_lp2);
        self.shim_out_lp2
    }

    #[inline]
    pub fn render_sample(&mut self) -> (f32, f32) {
        if !self.active || self.n_modes == 0 {
            return (0.0, 0.0);
        }
        self.age_samples += 1;
        let dt = 1.0 / self.sample_rate;
        let dc_r = (-TAU * 28.0 / self.sample_rate).exp();

        let v0 = self.step_sav(dt, self.choke_boost);
        let modal_norm = v0 * self.out_scale;
        let hi_norm = self.last_hi_vel * self.out_scale;
        let shimmer = self.step_shimmer(modal_norm, hi_norm, self.choke_boost);

        let mut click = 0.0_f64;
        if self.click_step < self.click_total {
            let u = self.click_step as f64 / self.click_total as f64;
            let env = (PI * (u * 4.0).min(0.5)).sin() * (-3.2 * u).exp();
            let wn = self.next_noise();
            self.click_bp1 += self.c_click_lp * (wn - self.click_bp1);
            self.click_bp2 += self.c_click_hp * (self.click_bp1 - self.click_bp2);
            click = (self.click_bp1 - self.click_bp2) * env * self.click_gain;
            self.click_step += 1;
        }

        let raw = (modal_norm * self.modal_dry_gain + shimmer * 1.88) * self.output_level + click;
        let dc = raw - self.dc_x1 + dc_r * self.dc_y1;
        self.dc_x1 = raw;
        self.dc_y1 = if dc.abs() < 1e-22 { 0.0 } else { dc };
        if !dc.is_finite() {
            self.reset();
            return (0.0, 0.0);
        }

        let x = dc * 1.15;
        let safe = (x / (1.0 + x.abs() * 0.35)).clamp(-0.98, 0.98);
        let out = safe as f32;
        let min_age = (self.sample_rate * 0.045) as u64;
        if out.abs() < 2e-5 && self.age_samples > min_age {
            self.quiet_samples += 1;
            if self.quiet_samples > (self.sample_rate * 0.12) as u32 {
                self.active = false;
            }
        } else {
            self.quiet_samples = 0;
        }
        (out * self.pan_l, out * self.pan_r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_plate_cymbal_crashes_and_chokes_cleanly_without_nan() {
        let mut voice = VkPlateVoice::new(0, 48_000.0);
        let patch = VkPlatePatch::default_b20_crash_cymbal();
        voice.trigger(60, 0.9, 245.0, false, 1.0, &patch);
        let mut energy = 0.0_f32;
        for _ in 0..9600 {
            let (l, r) = voice.render_sample();
            assert!(l.is_finite() && r.is_finite());
            energy += l * l + r * r;
        }
        assert!(energy > 0.5, "Cymbal crash energy too low: {energy}");

        // Engage viscoelastic choke -> energy should decay rapidly
        voice.set_choke(true);
        for _ in 0..4800 {
            let (l, r) = voice.render_sample();
            assert!(l.is_finite() && r.is_finite());
        }
        let mut choked_e = 0.0_f32;
        for _ in 0..1024 {
            let (l, r) = voice.render_sample();
            choked_e += l * l + r * r;
        }
        assert!(choked_e < 0.01, "Choke did not damp cymbal cleanly: {choked_e}");
    }

    #[test]
    fn vk_plate_closed_hihat_decays_crisply_and_restrikes_cleanly() {
        let mut voice = VkPlateVoice::new(1, 48_000.0);
        let mut patch = VkPlatePatch::default_b20_crash_cymbal();
        patch.crash_sensitivity = 2.2;
        patch.bloom_delay_ms = 6.0;
        patch.shimmer_mix = 0.96;
        patch.arch_ratio = 0.0;
        patch.wash_decay_sec = 0.036;
        patch.sizzle_decay_sec = 0.025;
        patch.air_rolloff_hz = 15_800.0;
        patch.stick_attack_gain = 0.28;
        patch.bronze_damping = 25.0;

        // Multi-round strikes while ringing
        for round in 0..3 {
            voice.trigger(42, 0.85, 350.26, true, 1.0, &patch);
            let mut attack_e = 0.0_f32;
            for _ in 0..2400 {
                let (l, r) = voice.render_sample();
                assert!(l.is_finite() && r.is_finite(), "Non-finite hi-hat sample on round {round}");
                assert!(l.abs() <= 1.5 && r.abs() <= 1.5, "Spike on round {round}: {l}, {r}");
                attack_e += l * l + r * r;
            }
            assert!(attack_e > 0.05, "Closed hi-hat attack energy too low on round {round}: {attack_e}");
        }

        // After 250 ms tail, closed hi-hat should have decayed sharply
        for _ in 0..12_000 {
            let (l, r) = voice.render_sample();
            assert!(l.is_finite() && r.is_finite());
        }
        let mut tail_e = 0.0_f32;
        for _ in 0..1024 {
            let (l, r) = voice.render_sample();
            tail_e += l * l + r * r;
        }
        assert!(tail_e < 0.005, "Closed hi-hat did not decay crisply: {tail_e}");
    }
}
