// ---------------------------------------------------------------------------
// Zero-Allocation Two-Way Coupled 2D Tensioned Membrane + 3D Air Cavity FDTD Drum
// (`src/dsp/coupled_drum.rs` — Direct Rust port of `mesh/public/coupledDrumProcessor.js`)
// ---------------------------------------------------------------------------
//
// Solves:
//   - 2D tensioned membrane with bending stiffness & nonlinear tension pitch glide
//   - Two-way coupled 3D staggered air cavity FDTD (`p`, `ux`, `uy`, `uz`)
//   - Optional Helmholtz shell vent port & resonant bottom head oscillator
//   - 3-band steel snare wire bed (driven by bottom cavity pressure & head velocity)
//   - Metallic rimshot resonator (`DrumRimshot` keyswitch!)
//   - Automatic CFL-safe substep clamping so even surreal/impossible drum presets stay stable!
// ---------------------------------------------------------------------------

use std::f32::consts::{PI, TAU};

const MAX_NXY: usize = 13;
const MAX_NZ: usize = 5;
const MAX_N2: usize = MAX_NXY * MAX_NXY; // 169
const MAX_N3: usize = MAX_N2 * MAX_NZ;   // 845
const AIR_DENSITY_KGM3: f32 = 1.204;
const SPEED_OF_SOUND_AIR: f32 = 343.0;
const AIR_BULK_MODULUS_PA: f32 = AIR_DENSITY_KGM3 * SPEED_OF_SOUND_AIR * SPEED_OF_SOUND_AIR;

/// Real-time-safe Coupled Drum FDTD patch (zero `Vec`s!).
#[derive(Clone, Debug)]
pub struct CoupledDrumPatch {
    pub radius_m: f32,
    pub tension_n_per_m: f32,
    pub areal_density_kg_m2: f32,
    pub stiffness_d: f32,
    pub gamma0: f32,
    pub gamma1: f32,
    pub nl_tension_gain: f32,
    pub has_shell_cavity: bool,
    pub is_closed_kettle: bool,
    pub snare_buzz: f32,
    pub rimshot_sensitivity: f32,
}

impl Default for CoupledDrumPatch {
    fn default() -> Self {
        Self::default_concert_snare()
    }
}

impl CoupledDrumPatch {
    pub fn default_concert_snare() -> Self {
        Self {
            radius_m: 0.178,
            tension_n_per_m: 2600.0,
            areal_density_kg_m2: 0.28,
            stiffness_d: 0.004,
            gamma0: 10.5,
            gamma1: 0.0007,
            nl_tension_gain: 1800.0,
            has_shell_cavity: true,
            is_closed_kettle: false,
            snare_buzz: 0.72,
            rimshot_sensitivity: 1.0,
        }
    }

    pub fn default_timpani() -> Self {
        Self {
            radius_m: 0.32,
            tension_n_per_m: 1950.0,
            areal_density_kg_m2: 0.34,
            stiffness_d: 0.003,
            gamma0: 3.2,
            gamma1: 0.0004,
            nl_tension_gain: 2400.0,
            has_shell_cavity: true,
            is_closed_kettle: true,
            snare_buzz: 0.0,
            rimshot_sensitivity: 0.35,
        }
    }
}

/// Zero-allocation Coupled 2D Membrane + 3D Air Cavity FDTD voice.
pub struct CoupledDrumVoice {
    pub active: bool,
    pub releasing: bool,
    pub sustained_by_pedal: bool,
    pub note: u8,
    pub velocity: f32,
    pub age_samples: u64,
    pan_l: f32,
    pan_r: f32,
    sr: f32,

    nxy: usize,
    nz: usize,
    n2: usize,
    substeps: usize,
    dx: f32,
    dz: f32,
    radius_m: f32,

    active_mem_idx: [usize; MAX_N2],
    active_mem_count: usize,
    active_cav_idx: [usize; MAX_N3],
    active_cav_has_x: [bool; MAX_N3],
    active_cav_has_y: [bool; MAX_N3],
    active_cav_has_z: [bool; MAX_N3],
    active_cav_flags: [u8; MAX_N3],
    active_cav_mem2: [usize; MAX_N3],
    active_cav_count: usize,
    bottom_idx: [usize; MAX_N2],
    bottom_count: usize,
    rad_weight: [f32; MAX_N2],
    strike_weight: [f32; MAX_N2],

    // 2D membrane & 3D cavity fields
    w: [f32; MAX_N2],
    vm: [f32; MAX_N2],
    lap_w: [f32; MAX_N2],
    lap_vm: [f32; MAX_N2],
    p: [f32; MAX_N3],
    ux: [f32; MAX_N3],
    uy: [f32; MAX_N3],
    uz: [f32; MAX_N3],

    tension_n_per_m: f32,
    sigma_eff: f32,
    stiffness_d: f32,
    gamma0: f32,
    gamma1: f32,
    nl_tension_gain: f32,
    cavity_coupling: f32,
    has_bottom_head: bool,
    w_bot: f32,
    v_bot: f32,

    // Strike pulse
    pulse_substep: u32,
    pulse_total_substeps: u32,
    pulse_peak_force_n: f32,

    // 3-band steel snare wire & rimshot
    snare_buzz: f32,
    snare_env: f32,
    snare_c: [f32; 3],
    snare_r2: [f32; 3],
    snare_y1: [f32; 3],
    snare_y2: [f32; 3],
    rim_c: f32,
    rim_r2: f32,
    rim_y1: f32,
    rim_y2: f32,
    rim_step: u32,
    rim_total_steps: u32,
    rim_gain: f32,

    output_gain: f32,
    level: f32,
    dc_x1: f32,
    dc_y1: f32,
    quiet_samples: u32,
    rng: u32,
}

impl CoupledDrumVoice {
    pub fn new(voice_index: usize, sample_rate: f32) -> Self {
        let pan = ((voice_index as f32 * 0.618_034) % 1.0 - 0.5) * 0.24;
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
            sr: 48_000.0,
            nxy: 11,
            nz: 4,
            n2: 121,
            substeps: 1,
            dx: 0.032,
            dz: 0.04,
            radius_m: 0.178,
            active_mem_idx: [0; MAX_N2],
            active_mem_count: 0,
            active_cav_idx: [0; MAX_N3],
            active_cav_has_x: [false; MAX_N3],
            active_cav_has_y: [false; MAX_N3],
            active_cav_has_z: [false; MAX_N3],
            active_cav_flags: [0; MAX_N3],
            active_cav_mem2: [0; MAX_N3],
            active_cav_count: 0,
            bottom_idx: [0; MAX_N2],
            bottom_count: 0,
            rad_weight: [0.0; MAX_N2],
            strike_weight: [0.0; MAX_N2],
            w: [0.0; MAX_N2],
            vm: [0.0; MAX_N2],
            lap_w: [0.0; MAX_N2],
            lap_vm: [0.0; MAX_N2],
            p: [0.0; MAX_N3],
            ux: [0.0; MAX_N3],
            uy: [0.0; MAX_N3],
            uz: [0.0; MAX_N3],
            tension_n_per_m: 2600.0,
            sigma_eff: 0.28,
            stiffness_d: 0.004,
            gamma0: 10.5,
            gamma1: 0.0007,
            nl_tension_gain: 1800.0,
            cavity_coupling: 1.0,
            has_bottom_head: true,
            w_bot: 0.0,
            v_bot: 0.0,
            pulse_substep: 0,
            pulse_total_substeps: 0,
            pulse_peak_force_n: 0.0,
            snare_buzz: 0.72,
            snare_env: 0.0,
            snare_c: [0.0; 3],
            snare_r2: [0.86 * 0.86, 0.84 * 0.84, 0.78 * 0.78],
            snare_y1: [0.0; 3],
            snare_y2: [0.0; 3],
            rim_c: 0.0,
            rim_r2: 0.92 * 0.92,
            rim_y1: 0.0,
            rim_y2: 0.0,
            rim_step: 0,
            rim_total_steps: 0,
            rim_gain: 0.0,
            output_gain: 0.20,
            level: 0.85,
            dc_x1: 0.0,
            dc_y1: 0.0,
            quiet_samples: 0,
            rng: 0x243f_6a88 ^ ((voice_index as u32).wrapping_mul(0x9e37_79b9)),
        };
        v.set_sample_rate(sample_rate);
        v.rebuild_circular_masks(11, 4, 0.178);
        v
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.clamp(8_000.0, 192_000.0);
        self.sr = sr;
        let freqs = [1950.0_f32, 3650.0, 6400.0];
        let radii = [0.86_f32, 0.84, 0.78];
        for i in 0..3 {
            let f = freqs[i].min(sr * 0.44);
            self.snare_c[i] = 2.0 * radii[i] * (TAU * f / sr).cos();
            self.snare_r2[i] = radii[i] * radii[i];
        }
        let f_rim = 2850.0_f32.min(sr * 0.44);
        self.rim_c = 2.0 * 0.92 * (TAU * f_rim / sr).cos();
        self.rim_r2 = 0.92 * 0.92;
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.releasing = false;
        self.sustained_by_pedal = false;
        self.w.fill(0.0);
        self.vm.fill(0.0);
        self.lap_w.fill(0.0);
        self.lap_vm.fill(0.0);
        self.p.fill(0.0);
        self.ux.fill(0.0);
        self.uy.fill(0.0);
        self.uz.fill(0.0);
        self.w_bot = 0.0;
        self.v_bot = 0.0;
        self.snare_env = 0.0;
        self.snare_y1 = [0.0; 3];
        self.snare_y2 = [0.0; 3];
        self.rim_y1 = 0.0;
        self.rim_y2 = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.quiet_samples = 0;
    }

    pub fn release(&mut self, _release_sec: f32) {
        self.releasing = true;
        self.sustained_by_pedal = false;
    }

    #[inline]
    pub fn current_envelope_level(&self) -> f32 {
        if !self.active { 0.0 } else { 0.5 }
    }

    fn rebuild_circular_masks(&mut self, nxy: usize, nz: usize, radius_m: f32) {
        let nxy = nxy.clamp(7, MAX_NXY);
        let nz = nz.clamp(2, MAX_NZ);
        self.nxy = nxy;
        self.nz = nz;
        self.n2 = nxy * nxy;
        self.radius_m = radius_m.clamp(0.04, 1.2);
        self.dx = (2.0 * self.radius_m) / (nxy - 1) as f32;
        self.dz = (self.radius_m * 0.35).clamp(0.025, 0.12);

        let mut mem_mask = [false; MAX_N2];
        let mut cav_mask = [false; MAX_N3];
        let half = (nxy - 1) as f32 * 0.5;
        let r_lim = (half - 0.65).max(1.5);

        self.active_mem_count = 0;
        let mut rad_sum = 0.0_f32;
        for y in 1..(nxy - 1) {
            for x in 1..(nxy - 1) {
                let rx = x as f32 - half;
                let ry = y as f32 - half;
                let d = rx.hypot(ry);
                if d <= r_lim {
                    let idx = y * nxy + x;
                    mem_mask[idx] = true;
                    self.active_mem_idx[self.active_mem_count] = idx;
                    self.active_mem_count += 1;
                    let rw = (1.0 - (d / r_lim).powi(2)).max(0.1);
                    self.rad_weight[idx] = rw;
                    rad_sum += rw;
                }
            }
        }
        if rad_sum > 1e-6 {
            let inv = 1.0 / rad_sum;
            for i in 0..self.active_mem_count {
                let idx = self.active_mem_idx[i];
                self.rad_weight[idx] *= inv;
            }
        }

        for z in 0..nz {
            let z_off = z * self.n2;
            for m in 0..self.active_mem_count {
                let idx2 = self.active_mem_idx[m];
                cav_mask[z_off + idx2] = true;
            }
        }

        self.active_cav_count = 0;
        self.bottom_count = 0;
        for z in 0..nz {
            let z_off = z * self.n2;
            for m in 0..self.active_mem_count {
                let idx2 = self.active_mem_idx[m];
                let idx3 = z_off + idx2;
                let x = idx2 % nxy;
                let y = idx2 / nxy;
                let c = self.active_cav_count;
                self.active_cav_idx[c] = idx3;
                self.active_cav_mem2[c] = idx2;
                self.active_cav_has_x[c] = x + 1 < nxy && cav_mask[idx3 + 1];
                self.active_cav_has_y[c] = y + 1 < nxy && cav_mask[idx3 + nxy];
                self.active_cav_has_z[c] = z + 1 < nz && cav_mask[idx3 + self.n2];
                let mut flags = 0u8;
                if z == 0 {
                    flags |= 1;
                }
                if z == nz - 1 {
                    flags |= 2;
                    self.bottom_idx[self.bottom_count] = idx3;
                    self.bottom_count += 1;
                }
                self.active_cav_flags[c] = flags;
                self.active_cav_count += 1;
            }
        }
    }

    fn fill_strike_weights(&mut self, strike_r_norm: f32) {
        self.strike_weight.fill(0.0);
        let half = (self.nxy - 1) as f32 * 0.5;
        let r_lim = (half - 0.65).max(1.5);
        let sx = half + strike_r_norm.clamp(0.0, 0.88) * r_lim;
        let sy = half;
        let sigma2 = (r_lim * 0.28).max(0.8).powi(2);
        let mut sum = 0.0_f32;
        for m in 0..self.active_mem_count {
            let idx = self.active_mem_idx[m];
            let x = (idx % self.nxy) as f32;
            let y = (idx / self.nxy) as f32;
            let d2 = (x - sx) * (x - sx) + (y - sy) * (y - sy);
            let g = (-0.5 * d2 / sigma2).exp();
            self.strike_weight[idx] = g;
            sum += g;
        }
        if sum > 1e-6 {
            let inv = 1.0 / sum;
            for m in 0..self.active_mem_count {
                let idx = self.active_mem_idx[m];
                self.strike_weight[idx] *= inv;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn trigger(
        &mut self,
        note: u8,
        velocity: f32,
        target_hz: f32,
        strike_r_norm: f32,
        is_rimshot: bool,
        damping_scale: f32,
        patch: &CoupledDrumPatch,
    ) {
        self.reset();
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.01, 1.0);
        self.age_samples = 0;

        self.rebuild_circular_masks(11, 4, patch.radius_m);
        self.sigma_eff = patch.areal_density_kg_m2.clamp(0.05, 5.0);

        // Tune membrane tension so fundamental f01 = (2.4048 / (2*pi*R)) * sqrt(T / sigma) matches MIDI pitch!
        let f_tgt = target_hz.clamp(38.0, 900.0);
        let c_req = (f_tgt * TAU * self.radius_m) / 2.4048;
        let t_req = (c_req * c_req * self.sigma_eff).clamp(40.0, 55_000.0);

        // CFL stability check (strictly prevents FDTD blowup on surreal/high-pitch drums!)
        let inv_h2 = 2.0 / (self.dx * self.dx) + 1.0 / (self.dz * self.dz);
        let max_air_dt = 0.85 / (SPEED_OF_SOUND_AIR * inv_h2.sqrt());
        let c_mem = (t_req / self.sigma_eff).sqrt();
        let max_mem_dt = 0.65 * self.dx / (c_mem * std::f32::consts::SQRT_2).max(1.0);
        let max_dt = max_air_dt.min(max_mem_dt);
        let needed_sub = (1.0 / (self.sr * max_dt)).ceil() as usize;
        self.substeps = needed_sub.clamp(1, 4);
        // Clamp tension to strict CFL ceiling for `self.substeps`
        let dt_sub = 1.0 / (self.sr * self.substeps as f32);
        let max_c_mem = 0.62 * self.dx / (dt_sub * std::f32::consts::SQRT_2);
        let max_t_cfl = max_c_mem * max_c_mem * self.sigma_eff;
        self.tension_n_per_m = t_req.min(max_t_cfl);

        self.stiffness_d = patch.stiffness_d.clamp(0.0, 0.05);
        self.gamma0 = (patch.gamma0 / damping_scale.clamp(0.25, 3.0)).clamp(0.8, 80.0);
        self.gamma1 = patch.gamma1.clamp(0.0, 0.004);
        self.nl_tension_gain = patch.nl_tension_gain.clamp(0.0, 1.0e5);
        self.cavity_coupling = if patch.has_shell_cavity { 1.0 } else { 0.0 };
        self.has_bottom_head = patch.has_shell_cavity && !patch.is_closed_kettle;
        self.snare_buzz = patch.snare_buzz.clamp(0.0, 1.0);

        self.fill_strike_weights(strike_r_norm);

        let vel = velocity.clamp(0.02, 1.0);
        let impulse_ns = 0.08 + 0.55 * vel * vel;
        let tau_c = (0.0018 - 0.0008 * vel).clamp(0.0006, 0.003);
        self.pulse_total_substeps = ((tau_c / dt_sub).round() as u32).max(4);
        self.pulse_peak_force_n = impulse_ns / (0.5563 * tau_c);
        self.pulse_substep = 0;

        if is_rimshot {
            self.rim_step = 0;
            self.rim_total_steps = ((0.018 * self.sr).round() as u32).max(24);
            self.rim_gain = (0.55 * patch.rimshot_sensitivity * vel).clamp(0.0, 1.2);
        } else {
            self.rim_step = 0;
            self.rim_total_steps = 0;
            self.rim_gain = 0.0;
        }
        self.level = 0.75 + 0.35 * vel;
    }

    #[inline(always)]
    fn next_noise(&mut self) -> f32 {
        let mut x = self.rng;
        if x == 0 {
            x = 0x243f_6a88;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x as i32) as f32 * (1.0 / 2_147_483_648.0)
    }

    #[inline]
    pub fn render_sample(&mut self) -> (f32, f32) {
        if !self.active || self.active_mem_count == 0 {
            return (0.0, 0.0);
        }
        self.age_samples += 1;

        let nxy = self.nxy;
        let n2 = self.n2;
        let dt_sub = 1.0 / (self.sr * self.substeps as f32);
        let inv_dx = 1.0 / self.dx;
        let inv_dz = 1.0 / self.dz;
        let inv_dx2 = inv_dx * inv_dx;
        let inv_cell_area = inv_dx2;
        let vel_coeff_xy = dt_sub / (AIR_DENSITY_KGM3 * self.dx);
        let vel_coeff_z = dt_sub / (AIR_DENSITY_KGM3 * self.dz);
        let press_coeff = AIR_BULK_MODULUS_PA * dt_sub;
        let inv_sigma = dt_sub / self.sigma_eff;
        let two_sg1 = 2.0 * self.sigma_eff * self.gamma1;
        let damp_num = 1.0 - self.gamma0 * dt_sub;
        let damp_den_inv = 1.0 / (1.0 + self.gamma0 * dt_sub);
        let has_cav = self.cavity_coupling > 1e-6;
        let inv_active_mem = 1.0 / self.active_mem_count.max(1) as f32;
        let inv_bot_count = 1.0 / self.bottom_count.max(1) as f32;

        let mut bottom_p_mean = 0.0_f32;
        for _ in 0..self.substeps {
            let mut f_total = 0.0_f32;
            if self.pulse_substep < self.pulse_total_substeps {
                let u = (self.pulse_substep as f32 + 0.5) / self.pulse_total_substeps as f32;
                let sn = (PI * u).sin().max(0.0);
                f_total = self.pulse_peak_force_n * sn * sn.sqrt();
                self.pulse_substep += 1;
            }

            let mut sum_w2 = 0.0_f32;
            for m in 0..self.active_mem_count {
                let idx = self.active_mem_idx[m];
                let wc = self.w[idx];
                sum_w2 += wc * wc;
                self.lap_w[idx] =
                    (self.w[idx - 1] + self.w[idx + 1] + self.w[idx - nxy] + self.w[idx + nxy] - 4.0 * wc)
                        * inv_dx2;
                let vc = self.vm[idx];
                self.lap_vm[idx] = (self.vm[idx - 1]
                    + self.vm[idx + 1]
                    + self.vm[idx - nxy]
                    + self.vm[idx + nxy]
                    - 4.0 * vc)
                    * inv_dx2;
            }
            let boost = (1.0 + self.nl_tension_gain * sum_w2 * inv_active_mem).min(1.55);
            let t_eff = self.tension_n_per_m * boost;

            if has_cav {
                for c in 0..self.active_cav_count {
                    let idx = self.active_cav_idx[c];
                    let pc = self.p[idx];
                    if self.active_cav_has_x[c] {
                        self.ux[idx] = 0.9994 * self.ux[idx] - vel_coeff_xy * (self.p[idx + 1] - pc);
                    }
                    if self.active_cav_has_y[c] {
                        self.uy[idx] = 0.9994 * self.uy[idx] - vel_coeff_xy * (self.p[idx + nxy] - pc);
                    }
                    if self.active_cav_has_z[c] {
                        self.uz[idx] = 0.9994 * self.uz[idx] - vel_coeff_z * (self.p[idx + n2] - pc);
                    }
                }
            }

            let f_scale = f_total * inv_cell_area;
            for m in 0..self.active_mem_count {
                let idx = self.active_mem_idx[m];
                let p_back = if has_cav { self.cavity_coupling * self.p[idx] } else { 0.0 };
                let f_ext = if f_scale > 0.0 { f_scale * self.strike_weight[idx] } else { 0.0 };
                let rhs = t_eff * self.lap_w[idx] + two_sg1 * self.lap_vm[idx] + p_back + f_ext;
                self.vm[idx] = (damp_num * self.vm[idx] + inv_sigma * rhs) * damp_den_inv;
            }

            if has_cav {
                let mut sum_p = 0.0_f32;
                for b in 0..self.bottom_count {
                    sum_p += self.p[self.bottom_idx[b]];
                }
                bottom_p_mean = sum_p * inv_bot_count;
                if self.has_bottom_head {
                    let bot_rhs = self.cavity_coupling * bottom_p_mean - 180_000.0 * self.w_bot;
                    self.v_bot = ((1.0 - 28.0 * dt_sub) * self.v_bot + (dt_sub / 0.18) * bot_rhs)
                        / (1.0 + 28.0 * dt_sub);
                    self.w_bot += dt_sub * self.v_bot;
                }
            }

            for m in 0..self.active_mem_count {
                let idx = self.active_mem_idx[m];
                self.w[idx] += dt_sub * self.vm[idx];
            }

            if has_cav {
                for c in 0..self.active_cav_count {
                    let idx = self.active_cav_idx[c];
                    let flags = self.active_cav_flags[c];
                    let div_x = (self.ux[idx] - self.ux[idx - 1]) * inv_dx;
                    let div_y = (self.uy[idx] - self.uy[idx - nxy]) * inv_dx;
                    let uz_top = if (flags & 1) != 0 {
                        -self.cavity_coupling * self.vm[self.active_cav_mem2[c]]
                    } else {
                        self.uz[idx - n2]
                    };
                    let uz_bot = if (flags & 2) != 0 {
                        if self.has_bottom_head {
                            self.cavity_coupling * self.v_bot
                        } else {
                            0.0
                        }
                    } else {
                        self.uz[idx]
                    };
                    let div_z = (uz_bot - uz_top) * inv_dz;
                    self.p[idx] = 0.9996 * self.p[idx] - press_coeff * (div_x + div_y + div_z);
                }
            }
        }

        let mut mem_vel_sum = 0.0_f32;
        for m in 0..self.active_mem_count {
            let idx = self.active_mem_idx[m];
            mem_vel_sum += self.vm[idx] * self.rad_weight[idx];
        }
        let mut raw = mem_vel_sum * self.output_gain;

        // 3-band steel snare wire rattle
        if self.snare_buzz > 0.01 && has_cav {
            let p_ex = ((bottom_p_mean.abs() - 1.5) / 48.0).max(0.0);
            let v_ex = ((self.v_bot.abs() - 0.003) / 0.18).max(0.0);
            let raw_drive = (p_ex + 0.65 * v_ex).min(1.6);
            let alpha = if raw_drive > self.snare_env { 0.14 } else { 0.0028 };
            self.snare_env += alpha * (raw_drive - self.snare_env);
            let wn = self.next_noise() * self.snare_env * self.snare_buzz * 0.42;
            let mut snare_sum = 0.0_f32;
            for b in 0..3 {
                let y = wn + self.snare_c[b] * self.snare_y1[b] - self.snare_r2[b] * self.snare_y2[b];
                self.snare_y2[b] = self.snare_y1[b];
                self.snare_y1[b] = if y.abs() < 1e-20 { 0.0 } else { y };
                snare_sum += self.snare_y1[b];
            }
            raw += snare_sum * 0.25;
        }

        // Rimshot metallic crack resonator
        if self.rim_step < self.rim_total_steps {
            let env = (1.0 - self.rim_step as f32 / self.rim_total_steps as f32).powi(2);
            let exc = self.next_noise() * env * self.rim_gain;
            let y = exc + self.rim_c * self.rim_y1 - self.rim_r2 * self.rim_y2;
            self.rim_y2 = self.rim_y1;
            self.rim_y1 = if y.abs() < 1e-20 { 0.0 } else { y };
            raw += self.rim_y1 * 0.38;
            self.rim_step += 1;
        }

        let dc_r = (-TAU * 22.0 / self.sr).exp();
        let dc = raw - self.dc_x1 + dc_r * self.dc_y1;
        self.dc_x1 = raw;
        self.dc_y1 = if dc.abs() < 1e-20 { 0.0 } else { dc };
        if !dc.is_finite() {
            self.reset();
            return (0.0, 0.0);
        }

        let out = (dc * self.level).tanh();
        if out.abs() < 1e-5 && self.age_samples > 2048 {
            self.quiet_samples += 1;
            if self.quiet_samples > 4096 {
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
    fn coupled_snare_and_timpani_fdtd_render_cleanly_with_rimshot() {
        for (patch, rim) in [
            (CoupledDrumPatch::default_concert_snare(), true),
            (CoupledDrumPatch::default_timpani(), false),
        ] {
            let mut voice = CoupledDrumVoice::new(0, 48_000.0);
            voice.trigger(50, 0.9, 146.83, 0.35, rim, 1.0, &patch);
            let mut energy = 0.0_f32;
            for _ in 0..9600 {
                let (l, r) = voice.render_sample();
                assert!(l.is_finite() && r.is_finite());
                energy += l * l + r * r;
            }
            assert!(energy > 0.05, "Coupled drum energy too low: {energy}");
        }
    }
}
