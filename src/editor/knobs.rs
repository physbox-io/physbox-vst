//! Studio-grade rotary macro knob widget bound to `nih_plug::prelude::Param` + `ParamSetter`,
//! with context-aware physical instrument macro labels and hover descriptions.

use std::f32::consts::TAU;

use nih_plug::prelude::{Param, ParamSetter};
use nih_plug_egui::egui::{
    self, Align2, Color32, CornerRadius, FontFamily, FontId, Key, Pos2, Rect, Response, Sense,
    Stroke, StrokeKind, TextEdit, TextureId, Ui, Vec2, Widget,
};

use super::theme::{
    lerp_color, paint_gaussian_glow, with_alpha, BG_CARD_INNER, BG_ELEVATED, BORDER_SUBTLE,
    TEXT_PRIMARY, TEXT_SECONDARY,
};

const ARC_START_RAD: f32 = 0.75 * std::f32::consts::PI; // 135 deg (bottom-left)
const ARC_SWEEP_RAD: f32 = 1.50 * std::f32::consts::PI; // 270 deg sweep -> 45 deg (bottom-right)

/// Instrument family grouping for context-aware physical macro knob subtitles/labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacroUiMode {
    WindBore,
    BowedString,
    ModalOrPluck,
}

/// Context-aware display labels and hover hints for the 8 studio macro rotary knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MacroKnobLabels {
    pub master_gain: &'static str,
    pub breath_drive: &'static str,
    pub embouchure_brightness: &'static str,
    pub bell_damping: &'static str,
    pub vibrato_depth: &'static str,
    pub reverb_mix: &'static str,
    pub attack_ms: &'static str,
    pub release_ms: &'static str,

    pub hint_master_gain: &'static str,
    pub hint_breath_drive: &'static str,
    pub hint_embouchure_brightness: &'static str,
    pub hint_bell_damping: &'static str,
    pub hint_vibrato_depth: &'static str,
    pub hint_reverb_mix: &'static str,
    pub hint_attack_ms: &'static str,
    pub hint_release_ms: &'static str,
}

impl MacroKnobLabels {
    pub const fn for_mode(mode: MacroUiMode) -> Self {
        match mode {
            MacroUiMode::WindBore => Self {
                master_gain: "Gain",
                breath_drive: "Breath kPa",
                embouchure_brightness: "Embouchure",
                bell_damping: "Bell / Mute",
                vibrato_depth: "Vibrato",
                reverb_mix: "Room Reverb",
                attack_ms: "Attack",
                release_ms: "Release",

                hint_master_gain: "Master stereo output gain",
                hint_breath_drive: "Blowing pressure / pneumatic reservoir drive (kPa)",
                hint_embouchure_brightness: "Reed / lip embouchure tension & overtone brightness",
                hint_bell_damping: "Bell cutoff radiation & hand/cup mute damping",
                hint_vibrato_depth: "Diaphragm / embouchure pitch & breath vibrato",
                hint_reverb_mix: "Studio room acoustic reflections mix",
                hint_attack_ms: "Tonguing / breath articulation attack time",
                hint_release_ms: "Air-column release decay time",
            },
            MacroUiMode::BowedString => Self {
                master_gain: "Gain",
                breath_drive: "Bow Force",
                embouchure_brightness: "Bow Pos (β)",
                bell_damping: "High Sheen",
                vibrato_depth: "Vibrato",
                reverb_mix: "Room Reverb",
                attack_ms: "Bow Attack",
                release_ms: "Ring Decay",

                hint_master_gain: "Master stereo output gain",
                hint_breath_drive:
                    "Schelleng normal bow force (Flautando <-> Helmholtz Lock <-> Raucous)",
                hint_embouchure_brightness:
                    "Normalized bow contact position β (Sul Tasto <-> Sul Ponticello)",
                hint_bell_damping: "Belgian bridge-hill sheen & viscoelastic string Q",
                hint_vibrato_depth: "Delayed left-hand rolling finger vibrato depth",
                hint_reverb_mix: "Concert chamber / hall reflections mix",
                hint_attack_ms: "Horsehair rosin bite & Helmholtz stick-slip bloom",
                hint_release_ms: "Sympathetic open-string & 3D soundbox release ring",
            },
            MacroUiMode::ModalOrPluck => Self {
                master_gain: "Gain",
                breath_drive: "Strike Drive",
                embouchure_brightness: "Hit Pos (ξ)",
                bell_damping: "Material Q",
                vibrato_depth: "Chorus/Vib",
                reverb_mix: "Room Reverb",
                attack_ms: "Attack",
                release_ms: "Damp Rel",

                hint_master_gain: "Master stereo output gain",
                hint_breath_drive: "Hertzian mallet / plectrum impact velocity drive",
                hint_embouchure_brightness:
                    "Spatial strike / pluck coordinate ξ (Center Fundamental <-> Edge Overtones)",
                hint_bell_damping: "Structural material Q & modal sustain scaling",
                hint_vibrato_depth: "Sympathetic shimmer / vibrato modulation depth",
                hint_reverb_mix: "Studio room acoustic reflections mix",
                hint_attack_ms: "Mallet / plectrum contact onset softness",
                hint_release_ms: "Damper release decay time",
            },
        }
    }

    pub const fn labels_array(&self) -> [&'static str; 8] {
        [
            self.master_gain,
            self.breath_drive,
            self.embouchure_brightness,
            self.bell_damping,
            self.vibrato_depth,
            self.reverb_mix,
            self.attack_ms,
            self.release_ms,
        ]
    }
}

pub struct MacroKnob<'a, P: Param> {
    param: &'a P,
    setter: &'a ParamSetter<'a>,
    label: &'a str,
    physics_hint: Option<&'a str>,
    accent: Color32,
    diameter: f32,
    /// Standalone-host normalized value (the host cannot write `FloatParam` directly).
    norm_override: Option<f32>,
    /// Optional embedded machined aluminum knob cap texture (`knob_cap.png`).
    cap_texture: Option<TextureId>,
    /// Optional smooth radial Gaussian bloom texture (`glow_disc.png`).
    glow_texture: Option<TextureId>,
}

impl<'a, P: Param> MacroKnob<'a, P> {
    pub fn new(
        param: &'a P,
        setter: &'a ParamSetter<'a>,
        label: &'a str,
        accent: Color32,
    ) -> Self {
        Self {
            param,
            setter,
            label,
            physics_hint: None,
            accent,
            diameter: 48.0,
            norm_override: None,
            cap_texture: None,
            glow_texture: None,
        }
    }

    pub fn with_norm_override(mut self, norm: Option<f32>) -> Self {
        self.norm_override = norm;
        self
    }

    pub fn with_cap_texture(mut self, tex: Option<TextureId>) -> Self {
        self.cap_texture = tex;
        self
    }

    pub fn with_glow_texture(mut self, tex: Option<TextureId>) -> Self {
        self.glow_texture = tex;
        self
    }

    #[inline]
    fn current_norm(&self) -> f32 {
        self.norm_override
            .unwrap_or_else(|| self.param.unmodulated_normalized_value())
    }

    pub fn with_hint(mut self, hint: &'a str) -> Self {
        self.physics_hint = Some(hint);
        self
    }

    pub fn with_diameter(mut self, diameter: f32) -> Self {
        self.diameter = diameter;
        self
    }

    fn set_normalized(&self, norm: f32) {
        let clamped = norm.clamp(0.0, 1.0);
        let plain = self.param.preview_plain(clamped);
        if self.norm_override.is_some() {
            if (clamped - self.current_norm()).abs() > 1.0e-6 {
                self.setter.set_parameter(self.param, plain);
            }
        } else if plain != self.param.unmodulated_plain_value() {
            self.setter.set_parameter(self.param, plain);
        }
    }

    fn reset_to_default(&self) {
        self.setter.begin_set_parameter(self.param);
        self.setter
            .set_parameter(self.param, self.param.default_plain_value());
        self.setter.end_set_parameter(self.param);
    }
}

impl<P: Param> Widget for MacroKnob<'_, P> {
    fn ui(self, ui: &mut Ui) -> Response {
        let is_hero = self.diameter >= 64.0;
        let label_font = if is_hero { 11.5 } else { 10.2 };
        let val_font = if is_hero { 10.5 } else { 9.5 };
        let footer_h = if is_hero { 44.0 } else { 37.0 };
        let total_size = Vec2::new(
            (self.diameter + if is_hero { 36.0 } else { 24.0 }).max(64.0),
            self.diameter + footer_h,
        );
        let (rect, mut response) = ui.allocate_exact_size(total_size, Sense::click_and_drag());

        let drag_mem_id = response.id.with("knob_norm_accum");
        let edit_open_id = response.id.with("knob_text_edit_open");
        let edit_buf_id = response.id.with("knob_text_edit_buf");

        let val_str = match self.norm_override {
            Some(n) => self.param.normalized_value_to_string(n, true),
            None => self.param.to_string(),
        };

        let knob_center = Pos2::new(rect.center().x, rect.top() + self.diameter * 0.5 + 5.0);
        let outer_r = self.diameter * 0.49;
        let body_r = self.diameter * 0.40;
        let label_y = knob_center.y + outer_r + if is_hero { 12.0 } else { 9.0 };
        let pill_rect = Rect::from_center_size(
            Pos2::new(rect.center().x, label_y + if is_hero { 16.0 } else { 13.5 }),
            Vec2::new((total_size.x - 10.0).max(58.0), if is_hero { 18.0 } else { 15.5 }),
        );

        let mut is_editing = ui.memory(|m| m.data.get_temp::<bool>(edit_open_id).unwrap_or(false));

        let clicked_pill = response.clicked()
            && !ui.input(|i| i.modifiers.command || i.modifiers.ctrl)
            && response
                .interact_pointer_pos()
                .map(|p| pill_rect.expand(2.0).contains(p))
                .unwrap_or(false);

        if (response.secondary_clicked() || clicked_pill) && !is_editing {
            is_editing = true;
            ui.memory_mut(|m| {
                m.data.insert_temp(edit_open_id, true);
                m.data.insert_temp(edit_buf_id, val_str.clone());
            });
        }

        if !is_editing {
            if response.double_clicked()
                || (response.clicked() && ui.input(|i| i.modifiers.command || i.modifiers.ctrl))
            {
                self.reset_to_default();
                response.mark_changed();
            } else {
                if response.drag_started() {
                    self.setter.begin_set_parameter(self.param);
                    ui.memory_mut(|m| {
                        m.data.insert_temp(drag_mem_id, self.current_norm());
                    });
                }

                if response.dragged() {
                    let delta = response.drag_delta();
                    let sensitivity = if ui.input(|i| i.modifiers.shift) {
                        0.00085
                    } else {
                        0.0052
                    };
                    let step = (-delta.y + 0.35 * delta.x) * sensitivity;
                    let prev = ui.memory(|m| {
                        m.data
                            .get_temp::<f32>(drag_mem_id)
                            .unwrap_or_else(|| self.current_norm())
                    });
                    let next = (prev + step).clamp(0.0, 1.0);
                    ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
                    self.set_normalized(next);
                    response.mark_changed();
                }

                if response.drag_stopped() {
                    self.setter.end_set_parameter(self.param);
                }

                // Mouse-wheel nudge while hovered
                if response.hovered() {
                    let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll_y.abs() > 0.25 {
                        let step_scale = if ui.input(|i| i.modifiers.shift) {
                            0.0004
                        } else {
                            0.0018
                        };
                        let next = (self.current_norm() + scroll_y * step_scale).clamp(0.0, 1.0);
                        self.setter.begin_set_parameter(self.param);
                        self.set_normalized(next);
                        self.setter.end_set_parameter(self.param);
                        response.mark_changed();
                    }
                }
            }
        }

        let hover_txt = if let Some(hint) = self.physics_hint {
            format!(
                "{} ({}): {}\n{}\nDrag / Scroll (Shift = fine) · Click value to type · Double-click = reset",
                self.label,
                self.param.name(),
                val_str,
                hint
            )
        } else {
            format!(
                "{} ({}): {}\nDrag / Scroll (Shift = fine) · Click value to type · Double-click = reset",
                self.label,
                self.param.name(),
                val_str
            )
        };
        if !is_editing {
            response = response.on_hover_text(hover_txt);
        }

        if ui.is_rect_visible(rect) {
            let painter = ui.painter();

            let unmod_norm = self.current_norm().clamp(0.0, 1.0);
            let mod_norm = self
                .norm_override
                .unwrap_or_else(|| self.param.modulated_normalized_value())
                .clamp(0.0, 1.0);
            let active_hl = response.hovered() || response.dragged() || is_editing;

            // Subtle machined dial tick marks around the 270 deg sweep
            let tick_count = if is_hero { 15usize } else { 11usize };
            for i in 0..tick_count {
                let frac = i as f32 / (tick_count - 1) as f32;
                let a = ARC_START_RAD + ARC_SWEEP_RAD * frac;
                let dir = Vec2::new(a.cos(), a.sin());
                let lit = frac <= mod_norm + 0.01;
                let major = i == 0 || i == tick_count - 1 || i == tick_count / 2;
                let t0 = knob_center + dir * (outer_r + 2.2);
                let t1 = knob_center + dir * (outer_r + if major { 5.4 } else { 3.6 });
                painter.line_segment(
                    [t0, t1],
                    Stroke::new(
                        if major { 1.3_f32 } else { 0.85_f32 },
                        if lit {
                            with_alpha(self.accent, 185)
                        } else {
                            with_alpha(BORDER_SUBTLE, 130)
                        },
                    ),
                );
            }

            // Recessed dark arc track
            draw_arc(
                painter,
                knob_center,
                outer_r,
                ARC_START_RAD,
                ARC_SWEEP_RAD,
                Stroke::new(if is_hero { 4.2_f32 } else { 3.4_f32 }, BG_CARD_INNER),
                30,
            );

            // Genuine optical Gaussian neon arc bloom along the active sweep (silky, zero crayon edges!)
            if mod_norm > 0.003 {
                let segs = ((32.0 * mod_norm).ceil() as usize).max(3);
                let sweep = ARC_SWEEP_RAD * mod_norm;

                // Stamp smooth radial Gaussian discs along the active arc for real optical bloom
                let bloom_pts = ((16.0 * mod_norm).ceil() as usize).max(2);
                let bloom_r = if is_hero { 16.0 } else { 11.5 };
                let bloom_a = if active_hl { 72u8 } else { 48u8 };
                for i in 0..=bloom_pts {
                    let t = i as f32 / bloom_pts as f32;
                    let a = ARC_START_RAD + sweep * t;
                    let pt = knob_center + Vec2::new(a.cos(), a.sin()) * outer_r;
                    paint_gaussian_glow(painter, self.glow_texture, pt, bloom_r, self.accent, bloom_a);
                }

                // Crisp luminous neon tube + white-hot inner filament
                draw_arc(
                    painter,
                    knob_center,
                    outer_r,
                    ARC_START_RAD,
                    sweep,
                    Stroke::new(
                        if is_hero { 3.2_f32 } else { 2.4_f32 },
                        self.accent,
                    ),
                    segs,
                );
                draw_arc(
                    painter,
                    knob_center,
                    outer_r,
                    ARC_START_RAD,
                    sweep,
                    Stroke::new(
                        if is_hero { 1.3_f32 } else { 1.0_f32 },
                        lerp_color(self.accent, Color32::WHITE, if active_hl { 0.65 } else { 0.45 }),
                    ),
                    segs,
                );
            }

            // Photorealistic machined aluminum knob cap sprite (or clean vector fallback)
            if let Some(tex_id) = self.cap_texture {
                // `knob_cap.png` has outer radius at ~0.85 of half-size, so expand rect slightly
                let sprite_size = Vec2::splat(body_r * 2.36);
                let sprite_rect = Rect::from_center_size(knob_center, sprite_size);
                let tint = if response.dragged() {
                    Color32::from_rgb(255, 255, 255)
                } else if response.hovered() {
                    Color32::from_rgb(245, 248, 255)
                } else {
                    Color32::from_rgb(232, 236, 244)
                };
                painter.image(
                    tex_id,
                    sprite_rect,
                    Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                    tint,
                );
            } else {
                painter.circle_filled(knob_center, body_r, BG_ELEVATED);
                painter.circle_stroke(
                    knob_center,
                    body_r,
                    Stroke::new(1.2_f32, if active_hl { self.accent } else { BORDER_SUBTLE }),
                );
            }

            // Crisp neon-lit hardware indicator line & LED pip on the rotating cap
            let angle = ARC_START_RAD + ARC_SWEEP_RAD * unmod_norm;
            let dir = Vec2::new(angle.cos(), angle.sin());
            let p_inner = knob_center + dir * (body_r * 0.24);
            let p_outer = knob_center + dir * (body_r * 0.72);
            painter.line_segment(
                [p_inner, p_outer],
                Stroke::new(if is_hero { 2.6_f32 } else { 2.0_f32 }, Color32::from_rgb(238, 244, 255)),
            );
            paint_gaussian_glow(
                painter,
                self.glow_texture,
                p_outer,
                if is_hero { 10.5 } else { 7.5 },
                self.accent,
                if active_hl { 185 } else { 125 },
            );
            painter.circle_filled(
                p_outer,
                if is_hero { 2.3 } else { 1.8 },
                lerp_color(self.accent, Color32::WHITE, 0.35),
            );

            // Etched parameter label
            painter.text(
                Pos2::new(rect.center().x, label_y),
                Align2::CENTER_CENTER,
                self.label,
                FontId::new(label_font, FontFamily::Proportional),
                if active_hl { TEXT_PRIMARY } else { TEXT_SECONDARY },
            );

            // Value readout pill
            if !is_editing {
                painter.rect_filled(
                    pill_rect,
                    CornerRadius::same(5),
                    if active_hl {
                        with_alpha(self.accent, 26)
                    } else {
                        Color32::from_rgba_unmultiplied(11, 11, 13, 210)
                    },
                );
                painter.rect_stroke(
                    pill_rect,
                    CornerRadius::same(5),
                    Stroke::new(
                        1.0_f32,
                        if active_hl {
                            with_alpha(self.accent, 150)
                        } else {
                            with_alpha(BORDER_SUBTLE, 95)
                        },
                    ),
                    StrokeKind::Inside,
                );
                painter.text(
                    pill_rect.center(),
                    Align2::CENTER_CENTER,
                    &val_str,
                    FontId::new(val_font, FontFamily::Monospace),
                    if active_hl {
                        lerp_color(self.accent, Color32::WHITE, 0.22)
                    } else {
                        TEXT_PRIMARY
                    },
                );
            }
        }

        // Inline typeable numeric input inside the pill rect when editing
        if is_editing {
            let mut buf = ui.memory(|m| {
                m.data
                    .get_temp::<String>(edit_buf_id)
                    .unwrap_or_else(|| val_str.clone())
            });
            let edit_resp = ui.put(
                pill_rect.expand2(Vec2::new(2.0, 1.5)),
                TextEdit::singleline(&mut buf)
                    .font(FontId::new(val_font, FontFamily::Monospace))
                    .horizontal_align(egui::Align::Center)
                    .frame(true),
            );
            if !edit_resp.has_focus() && !edit_resp.lost_focus() {
                edit_resp.request_focus();
            }
            let pressed_enter = ui.input(|i| i.key_pressed(Key::Enter));
            let pressed_esc = ui.input(|i| i.key_pressed(Key::Escape));

            if pressed_enter || edit_resp.lost_focus() {
                if !pressed_esc {
                    if let Some(parsed_norm) = self.param.string_to_normalized_value(buf.trim()) {
                        self.setter.begin_set_parameter(self.param);
                        self.set_normalized(parsed_norm);
                        self.setter.end_set_parameter(self.param);
                        response.mark_changed();
                    }
                }
                ui.memory_mut(|m| {
                    m.data.insert_temp(edit_open_id, false);
                });
            } else if pressed_esc {
                ui.memory_mut(|m| {
                    m.data.insert_temp(edit_open_id, false);
                });
            } else {
                ui.memory_mut(|m| {
                    m.data.insert_temp(edit_buf_id, buf);
                });
            }
        }

        response
    }
}

fn draw_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start_rad: f32,
    sweep_rad: f32,
    stroke: Stroke,
    segments: usize,
) {
    let steps = segments.max(2);
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let a = (start_rad + sweep_rad * t) % TAU;
        pts.push(center + Vec2::new(a.cos(), a.sin()) * radius);
    }
    painter.add(egui::Shape::line(pts, stroke));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_aware_macro_knob_labels_match_instrument_physics() {
        let wind = MacroKnobLabels::for_mode(MacroUiMode::WindBore);
        assert_eq!(
            wind.labels_array(),
            [
                "Gain",
                "Breath kPa",
                "Embouchure",
                "Bell / Mute",
                "Vibrato",
                "Room Reverb",
                "Attack",
                "Release",
            ]
        );

        let bowed = MacroKnobLabels::for_mode(MacroUiMode::BowedString);
        assert_eq!(
            bowed.labels_array(),
            [
                "Gain",
                "Bow Force",
                "Bow Pos (β)",
                "High Sheen",
                "Vibrato",
                "Room Reverb",
                "Bow Attack",
                "Ring Decay",
            ]
        );

        let modal = MacroKnobLabels::for_mode(MacroUiMode::ModalOrPluck);
        assert_eq!(
            modal.labels_array(),
            [
                "Gain",
                "Strike Drive",
                "Hit Pos (ξ)",
                "Material Q",
                "Chorus/Vib",
                "Room Reverb",
                "Attack",
                "Damp Rel",
            ]
        );
    }
}
