//! Studio-grade rotary macro knob widget bound to `nih_plug::prelude::Param` + `ParamSetter`,
//! with context-aware physical instrument macro labels and hover descriptions.

use std::f32::consts::TAU;

use nih_plug::prelude::{Param, ParamSetter};
use nih_plug_egui::egui::{
    self, Align2, Color32, FontFamily, FontId, Pos2, Response, Sense, Stroke, Ui, Vec2, Widget,
};

use super::theme::{
    BG_CARD_INNER, BG_ELEVATED, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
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
        }
    }

    pub fn with_norm_override(mut self, norm: Option<f32>) -> Self {
        self.norm_override = norm;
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
        let total_size = Vec2::new((self.diameter + 34.0).max(78.0), self.diameter + 36.0);
        let (rect, mut response) = ui.allocate_exact_size(total_size, Sense::click_and_drag());

        let drag_mem_id = response.id.with("knob_norm_accum");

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
                    0.0055
                };
                // Vertical drag up increases, horizontal drag right also subtly assists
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
        }

        let val_str = match self.norm_override {
            Some(n) => self.param.normalized_value_to_string(n, true),
            None => self.param.to_string(),
        };
        let hover_txt = if let Some(hint) = self.physics_hint {
            format!(
                "{} ({}): {}\n{}\nDrag vertically (Shift = fine, Double-click / Ctrl+click = reset)",
                self.label,
                self.param.name(),
                val_str,
                hint
            )
        } else {
            format!(
                "{} ({}): {}\nDrag vertically (Shift = fine, Double-click / Ctrl+click = reset)",
                self.label,
                self.param.name(),
                val_str
            )
        };
        response = response.on_hover_text(hover_txt);

        if ui.is_rect_visible(rect) {
            let painter = ui.painter();
            let knob_center = Pos2::new(rect.center().x, rect.top() + self.diameter * 0.5 + 3.0);
            let outer_r = self.diameter * 0.46;
            let body_r = self.diameter * 0.34;

            let unmod_norm = self.current_norm().clamp(0.0, 1.0);
            let mod_norm = self
                .norm_override
                .unwrap_or_else(|| self.param.modulated_normalized_value())
                .clamp(0.0, 1.0);

            // Background arc track
            draw_arc(
                painter,
                knob_center,
                outer_r,
                ARC_START_RAD,
                ARC_SWEEP_RAD,
                Stroke::new(3.2_f32, BG_CARD_INNER),
                28,
            );

            // Active value arc
            if mod_norm > 0.003 {
                let glow = Color32::from_rgba_unmultiplied(
                    self.accent.r(),
                    self.accent.g(),
                    self.accent.b(),
                    if response.hovered() || response.dragged() {
                        255
                    } else {
                        215
                    },
                );
                draw_arc(
                    painter,
                    knob_center,
                    outer_r,
                    ARC_START_RAD,
                    ARC_SWEEP_RAD * mod_norm,
                    Stroke::new(3.4_f32, glow),
                    ((28.0 * mod_norm).ceil() as usize).max(3),
                );
            }

            // Rotor body + rim
            let cap_fill = if response.dragged() {
                Color32::from_rgb(32, 44, 66)
            } else if response.hovered() {
                Color32::from_rgb(28, 39, 58)
            } else {
                BG_ELEVATED
            };
            painter.circle_filled(knob_center, body_r, cap_fill);
            painter.circle_stroke(
                knob_center,
                body_r,
                Stroke::new(
                    1.2_f32,
                    if response.hovered() || response.dragged() {
                        self.accent
                    } else {
                        BORDER_SUBTLE
                    },
                ),
            );

            // Pointer needle
            let angle = ARC_START_RAD + ARC_SWEEP_RAD * unmod_norm;
            let dir = Vec2::new(angle.cos(), angle.sin());
            let p_inner = knob_center + dir * (body_r * 0.28);
            let p_outer = knob_center + dir * (body_r * 0.84);
            painter.line_segment([p_inner, p_outer], Stroke::new(2.1_f32, TEXT_PRIMARY));
            painter.circle_filled(knob_center, 2.0, TEXT_MUTED);

            // Context-aware parameter subtitle/label
            let label_y = knob_center.y + outer_r + 9.0;
            painter.text(
                Pos2::new(rect.center().x, label_y),
                Align2::CENTER_CENTER,
                self.label,
                FontId::new(10.5, FontFamily::Proportional),
                TEXT_SECONDARY,
            );

            // Live formatted value
            painter.text(
                Pos2::new(rect.center().x, label_y + 13.0),
                Align2::CENTER_CENTER,
                &val_str,
                FontId::new(10.0, FontFamily::Monospace),
                if response.dragged() || response.hovered() {
                    self.accent
                } else {
                    TEXT_PRIMARY
                },
            );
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
