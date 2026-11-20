//! Studio-grade dark acoustic CAD & synthesizer visual theme for the Mesh VST/CLAP editor.

use nih_plug_egui::egui::{
    self, Color32, Context, CornerRadius, FontFamily, FontId, Frame, Margin, RichText, Stroke, Ui,
    Visuals,
};

pub const BG_CANVAS: Color32 = Color32::from_rgb(10, 14, 22);
pub const BG_CARD: Color32 = Color32::from_rgb(16, 22, 34);
pub const BG_CARD_INNER: Color32 = Color32::from_rgb(11, 16, 26);
pub const BG_ELEVATED: Color32 = Color32::from_rgb(24, 33, 49);
pub const BG_HOVER: Color32 = Color32::from_rgb(33, 45, 66);

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(34, 46, 68);
pub const BORDER_ACTIVE: Color32 = Color32::from_rgb(56, 189, 248);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 242, 250);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(148, 163, 184);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(94, 110, 133);

pub const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248);
pub const ACCENT_CYAN_DIM: Color32 = Color32::from_rgba_premultiplied(14, 48, 68, 190);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const ACCENT_EMERALD: Color32 = Color32::from_rgb(16, 185, 129);
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(167, 139, 250);
pub const ACCENT_ROSE: Color32 = Color32::from_rgb(244, 63, 94);

/// Applies the Mesh studio dark visual theme once when the editor context is initialized.
pub fn apply_studio_theme(ctx: &Context) {
    let mut visuals = Visuals::dark();
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = BG_CARD;
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.extreme_bg_color = BG_CARD_INNER;
    visuals.faint_bg_color = BG_CARD;
    visuals.override_text_color = Some(TEXT_PRIMARY);

    let cr6 = CornerRadius::same(6);
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = cr6;

    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = cr6;

    visuals.widgets.hovered.bg_fill = BG_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT_CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2_f32, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = cr6;

    visuals.widgets.active.bg_fill = Color32::from_rgb(26, 62, 92);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(26, 62, 92);
    visuals.widgets.active.bg_stroke = Stroke::new(1.2_f32, ACCENT_CYAN);
    visuals.widgets.active.fg_stroke = Stroke::new(1.4_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = cr6;

    visuals.selection.bg_fill = Color32::from_rgb(20, 82, 120);
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT_CYAN);

    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(9.0, 5.0);
    style.spacing.window_margin = Margin::same(10);
    ctx.set_style(style);
}

/// Standard elevated studio card container.
pub fn studio_card() -> Frame {
    Frame::NONE
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
}

/// Compact header bar frame.
pub fn header_bar_frame() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgb(14, 19, 30))
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 8))
}

/// Renders a uppercase section label with a small colored indicator dot.
pub fn section_heading(ui: &mut Ui, title: &str, accent: Color32) {
    ui.horizontal(|ui| {
        let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), egui::Sense::hover());
        ui.painter()
            .circle_filled(dot_rect.center(), 3.2, accent);
        ui.label(
            RichText::new(title)
                .font(FontId::new(11.0, FontFamily::Proportional))
                .strong()
                .color(TEXT_SECONDARY),
        );
    });
}

/// Renders a crisp physical telemetry badge pill (`label: value`).
pub fn telemetry_badge(ui: &mut Ui, label: &str, value: &str, accent: Color32) {
    Frame::NONE
        .fill(BG_CARD_INNER)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.label(
                    RichText::new(label)
                        .font(FontId::new(10.0, FontFamily::Proportional))
                        .color(TEXT_MUTED),
                );
                ui.label(
                    RichText::new(value)
                        .font(FontId::new(11.0, FontFamily::Monospace))
                        .strong()
                        .color(accent),
                );
            });
        });
}
