//! Boutique Hardware Synth visual theme, Neon Hardware Gamut color extractor,
//! and tactile recessed-bezel / glow primitives for PhysBox Acoustic VST.

use nih_plug_egui::egui::{
    self, Color32, Context, CornerRadius, FontFamily, FontId, Frame, Margin, Pos2, Rect, RichText,
    Stroke, StrokeKind, Ui, Visuals,
};

use crate::preset::{InstrumentKind, StringMaterialId};

pub const BG_CANVAS: Color32 = Color32::from_rgb(15, 15, 17);
pub const BG_CARD: Color32 = Color32::from_rgb(23, 23, 26);
pub const BG_CARD_INNER: Color32 = Color32::from_rgb(11, 11, 13);
pub const BG_ELEVATED: Color32 = Color32::from_rgb(35, 35, 39);
pub const BG_HOVER: Color32 = Color32::from_rgb(46, 46, 52);

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(52, 52, 58);
pub const BORDER_ACTIVE: Color32 = Color32::from_rgb(56, 214, 255);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(242, 242, 244);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(168, 168, 176);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(112, 112, 120);

pub const ACCENT_CYAN: Color32 = Color32::from_rgb(46, 224, 255);
pub const ACCENT_CYAN_DIM: Color32 = Color32::from_rgba_premultiplied(14, 52, 68, 190);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(255, 178, 56);
pub const ACCENT_EMERALD: Color32 = Color32::from_rgb(44, 238, 164);
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(176, 136, 255);
pub const ACCENT_ROSE: Color32 = Color32::from_rgb(255, 76, 138);

/// Harmonized neon accent pair for any loaded `.meshvst` instrument (factory or custom user export).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstrumentAccent {
    pub primary: Color32,
    pub secondary: Color32,
    pub from_png: bool,
}

impl InstrumentAccent {
    /// Deterministic physical fallback when a `.meshvst` has no PNG or a purely grayscale render.
    pub fn fallback_for_physics(
        kind: InstrumentKind,
        is_autonomous_flap: bool,
        string_material: Option<StringMaterialId>,
    ) -> Self {
        let hue_deg = if is_autonomous_flap {
            334.0 // Hot magenta-rose
        } else if let Some(mat) = string_material {
            match mat {
                StringMaterialId::Gut => 34.0,    // Warm amber-gold
                StringMaterialId::Bronze => 22.0, // Burnished copper-coral
                StringMaterialId::Steel => 196.0, // Crisp electric cyan
                StringMaterialId::Nylon => 272.0, // Soft electric violet
            }
        } else {
            match kind {
                InstrumentKind::WindBore => 192.0,        // Electric cyan
                InstrumentKind::BowedString => 36.0,      // Luminous amber-gold
                InstrumentKind::ModalPercussion => 154.0, // Neon mint-emerald
                InstrumentKind::PluckedString => 16.0,    // Warm coral-gold
            }
        };
        let (primary, secondary) = neon_pair_from_hue(hue_deg);
        Self {
            primary,
            secondary,
            from_png: false,
        }
    }
}

/// Converts a hue in degrees `[0..360)` into a vibrant electric `(primary, secondary)` pair
/// inside the Neon Hardware Gamut (steering clear of dull dark-cobalt blues).
pub fn neon_pair_from_hue(hue_deg: f32) -> (Color32, Color32) {
    let h1 = hue_deg.rem_euclid(360.0);
    // Keep out of low-luminance dark cobalt blue (200..265°) -> snap to electric cyan or neon violet
    let h1_safe = if (200.0..236.0).contains(&h1) {
        186.0
    } else if (236.0..268.0).contains(&h1) {
        280.0
    } else {
        h1
    };
    let h2 = (h1_safe + 44.0).rem_euclid(360.0);
    (hsv_to_color32(h1_safe, 0.88, 1.00), hsv_to_color32(h2, 0.84, 0.98))
}

/// Extracts a harmonized neon `(primary, secondary)` accent from any decoded RGBA8 3D preview PNG
/// using a chroma-weighted 24-bin hue histogram. Runs ONCE per preset load (O(1) per frame).
/// Returns `None` if the image is predominantly neutral/grayscale so the caller uses the physical fallback.
pub fn extract_neon_accent_from_rgba(
    rgba8: &[u8],
    width: u32,
    height: u32,
) -> Option<InstrumentAccent> {
    let total_px = (width as usize).saturating_mul(height as usize);
    if total_px == 0 || rgba8.len() < total_px * 4 {
        return None;
    }

    const BINS: usize = 24;
    let mut bin_weight = [0.0_f32; BINS];
    let mut bin_cos = [0.0_f32; BINS];
    let mut bin_sin = [0.0_f32; BINS];

    // Stride so we sample ~3000 pixels regardless of PNG resolution
    let stride = (total_px / 3000).max(1);
    let mut sampled = 0usize;
    let mut chromatic = 0usize;

    let mut px = 0usize;
    while px < total_px {
        let base = px * 4;
        let a = rgba8[base + 3];
        if a >= 128 {
            sampled += 1;
            let r = rgba8[base] as f32 / 255.0;
            let g = rgba8[base + 1] as f32 / 255.0;
            let b = rgba8[base + 2] as f32 / 255.0;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let delta = max_c - min_c;
            let v = max_c;
            let s = if max_c > 1e-5 { delta / max_c } else { 0.0 };

            // Ignore dark backgrounds, pure white speculars, and neutral grays
            if v > 0.20 && s > 0.16 && !(v > 0.95 && s < 0.22) {
                chromatic += 1;
                let mut hue_deg = if delta < 1e-5 {
                    0.0
                } else if (max_c - r).abs() < 1e-6 {
                    60.0 * (((g - b) / delta).rem_euclid(6.0))
                } else if (max_c - g).abs() < 1e-6 {
                    60.0 * (((b - r) / delta) + 2.0)
                } else {
                    60.0 * (((r - g) / delta) + 4.0)
                };
                if hue_deg < 0.0 {
                    hue_deg += 360.0;
                }
                let w = s * s * v;
                let bin = ((hue_deg / 360.0) * (BINS as f32)).floor() as usize % BINS;
                let rad = hue_deg.to_radians();
                bin_weight[bin] += w;
                bin_cos[bin] += rad.cos() * w;
                bin_sin[bin] += rad.sin() * w;
            }
        }
        px += stride;
    }

    // Require at least 1.5% chromatic pixels; otherwise treat as monochrome/metallic and use fallback
    if sampled == 0 || (chromatic as f32) / (sampled as f32) < 0.015 {
        return None;
    }

    let mut best_bin = 0usize;
    let mut best_w = 0.0_f32;
    for (i, &w) in bin_weight.iter().enumerate() {
        if w > best_w {
            best_w = w;
            best_bin = i;
        }
    }
    if best_w <= 1e-5 {
        return None;
    }

    // Smooth circular mean over the winning bin and its two immediate neighbors
    let prev = (best_bin + BINS - 1) % BINS;
    let next = (best_bin + 1) % BINS;
    let sum_cos = bin_cos[prev] + bin_cos[best_bin] + bin_cos[next];
    let sum_sin = bin_sin[prev] + bin_sin[best_bin] + bin_sin[next];
    let mean_hue = sum_sin.atan2(sum_cos).to_degrees().rem_euclid(360.0);

    let (primary, secondary) = neon_pair_from_hue(mean_hue);
    Some(InstrumentAccent {
        primary,
        secondary,
        from_png: true,
    })
}

fn hsv_to_color32(h_deg: f32, s: f32, v: f32) -> Color32 {
    let h = h_deg.rem_euclid(360.0) / 60.0;
    let c = v * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let m = v - c;
    let (r1, g1, b1) = if h < 1.0 {
        (c, x, 0.0)
    } else if h < 2.0 {
        (x, c, 0.0)
    } else if h < 3.0 {
        (0.0, c, x)
    } else if h < 4.0 {
        (0.0, x, c)
    } else if h < 5.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    Color32::from_rgb(
        ((r1 + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((g1 + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((b1 + m) * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

#[inline]
pub fn with_alpha(c: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

#[inline]
pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let r = (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t).round() as u8;
    let g = (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t).round() as u8;
    let bl = (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t).round() as u8;
    Color32::from_rgb(r, g, bl)
}

/// Paints a soft multi-layer neon LED bloom around a circle.
pub fn paint_neon_circle_glow(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    color: Color32,
    intensity: f32,
) {
    let k = intensity.clamp(0.0, 1.4);
    if k <= 0.01 {
        return;
    }
    painter.circle_filled(
        center,
        radius * 2.0,
        with_alpha(color, (14.0 * k).min(255.0) as u8),
    );
    painter.circle_filled(
        center,
        radius * 1.4,
        with_alpha(color, (32.0 * k).min(255.0) as u8),
    );
    painter.circle_filled(
        center,
        radius * 1.08,
        with_alpha(color, (62.0 * k).min(255.0) as u8),
    );
}

/// Paints a genuine 9-slice optical Gaussian neon-tube glow (`neon_frame_glow.png`) around `rect`,
/// plus a crisp white-hot glass filament core right on the tube centerline. Zero banding, zero chunky outlines!
pub fn paint_neon_frame_9slice(
    painter: &egui::Painter,
    neon_tex: Option<egui::TextureId>,
    rect: Rect,
    corner_radius: u8,
    color: Color32,
    intensity: f32,
) {
    let e = intensity.clamp(0.0, 1.0);
    if let Some(tex) = neon_tex {
        // `neon_frame_glow.png` is 128x128 with pad=24px, corner_r=22px, and 48px corner slices.
        // Scale by 0.48x -> pad_out = 11.5px, corner_r = 10.5px (matches CornerRadius 10-12 cleanly!).
        let scale = 0.48_f32;
        let pad_out = 24.0_f32 * scale;
        let slice_px = 48.0_f32 * scale;
        let u_s = 48.0_f32 / 128.0_f32;

        let outer = rect.expand(pad_out);
        let x0 = outer.left();
        let x1 = (outer.left() + slice_px).min(outer.center().x);
        let x2 = (outer.right() - slice_px).max(outer.center().x);
        let x3 = outer.right();

        let y0 = outer.top();
        let y1 = (outer.top() + slice_px).min(outer.center().y);
        let y2 = (outer.bottom() - slice_px).max(outer.center().y);
        let y3 = outer.bottom();

        let xs = [x0, x1, x2, x3];
        let ys = [y0, y1, y2, y3];
        let us = [0.0_f32, u_s, 1.0 - u_s, 1.0];
        let vs = [0.0_f32, u_s, 1.0 - u_s, 1.0];

        let glow_tint = with_alpha(color, (110.0 + 100.0 * e).min(220.0) as u8);
        for row in 0..3 {
            for col in 0..3 {
                if row == 1 && col == 1 {
                    continue; // Inner fade already reached exact 0.0 inside the 48px slice!
                }
                let r = Rect::from_min_max(Pos2::new(xs[col], ys[row]), Pos2::new(xs[col + 1], ys[row + 1]));
                let uv = Rect::from_min_max(Pos2::new(us[col], vs[row]), Pos2::new(us[col + 1], vs[row + 1]));
                if r.width() > 0.5 && r.height() > 0.5 {
                    painter.image(tex, r, uv, glow_tint);
                }
            }
        }
    }

    // Crisp white-hot glass neon filament right on the tube centerline
    let filament = lerp_color(color, Color32::WHITE, 0.50);
    painter.rect_stroke(
        rect,
        CornerRadius::same(corner_radius),
        Stroke::new(1.2_f32, with_alpha(filament, (165.0 + 75.0 * e).min(245.0) as u8)),
        StrokeKind::Inside,
    );
}

/// Paints a clean, restrained 1px hairline accent border (zero chunky/overlapping outlines).
pub fn paint_recessed_bay_glow(
    painter: &egui::Painter,
    rect: Rect,
    corner_radius: u8,
    accent: Color32,
    energy: f32,
) {
    let e = energy.clamp(0.0, 1.0);
    painter.rect_stroke(
        rect,
        CornerRadius::same(corner_radius),
        Stroke::new(1.0_f32, with_alpha(accent, (38.0 + 72.0 * e) as u8)),
        StrokeKind::Inside,
    );
}

/// Paints a smooth optical Gaussian light bloom using the embedded `glow_disc.png` texture.
pub fn paint_gaussian_glow(
    painter: &egui::Painter,
    glow_tex: Option<egui::TextureId>,
    center: Pos2,
    radius: f32,
    color: Color32,
    alpha: u8,
) {
    if alpha == 0 || radius <= 1.0 {
        return;
    }
    if let Some(tex) = glow_tex {
        let rect = Rect::from_center_size(center, egui::vec2(radius * 2.0, radius * 2.0));
        painter.image(
            tex,
            rect,
            Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
            with_alpha(color, alpha),
        );
    }
}

/// Paints a razor-clean, subtle neon hairline accent bar.
pub fn paint_neon_segment_glow(
    painter: &egui::Painter,
    a: Pos2,
    b: Pos2,
    color: Color32,
    intensity: f32,
) {
    let k = intensity.clamp(0.0, 1.4);
    if k <= 0.01 {
        return;
    }
    painter.line_segment(
        [a, b],
        Stroke::new(1.2_f32, with_alpha(color, (110.0 * k).min(210.0) as u8)),
    );
}

/// Paints a crisp oscilloscope polyline with a tight, clean glow underneath.
pub fn paint_neon_polyline(
    painter: &egui::Painter,
    pts: Vec<Pos2>,
    color: Color32,
    core_width: f32,
) {
    if pts.len() < 2 {
        return;
    }
    painter.add(egui::Shape::line(
        pts.clone(),
        Stroke::new(core_width * 2.4, with_alpha(color, 44)),
    ));
    painter.add(egui::Shape::line(
        pts,
        Stroke::new(core_width, lerp_color(color, Color32::WHITE, 0.18)),
    ));
}

/// Applies the Boutique Hardware dark visual theme once when the editor context initializes.
pub fn apply_studio_theme(ctx: &Context) {
    let mut visuals = Visuals::dark();
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = BG_CARD;
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.extreme_bg_color = BG_CARD_INNER;
    visuals.faint_bg_color = BG_CARD;
    visuals.override_text_color = Some(TEXT_PRIMARY);

    let cr7 = CornerRadius::same(7);
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = cr7;

    visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(32, 32, 36, 225);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgba_unmultiplied(32, 32, 36, 225);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = cr7;

    visuals.widgets.hovered.bg_fill = BG_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.1_f32, Color32::from_rgb(120, 120, 130));
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2_f32, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = cr7;

    visuals.widgets.active.bg_fill = Color32::from_rgb(54, 54, 60);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(54, 54, 60);
    visuals.widgets.active.bg_stroke = Stroke::new(1.2_f32, Color32::from_rgb(160, 160, 170));
    visuals.widgets.active.fg_stroke = Stroke::new(1.4_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = cr7;

    visuals.selection.bg_fill = Color32::from_rgb(58, 58, 66);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::from_rgb(175, 175, 185));

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, visuals.clone());
    ctx.set_visuals_of(egui::Theme::Light, visuals.clone());
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.window_margin = Margin::same(10);
    ctx.set_style(style);
}

/// Translucent recessed carbon hardware card container.
pub fn studio_card() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(19, 19, 22, 222))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(60, 60, 66, 175)))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::same(10))
}

/// Compact carbon hardware top strip container.
pub fn header_bar_frame() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(17, 17, 20, 228))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(60, 60, 66, 180)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 7))
}

/// Renders a section label with a small glowing LED dot.
pub fn section_heading(ui: &mut Ui, title: &str, accent: Color32) {
    ui.horizontal(|ui| {
        let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
        paint_neon_circle_glow(ui.painter(), dot_rect.center(), 3.0, accent, 0.65);
        ui.painter().circle_filled(dot_rect.center(), 3.0, accent);
        ui.label(
            RichText::new(title)
                .font(FontId::new(11.0, FontFamily::Proportional))
                .strong()
                .color(TEXT_SECONDARY),
        );
    });
}

/// Renders a physical telemetry badge pill (`label: value`) for the Lab view.
pub fn telemetry_badge(ui: &mut Ui, label: &str, value: &str, accent: Color32) {
    Frame::NONE
        .fill(BG_CARD_INNER)
        .stroke(Stroke::new(1.0_f32, with_alpha(accent, 80)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.label(
                    RichText::new(label)
                        .font(FontId::new(9.5, FontFamily::Proportional))
                        .color(TEXT_MUTED),
                );
                ui.label(
                    RichText::new(value)
                        .font(FontId::new(10.5, FontFamily::Monospace))
                        .strong()
                        .color(accent),
                );
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_harmonized_neon_accent_from_chromatic_png_and_falls_back_on_grayscale() {
        // 1. Warm brass/gold RGBA image (32x32)
        let mut gold = Vec::with_capacity(32 * 32 * 4);
        for _ in 0..(32 * 32) {
            gold.extend_from_slice(&[218, 152, 42, 255]);
        }
        let accent = extract_neon_accent_from_rgba(&gold, 32, 32)
            .expect("chromatic brass image must yield a PNG-derived neon accent");
        assert!(accent.from_png);
        // Should be warm amber/gold (R > G > B)
        assert!(accent.primary.r() > accent.primary.b());

        // 2. Pure grayscale/metallic RGBA image -> returns None (triggers physical fallback)
        let mut gray = Vec::with_capacity(32 * 32 * 4);
        for i in 0..(32 * 32) {
            let v = (40 + (i % 160)) as u8;
            gray.extend_from_slice(&[v, v, v, 255]);
        }
        assert!(
            extract_neon_accent_from_rgba(&gray, 32, 32).is_none(),
            "grayscale image should cleanly fall back to physical material palette"
        );
    }
}
