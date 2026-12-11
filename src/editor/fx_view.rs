//! Global Master FX Rack view (`PLAY | FX | LAB`), Searchable/Categorized Preset Bank Drawer,
//! and Per-Layer Scalar Control Deck helpers (`src/editor/fx_view.rs`).

use std::sync::Arc;

use nih_plug::prelude::*;
use nih_plug_egui::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Pos2, Rect, RichText, Stroke, TextureId, Ui,
    Vec2,
};

use crate::dsp::{DistortionMode, ShimmerInterval};
use crate::params::{MeshPluginParams, SharedPluginState};
use crate::preset::{factory_presets, InstrumentKind};

use super::theme::{
    paint_neon_frame_9slice, studio_card, with_alpha, InstrumentAccent, ACCENT_AMBER, ACCENT_CYAN,
    ACCENT_EMERALD, ACCENT_ROSE, ACCENT_VIOLET, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

/// Draws a toggleable left-side Searchable & Categorized Preset Bank Drawer.
#[allow(clippy::too_many_arguments)]
pub fn show_preset_bank_drawer(
    ui: &mut Ui,
    shared: &Arc<SharedPluginState>,
    search: &mut String,
    selected_category: &mut String,
    selected_layer: usize,
    accent: InstrumentAccent,
    neon_frame_tex: Option<TextureId>,
) {
    let presets = factory_presets();
    let active_preset = shared.preset();

    let card_resp = studio_card().show(ui, |ui| {
        ui.set_min_height(ui.available_height().max(260.0));
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("PRESET BANK")
                        .font(FontId::new(10.5, FontFamily::Monospace))
                        .strong()
                        .color(accent.primary),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("{} patches", presets.len()))
                            .font(FontId::new(9.0, FontFamily::Monospace))
                            .color(TEXT_MUTED),
                    );
                });
            });
            ui.add_space(4.0);

            // Search input
            ui.add(
                egui::TextEdit::singleline(search)
                    .hint_text("Search instruments, tags...")
                    .desired_width(ui.available_width()),
            );
            ui.add_space(4.0);

            // Category filter pills
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                for cat in ["All", "Winds", "Strings", "Percussion", "Hybrid", "Surreal"] {
                    let is_sel = selected_category == cat;
                    let btn = egui::Button::new(
                        RichText::new(cat)
                            .font(FontId::new(9.0, FontFamily::Monospace))
                            .strong()
                            .color(if is_sel { Color32::WHITE } else { TEXT_MUTED }),
                    )
                    .fill(if is_sel {
                        with_alpha(accent.primary, 65)
                    } else {
                        Color32::from_rgba_unmultiplied(20, 22, 28, 210)
                    })
                    .stroke(Stroke::new(
                        1.0_f32,
                        if is_sel {
                            accent.primary
                        } else {
                            Color32::from_rgb(48, 50, 58)
                        },
                    ))
                    .corner_radius(CornerRadius::same(5))
                    .min_size(Vec2::new(36.0, 18.0));
                    if ui.add(btn).clicked() {
                        *selected_category = cat.to_string();
                    }
                }
            });
            ui.add_space(5.0);

            let q = search.trim().to_lowercase();
            let target_lbl = match selected_layer {
                0 => "Click to load · +L2 / +L3 to stack",
                1 => "Click to load into Layer 2",
                _ => "Click to load into Layer 3",
            };
            ui.label(
                RichText::new(target_lbl)
                    .font(FontId::new(8.5, FontFamily::Proportional))
                    .color(TEXT_MUTED),
            );
            ui.add_space(3.0);

            egui::ScrollArea::vertical()
                .id_salt("preset_bank_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    for (idx, p) in presets.iter().enumerate() {
                        // Category filter
                        let cat_match = match selected_category.as_str() {
                            "All" => true,
                            "Winds" => p.instrument_kind == InstrumentKind::WindBore,
                            "Strings" => matches!(
                                p.instrument_kind,
                                InstrumentKind::BowedString | InstrumentKind::PluckedString
                            ),
                            "Percussion" => p.instrument_kind == InstrumentKind::ModalPercussion,
                            "Hybrid" => !p.extra_layers.is_empty()
                                || p.category.to_lowercase().contains("hybrid"),
                            "Surreal" => {
                                let c = p.category.to_lowercase();
                                let n = p.name.to_lowercase();
                                c.contains("surreal")
                                    || c.contains("novelty")
                                    || c.contains("experimental")
                                    || n.contains("whoopee")
                                    || p.tags.iter().any(|t| {
                                        let tl = t.to_lowercase();
                                        tl.contains("surreal") || tl.contains("impossible")
                                    })
                            }
                            _ => true,
                        };
                        if !cat_match {
                            continue;
                        }
                        if !q.is_empty() {
                            let hit = p.name.to_lowercase().contains(&q)
                                || p.category.to_lowercase().contains(&q)
                                || p.description.to_lowercase().contains(&q)
                                || p.tags.iter().any(|t| t.to_lowercase().contains(&q));
                            if !hit {
                                continue;
                            }
                        }

                        let is_cur = active_preset.id == p.id;
                        let badge_col = match p.instrument_kind {
                            InstrumentKind::WindBore => ACCENT_CYAN,
                            InstrumentKind::BowedString => ACCENT_AMBER,
                            InstrumentKind::PluckedString => ACCENT_EMERALD,
                            InstrumentKind::ModalPercussion => ACCENT_VIOLET,
                        };

                        let row_frame = egui::Frame::NONE
                            .fill(if is_cur {
                                with_alpha(accent.primary, 32)
                            } else {
                                Color32::from_rgba_unmultiplied(18, 20, 26, 200)
                            })
                            .stroke(Stroke::new(
                                1.0_f32,
                                if is_cur {
                                    accent.primary
                                } else {
                                    Color32::from_rgb(38, 40, 48)
                                },
                            ))
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(egui::Margin::symmetric(6, 4));

                        let is_multi = !p.extra_layers.is_empty();
                        let layer_cnt = 1 + p.extra_layers.len();
                        row_frame.show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;
                                // Line 1: Full-width truncated preset title (never overlaps buttons!)
                                let resp = ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(&p.name)
                                                .font(FontId::new(10.5, FontFamily::Proportional))
                                                .strong()
                                                .color(if is_cur {
                                                    Color32::WHITE
                                                } else {
                                                    TEXT_PRIMARY
                                                }),
                                        )
                                        .frame(false)
                                        .truncate(),
                                    )
                                    .on_hover_text(&p.description);
                                if resp.clicked() {
                                    if is_multi || selected_layer == 0 {
                                        shared.select_factory_preset(idx);
                                    } else {
                                        shared.load_preset_into_layer(selected_layer, p);
                                    }
                                }

                                // Line 2: Engine / Layer badge on left, Load / +L2 / +L3 on right
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    let tag = if is_multi {
                                        if layer_cnt >= 3 { "3-LAY" } else { "2-LAY" }
                                    } else {
                                        match p.instrument_kind {
                                            InstrumentKind::WindBore => "WIND",
                                            InstrumentKind::BowedString => "BOW",
                                            InstrumentKind::PluckedString => "STR",
                                            InstrumentKind::ModalPercussion => "PERC",
                                        }
                                    };
                                    ui.label(
                                        RichText::new(tag)
                                            .font(FontId::new(8.5, FontFamily::Monospace))
                                            .strong()
                                            .color(if is_multi { ACCENT_AMBER } else { badge_col }),
                                    );

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if !is_multi {
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("+L3")
                                                                .font(FontId::new(
                                                                    8.5,
                                                                    FontFamily::Monospace,
                                                                ))
                                                                .color(ACCENT_ROSE),
                                                        )
                                                        .fill(Color32::from_rgb(26, 28, 36))
                                                        .min_size(Vec2::new(26.0, 16.0)),
                                                    )
                                                    .on_hover_text("Stack into Layer 3")
                                                    .clicked()
                                                {
                                                    shared.load_preset_into_layer(2, p);
                                                }
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("+L2")
                                                                .font(FontId::new(
                                                                    8.5,
                                                                    FontFamily::Monospace,
                                                                ))
                                                                .color(ACCENT_AMBER),
                                                        )
                                                        .fill(Color32::from_rgb(26, 28, 36))
                                                        .min_size(Vec2::new(26.0, 16.0)),
                                                    )
                                                    .on_hover_text("Stack into Layer 2")
                                                    .clicked()
                                                {
                                                    shared.load_preset_into_layer(1, p);
                                                }
                                            }
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Load")
                                                            .font(FontId::new(
                                                                8.5,
                                                                FontFamily::Monospace,
                                                            ))
                                                            .color(ACCENT_CYAN),
                                                    )
                                                    .fill(Color32::from_rgb(24, 30, 38))
                                                    .min_size(Vec2::new(34.0, 16.0)),
                                                )
                                                .on_hover_text(if is_multi {
                                                    "Load full multi-layer preset"
                                                } else {
                                                    "Load as full preset"
                                                })
                                                .clicked()
                                            {
                                                shared.select_factory_preset(idx);
                                            }
                                        },
                                    );
                                });
                            });
                        });
                    }
                });
        });
    });

    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        card_resp.response.rect,
        11,
        accent.primary,
        0.24,
    );
}

/// Draws a single numeric FX control row: Label + Slider + Typeable DragValue (per PhysBox UI rule!).
fn fx_slider_row(
    ui: &mut Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
    decimals: usize,
    accent: Color32,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.allocate_ui_with_layout(
            Vec2::new(66.0, 18.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label(
                    RichText::new(label)
                        .font(FontId::new(10.0, FontFamily::Proportional))
                        .color(TEXT_SECONDARY),
                );
            },
        );
        ui.scope(|ui| {
            ui.visuals_mut().selection.bg_fill = accent;
            let slider_w = (ui.available_width() - 68.0).max(52.0);
            ui.spacing_mut().slider_width = slider_w;
            if ui
                .add(
                    egui::Slider::new(val, range.clone())
                        .show_value(false)
                        .clamping(egui::SliderClamping::Always),
                )
                .changed()
            {
                changed = true;
            }
        });
        let speed = (*range.end() - *range.start()) * 0.005;
        if ui
            .add(
                egui::DragValue::new(val)
                    .range(range)
                    .speed(speed.max(0.01))
                    .suffix(suffix)
                    .fixed_decimals(decimals),
            )
            .changed()
        {
            changed = true;
        }
    });
    changed
}

/// Draws a neon-framed FX module card with power LED toggle.
fn fx_module_card(
    ui: &mut Ui,
    title: &str,
    enabled: &mut bool,
    accent_col: Color32,
    neon_frame_tex: Option<TextureId>,
    body: impl FnOnce(&mut Ui) -> bool,
) -> bool {
    let mut changed = false;
    let card_resp = studio_card().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.set_min_height(148.0);
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                let led = egui::Button::new(
                    RichText::new(if *enabled { "ON" } else { "OFF" })
                        .font(FontId::new(8.5, FontFamily::Monospace))
                        .strong()
                        .color(if *enabled { Color32::BLACK } else { TEXT_MUTED }),
                )
                .fill(if *enabled {
                    accent_col
                } else {
                    Color32::from_rgb(34, 36, 44)
                })
                .corner_radius(CornerRadius::same(4))
                .min_size(Vec2::new(32.0, 17.0));
                if ui.add(led).clicked() {
                    *enabled = !*enabled;
                    changed = true;
                }
                ui.add_space(4.0);
                ui.label(
                    RichText::new(title)
                        .font(FontId::new(11.0, FontFamily::Monospace))
                        .strong()
                        .color(if *enabled { TEXT_PRIMARY } else { TEXT_MUTED }),
                );
            });
            ui.add_space(6.0);
            ui.add_enabled_ui(*enabled, |ui| {
                ui.spacing_mut().item_spacing.y = 5.0;
                if body(ui) {
                    changed = true;
                }
            });
        });
    });

    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        card_resp.response.rect,
        11,
        accent_col,
        if *enabled { 0.38 } else { 0.10 },
    );
    changed
}

/// Renders the 6-card Global Master FX Rack view (`EditorViewMode::Fx`).
#[allow(clippy::too_many_arguments)]
pub fn show_fx_rack_view(
    ui: &mut Ui,
    params: &Arc<MeshPluginParams>,
    shared: &Arc<SharedPluginState>,
    setter: &ParamSetter<'_>,
    accent: InstrumentAccent,
    neon_frame_tex: Option<TextureId>,
) {
    let mut fx = shared.fx_params();
    let mut fx_dirty = false;
    let fx_locked = shared.is_fx_locked();
    let gr_db = shared.comp_gr_db();

    egui::ScrollArea::vertical()
        .id_salt("global_fx_rack_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Top FX Signal Chain Strip + FX LOCK + Reset
            let hdr_resp = studio_card().show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("GLOBAL MASTER FX RACK")
                            .font(FontId::new(11.0, FontFamily::Monospace))
                            .strong()
                            .color(accent.primary),
                    );
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new("DIST  →  CHORUS  →  COMP  →  DELAY  →  REVERB+SHIMMER  →  WIDENER")
                            .font(FontId::new(9.0, FontFamily::Monospace))
                            .color(TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Reset FX")
                                        .font(FontId::new(9.5, FontFamily::Monospace))
                                        .color(TEXT_SECONDARY),
                                )
                                .min_size(Vec2::new(62.0, 21.0)),
                            )
                            .clicked()
                        {
                            fx = crate::dsp::FxRackParams::default();
                            fx_dirty = true;
                        }

                        let lock_btn = egui::Button::new(
                            RichText::new(if fx_locked { "FX LOCK: ON" } else { "FX LOCK" })
                                .font(FontId::new(9.5, FontFamily::Monospace))
                                .strong()
                                .color(if fx_locked { Color32::BLACK } else { ACCENT_AMBER }),
                        )
                        .fill(if fx_locked {
                            ACCENT_AMBER
                        } else {
                            Color32::from_rgba_unmultiplied(24, 24, 30, 215)
                        })
                        .stroke(Stroke::new(1.0_f32, with_alpha(ACCENT_AMBER, 140)))
                        .min_size(Vec2::new(82.0, 21.0));
                        if ui
                            .add(lock_btn)
                            .on_hover_text("Keep your Global FX settings locked when switching presets")
                            .clicked()
                        {
                            shared.set_fx_locked(!fx_locked);
                        }
                    });
                });
            });
            paint_neon_frame_9slice(
                ui.painter(),
                neon_frame_tex,
                hdr_resp.response.rect,
                10,
                accent.primary,
                0.22,
            );

            ui.add_space(10.0);

            let avail_w = ui.available_width().max(540.0);
            let cols = if avail_w >= 820.0 { 3 } else { 2 };
            let col_w = ((avail_w - 12.0 * (cols - 1) as f32) / cols as f32).max(240.0);

            egui::Grid::new("global_fx_grid")
                .num_columns(cols)
                .spacing(Vec2::new(12.0, 12.0))
                .show(ui, |ui| {
                    // 1. DISTORTION
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 170.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            if fx_module_card(
                                ui,
                                "1 · DISTORTION",
                                &mut fx.dist_on,
                                ACCENT_ROSE,
                                neon_frame_tex,
                                |ui| {
                                    let mut c = false;
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("Mode")
                                                .font(FontId::new(10.0, FontFamily::Proportional))
                                                .color(TEXT_SECONDARY),
                                        );
                                        for m in [
                                            DistortionMode::Tube,
                                            DistortionMode::Tape,
                                            DistortionMode::Fold,
                                            DistortionMode::Hard,
                                        ] {
                                            if ui
                                                .selectable_label(fx.dist_mode == m, m.label())
                                                .clicked()
                                            {
                                                fx.dist_mode = m;
                                                c = true;
                                            }
                                        }
                                    });
                                    let mut drv = fx.dist_drive * 100.0;
                                    if fx_slider_row(ui, "Drive", &mut drv, 0.0..=100.0, "%", 0, ACCENT_ROSE) {
                                        fx.dist_drive = drv * 0.01;
                                        c = true;
                                    }
                                    let mut tone = fx.dist_tone * 100.0;
                                    if fx_slider_row(ui, "Tone", &mut tone, 0.0..=100.0, "%", 0, ACCENT_ROSE) {
                                        fx.dist_tone = tone * 0.01;
                                        c = true;
                                    }
                                    let mut mix = fx.dist_mix * 100.0;
                                    if fx_slider_row(ui, "Mix", &mut mix, 0.0..=100.0, "%", 0, ACCENT_ROSE) {
                                        fx.dist_mix = mix * 0.01;
                                        c = true;
                                    }
                                    c
                                },
                            ) {
                                fx_dirty = true;
                            }
                        },
                    );

                    // 2. CHORUS
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 170.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            if fx_module_card(
                                ui,
                                "2 · CHORUS",
                                &mut fx.chorus_on,
                                ACCENT_CYAN,
                                neon_frame_tex,
                                |ui| {
                                    let mut c = false;
                                    if fx_slider_row(
                                        ui,
                                        "Rate",
                                        &mut fx.chorus_rate_hz,
                                        0.10..=5.00,
                                        " Hz",
                                        2,
                                        ACCENT_CYAN,
                                    ) {
                                        c = true;
                                    }
                                    let mut dep = fx.chorus_depth * 100.0;
                                    if fx_slider_row(ui, "Depth", &mut dep, 0.0..=100.0, "%", 0, ACCENT_CYAN) {
                                        fx.chorus_depth = dep * 0.01;
                                        c = true;
                                    }
                                    let mut mix = fx.chorus_mix * 100.0;
                                    if fx_slider_row(ui, "Mix", &mut mix, 0.0..=100.0, "%", 0, ACCENT_CYAN) {
                                        fx.chorus_mix = mix * 0.01;
                                        c = true;
                                    }
                                    c
                                },
                            ) {
                                fx_dirty = true;
                            }
                        },
                    );

                    if cols == 2 {
                        ui.end_row();
                    }

                    // 3. BUS COMPRESSOR + LIVE GR METER
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 170.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            if fx_module_card(
                                ui,
                                "3 · BUS COMPRESSOR",
                                &mut fx.comp_on,
                                ACCENT_AMBER,
                                neon_frame_tex,
                                |ui| {
                                    let mut c = false;
                                    // Live Gain Reduction Meter
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("GR -{gr_db:.1} dB"))
                                                .font(FontId::new(9.5, FontFamily::Monospace))
                                                .color(ACCENT_AMBER),
                                        );
                                        let bar_w = (ui.available_width() - 6.0).max(60.0);
                                        let (rect, _) = ui.allocate_exact_size(
                                            Vec2::new(bar_w, 9.0),
                                            egui::Sense::hover(),
                                        );
                                        if ui.is_rect_visible(rect) {
                                            let p = ui.painter();
                                            p.rect_filled(rect, 3.0, Color32::from_rgb(16, 18, 22));
                                            let frac = (gr_db / 18.0).clamp(0.0, 1.0);
                                            if frac > 0.005 {
                                                let fill = Rect::from_min_max(
                                                    Pos2::new(rect.right() - rect.width() * frac, rect.top() + 1.0),
                                                    Pos2::new(rect.right(), rect.bottom() - 1.0),
                                                );
                                                p.rect_filled(fill, 2.0, ACCENT_AMBER);
                                            }
                                        }
                                    });
                                    if fx_slider_row(
                                        ui,
                                        "Thresh",
                                        &mut fx.comp_thresh_db,
                                        -36.0..=0.0,
                                        " dB",
                                        1,
                                        ACCENT_AMBER,
                                    ) {
                                        c = true;
                                    }
                                    if fx_slider_row(
                                        ui,
                                        "Ratio",
                                        &mut fx.comp_ratio,
                                        1.0..=12.0,
                                        ":1",
                                        1,
                                        ACCENT_AMBER,
                                    ) {
                                        c = true;
                                    }
                                    if fx_slider_row(
                                        ui,
                                        "Makeup",
                                        &mut fx.comp_makeup_db,
                                        0.0..=18.0,
                                        " dB",
                                        1,
                                        ACCENT_AMBER,
                                    ) {
                                        c = true;
                                    }
                                    c
                                },
                            ) {
                                fx_dirty = true;
                            }
                        },
                    );

                    if cols == 3 {
                        ui.end_row();
                    }

                    // 4. FEEDBACK DELAY
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 170.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            if fx_module_card(
                                ui,
                                "4 · FEEDBACK DELAY",
                                &mut fx.delay_on,
                                ACCENT_EMERALD,
                                neon_frame_tex,
                                |ui| {
                                    let mut c = false;
                                    if fx_slider_row(
                                        ui,
                                        "Time",
                                        &mut fx.delay_time_ms,
                                        20.0..=1500.0,
                                        " ms",
                                        0,
                                        ACCENT_EMERALD,
                                    ) {
                                        c = true;
                                    }
                                    let mut fb = fx.delay_feedback * 100.0;
                                    if fx_slider_row(ui, "Feedback", &mut fb, 0.0..=90.0, "%", 0, ACCENT_EMERALD) {
                                        fx.delay_feedback = fb * 0.01;
                                        c = true;
                                    }
                                    let mut mix = fx.delay_mix * 100.0;
                                    if fx_slider_row(ui, "Mix", &mut mix, 0.0..=100.0, "%", 0, ACCENT_EMERALD) {
                                        fx.delay_mix = mix * 0.01;
                                        c = true;
                                    }
                                    if ui
                                        .checkbox(&mut fx.delay_ping_pong, "Ping-Pong Stereo")
                                        .changed()
                                    {
                                        c = true;
                                    }
                                    c
                                },
                            ) {
                                fx_dirty = true;
                            }
                        },
                    );

                    if cols == 2 {
                        ui.end_row();
                    }

                    // 5. STUDIO REVERB + SHIMMER
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 170.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            if fx_module_card(
                                ui,
                                "5 · REVERB + SHIMMER",
                                &mut fx.reverb_on,
                                ACCENT_VIOLET,
                                neon_frame_tex,
                                |ui| {
                                    let mut c = false;
                                    // Linked to DAW-automatable `reverb_mix` FloatParam!
                                    let cur_rev_norm = params
                                        .host_norm(&params.reverb_mix)
                                        .unwrap_or_else(|| params.reverb_mix.modulated_normalized_value());
                                    let mut rev_pct = params.reverb_mix.preview_plain(cur_rev_norm) * 100.0;
                                    if fx_slider_row(ui, "Room Mix", &mut rev_pct, 0.0..=100.0, "%", 0, ACCENT_VIOLET) {
                                        let plain = (rev_pct * 0.01).clamp(0.0, 1.0);
                                        setter.begin_set_parameter(&params.reverb_mix);
                                        setter.set_parameter(&params.reverb_mix, plain);
                                        setter.end_set_parameter(&params.reverb_mix);
                                    }
                                    let mut shim = fx.shimmer_amount * 100.0;
                                    if fx_slider_row(ui, "Shimmer", &mut shim, 0.0..=100.0, "%", 0, ACCENT_VIOLET) {
                                        fx.shimmer_amount = shim * 0.01;
                                        c = true;
                                    }
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("Pitch")
                                                .font(FontId::new(10.0, FontFamily::Proportional))
                                                .color(TEXT_SECONDARY),
                                        );
                                        for iv in [
                                            ShimmerInterval::OctaveUp,
                                            ShimmerInterval::FifthUp,
                                            ShimmerInterval::OctaveDown,
                                        ] {
                                            if ui
                                                .selectable_label(fx.shimmer_interval == iv, iv.label())
                                                .clicked()
                                            {
                                                fx.shimmer_interval = iv;
                                                c = true;
                                            }
                                        }
                                    });
                                    c
                                },
                            ) {
                                fx_dirty = true;
                            }
                        },
                    );

                    // 6. STEREO WIDENER
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 170.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            if fx_module_card(
                                ui,
                                "6 · STEREO WIDENER",
                                &mut fx.widener_on,
                                ACCENT_CYAN,
                                neon_frame_tex,
                                |ui| {
                                    let mut c = false;
                                    let mut width_pct = fx.widener_width * 100.0;
                                    if fx_slider_row(
                                        ui,
                                        "Width",
                                        &mut width_pct,
                                        0.0..=200.0,
                                        "%",
                                        0,
                                        ACCENT_CYAN,
                                    ) {
                                        fx.widener_width = width_pct * 0.01;
                                        c = true;
                                    }
                                    if fx_slider_row(
                                        ui,
                                        "Bass Mono",
                                        &mut fx.widener_bass_mono_hz,
                                        40.0..=300.0,
                                        " Hz",
                                        0,
                                        ACCENT_CYAN,
                                    ) {
                                        c = true;
                                    }
                                    c
                                },
                            ) {
                                fx_dirty = true;
                            }
                        },
                    );
                });
        });

    if fx_dirty {
        shared.mutate_fx(|dst| *dst = fx);
    }
}

/// Compact vertical boutique dial + typeable DragValue for Layer 2 & Layer 3 independent main controls.
#[allow(clippy::too_many_arguments)]
pub fn draw_layer_scalar_control(
    ui: &mut Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
    decimals: usize,
    accent: Color32,
    width: f32,
) -> bool {
    let mut changed = false;
    let lo = *range.start();
    let hi = *range.end();
    let span = (hi - lo).max(1e-5);
    ui.allocate_ui_with_layout(
        Vec2::new(width, 102.0),
        egui::Layout::top_down(egui::Align::Center),
        |ui| {
            let dial_d = 46.0_f32;
            ui.add_space(4.0);
            let (rect, resp) = ui.allocate_exact_size(Vec2::splat(dial_d), egui::Sense::drag());
            if resp.dragged() {
                let delta = -resp.drag_delta().y / 120.0;
                *val = (*val + delta * span).clamp(lo, hi);
                changed = true;
            }
            if ui.is_rect_visible(rect) {
                let p = ui.painter();
                let c = rect.center();
                let r = dial_d * 0.44;
                p.circle_filled(c, r, Color32::from_rgb(20, 22, 28));
                p.circle_stroke(c, r, Stroke::new(1.5_f32, Color32::from_rgb(56, 58, 68)));

                let norm = ((*val - lo) / span).clamp(0.0, 1.0);
                let start_a = 135.0_f32.to_radians();
                let end_a = start_a + norm * 270.0_f32.to_radians();
                let segs = 24;
                let mut prev = None;
                for i in 0..=segs {
                    let t = i as f32 / segs as f32;
                    let a = start_a + t * (end_a - start_a);
                    let pt = Pos2::new(c.x + (r + 3.0) * a.cos(), c.y + (r + 3.0) * a.sin());
                    if let Some(p0) = prev {
                        p.line_segment([p0, pt], Stroke::new(2.2_f32, accent));
                    }
                    prev = Some(pt);
                }
                let ptr = Pos2::new(c.x + (r - 4.0) * end_a.cos(), c.y + (r - 4.0) * end_a.sin());
                p.line_segment([c, ptr], Stroke::new(2.0_f32, Color32::WHITE));
            }
            ui.add_space(2.0);
            ui.label(
                RichText::new(label)
                    .font(FontId::new(9.5, FontFamily::Proportional))
                    .color(TEXT_SECONDARY),
            );
            if ui
                .add(
                    egui::DragValue::new(val)
                        .range(range)
                        .speed(span * 0.005)
                        .suffix(suffix)
                        .fixed_decimals(decimals),
                )
                .changed()
            {
                changed = true;
            }
        },
    );
    changed
}
