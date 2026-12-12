//! TB-303 / ReBirth-style 16-Step Groove Sequencer UI (`src/editor/seq_view.rs`).
//!
//! Supports DAW host tempo sync, standalone BPM, rhythmic subdivisions (`1/8`, `1/16`,
//! `1/16T`, `1/32`), shuffle/swing, 303-style accents, loop length (`1..16`), and per-step
//! gate, accent, volume, duration, and semitone pitch offset (`-12..+12` relative to held key).

use std::sync::Arc;

use nih_plug_egui::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, RichText, Stroke, TextureId, Ui, Vec2,
};

use crate::dsp::{SeqStep, SeqSubdivision, SequencerConfig, SEQ_STEPS};
use crate::editor::theme::{
    paint_neon_frame_9slice, studio_card, with_alpha, InstrumentAccent, ACCENT_AMBER, ACCENT_CYAN,
    ACCENT_EMERALD, ACCENT_ROSE, BG_CARD_INNER, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::params::SharedPluginState;

pub fn show_sequencer_view(
    ui: &mut Ui,
    shared: &Arc<SharedPluginState>,
    accent: InstrumentAccent,
    neon_frame_tex: Option<TextureId>,
) {
    let mut cfg = shared.sequencer_config();
    let mut changed = false;
    let playhead = shared.sequencer_playhead();

    let avail_w = ui.available_width().max(520.0);

    // ---------------------------------------------------------------------
    // 1. Top Groove Control Bar (ON/OFF, SYNC, BPM, DIV, SHUFFLE, ACCENT, LEN, Presets)
    // ---------------------------------------------------------------------
    let hdr_resp = studio_card().show(ui, |ui| {
        ui.set_min_width((avail_w - 20.0).max(500.0));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);

            // Power toggle
            let power_col = if cfg.enabled {
                ACCENT_AMBER
            } else {
                TEXT_MUTED
            };
            let power_btn = egui::Button::new(
                RichText::new(if cfg.enabled { "● SEQ ON" } else { "○ SEQ OFF" })
                    .font(FontId::new(11.0, FontFamily::Monospace))
                    .strong()
                    .color(power_col),
            )
            .fill(if cfg.enabled {
                with_alpha(ACCENT_AMBER, 34)
            } else {
                Color32::from_rgba_unmultiplied(24, 24, 28, 220)
            })
            .stroke(Stroke::new(
                1.2_f32,
                if cfg.enabled {
                    with_alpha(ACCENT_AMBER, 190)
                } else {
                    Color32::from_rgb(56, 56, 62)
                },
            ))
            .min_size(Vec2::new(88.0, 26.0));
            if ui
                .add(power_btn)
                .on_hover_text("Enable 16-step groove sequencer (hold any MIDI/QWERTY key to run & transpose)")
                .clicked()
            {
                cfg.enabled = !cfg.enabled;
                changed = true;
            }

            // Host BPM Sync toggle
            let sync_btn = egui::Button::new(
                RichText::new(if cfg.tempo_sync { "HOST SYNC" } else { "INT BPM" })
                    .font(FontId::new(10.0, FontFamily::Monospace))
                    .strong()
                    .color(if cfg.tempo_sync {
                        ACCENT_CYAN
                    } else {
                        TEXT_SECONDARY
                    }),
            )
            .fill(if cfg.tempo_sync {
                with_alpha(ACCENT_CYAN, 26)
            } else {
                Color32::from_rgba_unmultiplied(24, 24, 28, 215)
            })
            .stroke(Stroke::new(
                1.0_f32,
                if cfg.tempo_sync {
                    with_alpha(ACCENT_CYAN, 150)
                } else {
                    Color32::from_rgb(56, 56, 62)
                },
            ))
            .min_size(Vec2::new(78.0, 24.0));
            if ui
                .add(sync_btn)
                .on_hover_text("Sync tempo to DAW host BPM (falls back to BPM field in standalone)")
                .clicked()
            {
                cfg.tempo_sync = !cfg.tempo_sync;
                changed = true;
            }

            // Typeable BPM in recessed dark-obsidian bezel
            ui.label(
                RichText::new("BPM")
                    .font(FontId::new(10.0, FontFamily::Monospace))
                    .color(TEXT_MUTED),
            );
            if styled_numeric_pill(ui, ACCENT_CYAN, 52.0, |ui| {
                ui.add(
                    egui::DragValue::new(&mut cfg.bpm)
                        .range(30.0..=300.0)
                        .speed(0.5)
                        .fixed_decimals(1),
                )
            })
            .changed()
            {
                changed = true;
            }

            // Subdivision pills
            ui.separator();
            for sub in SeqSubdivision::ALL {
                let sel = cfg.subdivision == sub;
                let btn = egui::Button::new(
                    RichText::new(sub.label())
                        .font(FontId::new(10.0, FontFamily::Monospace))
                        .strong()
                        .color(if sel { accent.primary } else { TEXT_SECONDARY }),
                )
                .fill(if sel {
                    with_alpha(accent.primary, 30)
                } else {
                    Color32::from_rgba_unmultiplied(24, 24, 28, 210)
                })
                .stroke(Stroke::new(
                    1.0_f32,
                    if sel {
                        with_alpha(accent.primary, 160)
                    } else {
                        Color32::from_rgb(52, 52, 58)
                    },
                ))
                .min_size(Vec2::new(38.0, 22.0));
                if ui.add(btn).clicked() {
                    cfg.subdivision = sub;
                    changed = true;
                }
            }

            // Shuffle % (typeable)
            ui.separator();
            ui.label(
                RichText::new("SHUFFLE")
                    .font(FontId::new(10.0, FontFamily::Monospace))
                    .color(TEXT_MUTED),
            );
            let mut shuf_pct = cfg.shuffle * 100.0;
            if styled_numeric_pill(ui, ACCENT_AMBER, 44.0, |ui| {
                ui.add(
                    egui::DragValue::new(&mut shuf_pct)
                        .range(0.0..=75.0)
                        .speed(0.5)
                        .suffix("%")
                        .fixed_decimals(0),
                )
            })
            .on_hover_text("303/ReBirth shuffle swing (delays even steps while staying locked to the beat)")
            .changed()
            {
                cfg.shuffle = (shuf_pct * 0.01).clamp(0.0, 0.75);
                changed = true;
            }

            // Accent Boost % (typeable)
            ui.label(
                RichText::new("ACCENT")
                    .font(FontId::new(10.0, FontFamily::Monospace))
                    .color(TEXT_MUTED),
            );
            let mut acc_pct = cfg.accent_boost * 100.0;
            if styled_numeric_pill(ui, ACCENT_ROSE, 46.0, |ui| {
                ui.add(
                    egui::DragValue::new(&mut acc_pct)
                        .range(0.0..=100.0)
                        .speed(1.0)
                        .suffix("%")
                        .fixed_decimals(0),
                )
            })
            .on_hover_text("Velocity and brightness boost applied to accented steps")
            .changed()
            {
                cfg.accent_boost = (acc_pct * 0.01).clamp(0.0, 1.0);
                changed = true;
            }

            // Loop Length (1..16, typeable)
            ui.label(
                RichText::new("LEN")
                    .font(FontId::new(10.0, FontFamily::Monospace))
                    .color(TEXT_MUTED),
            );
            let mut len_u8 = cfg.length as u8;
            if styled_numeric_pill(ui, accent.primary, 32.0, |ui| {
                ui.add(
                    egui::DragValue::new(&mut len_u8)
                        .range(1..=16)
                        .speed(0.1),
                )
            })
            .changed()
            {
                cfg.length = (len_u8 as usize).clamp(1, SEQ_STEPS);
                changed = true;
            }
        });

        ui.add_space(4.0);
        // Groove Library Picker (16 curated patterns across Shakers, Latin, Club/Hats, & 303/Melodic)
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("GROOVE LIBRARY:")
                    .font(FontId::new(9.5, FontFamily::Monospace))
                    .color(TEXT_MUTED),
            );

            let selected_idx_id = ui.make_persistent_id("seq_groove_selected_idx");
            let mut sel_idx: usize = ui
                .ctx()
                .data_mut(|d| d.get_temp::<usize>(selected_idx_id).unwrap_or(0))
                .min(GROOVE_LIBRARY.len() - 1);

            if tactile_icon_button(ui, "◀", accent.primary, 24.0)
                .on_hover_text("Previous groove pattern")
                .clicked()
            {
                sel_idx = (sel_idx + GROOVE_LIBRARY.len() - 1) % GROOVE_LIBRARY.len();
                apply_groove_preset(&mut cfg, sel_idx);
                changed = true;
            }

            let current_label = format!(
                "[{}] {}",
                GROOVE_LIBRARY[sel_idx].category, GROOVE_LIBRARY[sel_idx].name
            );
            egui::ComboBox::from_id_salt("seq_groove_library_combo")
                .selected_text(
                    RichText::new(&current_label)
                        .font(FontId::new(10.0, FontFamily::Monospace))
                        .color(TEXT_PRIMARY),
                )
                .width(235.0)
                .show_ui(ui, |ui| {
                    let mut last_cat = "";
                    for (idx, g) in GROOVE_LIBRARY.iter().enumerate() {
                        if g.category != last_cat {
                            if !last_cat.is_empty() {
                                ui.separator();
                            }
                            ui.label(
                                RichText::new(g.category)
                                    .font(FontId::new(9.0, FontFamily::Monospace))
                                    .strong()
                                    .color(ACCENT_AMBER),
                            );
                            last_cat = g.category;
                        }
                        if ui
                            .selectable_label(sel_idx == idx, g.name)
                            .clicked()
                        {
                            sel_idx = idx;
                            apply_groove_preset(&mut cfg, sel_idx);
                            changed = true;
                        }
                    }
                });

            if tactile_icon_button(ui, "▶", accent.primary, 24.0)
                .on_hover_text("Next groove pattern")
                .clicked()
            {
                sel_idx = (sel_idx + 1) % GROOVE_LIBRARY.len();
                apply_groove_preset(&mut cfg, sel_idx);
                changed = true;
            }

            ui.ctx()
                .data_mut(|d| d.insert_temp(selected_idx_id, sel_idx));

            if tactile_icon_button(ui, "CLEAR", ACCENT_ROSE, 52.0)
                .on_hover_text("Clear all 16 steps")
                .clicked()
            {
                for s in cfg.steps.iter_mut() {
                    *s = SeqStep::default();
                }
                changed = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new("Hold any key to run & transpose groove • Pitch ±12 st")
                        .font(FontId::new(9.5, FontFamily::Proportional))
                        .color(TEXT_MUTED),
                );
            });
        });
    });
    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        hdr_resp.response.rect,
        10,
        if cfg.enabled { ACCENT_AMBER } else { accent.primary },
        if cfg.enabled { 0.55 } else { 0.22 },
    );

    ui.add_space(6.0);

    // ---------------------------------------------------------------------
    // 2. 16-Step 303 / ReBirth Matrix (horizontally scrollable on narrow widths)
    // ---------------------------------------------------------------------
    let matrix_resp = studio_card().show(ui, |ui| {
        let inner_w = (avail_w - 20.0).max(320.0);
        ui.set_min_width(inner_w);
        let col_gap = 4.0;
        let label_col_w = 42.0;
        let grid_w = (inner_w - label_col_w - col_gap - 8.0).max(460.0);
        let step_w = ((grid_w - col_gap * 15.0) / 16.0).max(26.0);

        egui::ScrollArea::horizontal()
            .id_salt("seq_matrix_hscroll")
            .auto_shrink([false, true])
            .show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(col_gap, 4.0);

            // Row labels column
            ui.vertical(|ui| {
                ui.set_width(label_col_w);
                ui.add_space(4.0);
                row_label(ui, "STEP", 26.0, TEXT_SECONDARY);
                ui.add_space(4.0);
                row_label(ui, "ACC", 20.0, ACCENT_ROSE);
                ui.add_space(6.0);
                row_label(ui, "VOL", 22.0, ACCENT_CYAN);
                ui.add_space(6.0);
                row_label(ui, "DUR", 22.0, ACCENT_AMBER);
                ui.add_space(6.0);
                row_label(ui, "PITCH", 22.0, TEXT_PRIMARY);
            });

            // 16 step columns
            for i in 0..SEQ_STEPS {
                let in_loop = i < cfg.length;
                let is_playing = playhead == i as i8;
                let beat_start = i % 4 == 0;
                let step = &mut cfg.steps[i];

                ui.vertical(|ui| {
                    ui.set_width(step_w);
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);

                    // 1. Step Gate Button + Chasing Playhead LED
                    let base_col = if is_playing {
                        Color32::from_rgb(255, 235, 130)
                    } else if !in_loop {
                        Color32::from_rgb(48, 48, 54)
                    } else if step.active {
                        if beat_start {
                            ACCENT_AMBER
                        } else {
                            accent.primary
                        }
                    } else {
                        TEXT_MUTED
                    };
                    let fill_col = if is_playing {
                        with_alpha(ACCENT_AMBER, 95)
                    } else if !in_loop {
                        Color32::from_rgba_unmultiplied(18, 18, 22, 160)
                    } else if step.active {
                        with_alpha(base_col, 42)
                    } else if beat_start {
                        Color32::from_rgba_unmultiplied(30, 30, 38, 220)
                    } else {
                        Color32::from_rgba_unmultiplied(22, 22, 27, 220)
                    };
                    let step_btn = egui::Button::new(
                        RichText::new(format!("{:02}", i + 1))
                            .font(FontId::new(10.0, FontFamily::Monospace))
                            .strong()
                            .color(base_col),
                    )
                    .fill(fill_col)
                    .stroke(Stroke::new(
                        if is_playing { 1.6_f32 } else { 1.0_f32 },
                        if is_playing {
                            ACCENT_AMBER
                        } else if step.active && in_loop {
                            with_alpha(base_col, 180)
                        } else {
                            Color32::from_rgb(50, 50, 58)
                        },
                    ))
                    .corner_radius(CornerRadius::same(4))
                    .min_size(Vec2::new(step_w, 26.0));
                    if ui
                        .add(step_btn)
                        .on_hover_text(format!("Step {} gate toggle", i + 1))
                        .clicked()
                    {
                        step.active = !step.active;
                        if step.active && step.volume < 0.12 {
                            step.volume = 0.72;
                        }
                        changed = true;
                    }

                    // 2. 303 Accent LED toggle
                    let acc_on = step.accent && step.active && in_loop;
                    let acc_btn = egui::Button::new(
                        RichText::new(if step.accent { "●" } else { "·" })
                            .font(FontId::new(10.0, FontFamily::Monospace))
                            .strong()
                            .color(if acc_on { ACCENT_ROSE } else { TEXT_MUTED }),
                    )
                    .fill(if acc_on {
                        with_alpha(ACCENT_ROSE, 40)
                    } else {
                        Color32::from_rgba_unmultiplied(20, 20, 25, 200)
                    })
                    .stroke(Stroke::new(
                        1.0_f32,
                        if acc_on {
                            with_alpha(ACCENT_ROSE, 180)
                        } else {
                            Color32::from_rgb(44, 44, 52)
                        },
                    ))
                    .min_size(Vec2::new(step_w, 20.0));
                    if ui
                        .add(acc_btn)
                        .on_hover_text("303 Accent (boosts velocity & brightness / forward shake)")
                        .clicked()
                    {
                        step.accent = !step.accent;
                        if step.accent && !step.active {
                            step.active = true;
                            if step.volume < 0.12 {
                                step.volume = 0.85;
                            }
                        }
                        changed = true;
                    }

                    ui.add_space(2.0);

                    // 3. Per-step Volume (typeable 5..100% with mini level bar)
                    let step_live = step.active && in_loop;
                    let mut vol_pct = (step.volume * 100.0).round();
                    let vol_col = if step_live { ACCENT_CYAN } else { TEXT_MUTED };
                    if step_bar_drag(ui, step_w, 20.0, step.volume, vol_col, step_live, |ui| {
                        ui.add_sized(
                            Vec2::new(step_w, 20.0),
                            egui::DragValue::new(&mut vol_pct)
                                .range(5.0..=100.0)
                                .speed(1.0)
                                .fixed_decimals(0),
                        )
                    })
                    .on_hover_text("Step volume % (drag or type)")
                    .changed()
                    {
                        step.volume = (vol_pct * 0.01).clamp(0.05, 1.0);
                        changed = true;
                    }

                    ui.add_space(2.0);

                    // 4. Per-step Duration (typeable 8..100% with mini gate bar)
                    let mut dur_pct = (step.duration * 100.0).round();
                    let dur_col = if step_live { ACCENT_AMBER } else { TEXT_MUTED };
                    if step_bar_drag(ui, step_w, 20.0, step.duration, dur_col, step_live, |ui| {
                        ui.add_sized(
                            Vec2::new(step_w, 20.0),
                            egui::DragValue::new(&mut dur_pct)
                                .range(8.0..=100.0)
                                .speed(1.0)
                                .fixed_decimals(0),
                        )
                    })
                    .on_hover_text("Step gate duration % (auto note-off)")
                    .changed()
                    {
                        step.duration = (dur_pct * 0.01).clamp(0.08, 1.0);
                        changed = true;
                    }

                    ui.add_space(2.0);

                    // 5. Per-step Pitch Offset (-12..+12 semitones, color-coded typeable well)
                    let pitch_col = if !step_live {
                        TEXT_MUTED
                    } else if step.pitch_semitones > 0 {
                        ACCENT_EMERALD
                    } else if step.pitch_semitones < 0 {
                        ACCENT_ROSE
                    } else {
                        TEXT_PRIMARY
                    };
                    if step_bar_drag(
                        ui,
                        step_w,
                        20.0,
                        (step.pitch_semitones.unsigned_abs() as f32 / 12.0).clamp(0.0, 1.0),
                        pitch_col,
                        step_live && step.pitch_semitones != 0,
                        |ui| {
                            ui.add_sized(
                                Vec2::new(step_w, 20.0),
                                egui::DragValue::new(&mut step.pitch_semitones)
                                    .range(-12..=12)
                                    .speed(0.15)
                                    .custom_formatter(|v, _| {
                                        let n = v.round() as i32;
                                        if n > 0 {
                                            format!("+{n}")
                                        } else {
                                            format!("{n}")
                                        }
                                    }),
                            )
                        },
                    )
                    .on_hover_text("Step pitch offset in semitones relative to held key")
                    .changed()
                    {
                        changed = true;
                    }
                });
            }
        });
        });
    });
    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        matrix_resp.response.rect,
        8,
        accent.primary,
        0.24,
    );

    // ---------------------------------------------------------------------
    // 3. Interactive 16-Column Vertical Bar Editor (fills remaining vertical space!)
    // ---------------------------------------------------------------------
    let rem_h = ui.available_height();
    if rem_h >= 72.0 {
        ui.add_space(6.0);
        let mode_id = ui.make_persistent_id("seq_bar_lane_mode");
        let mut lane_mode: u8 = ui
            .ctx()
            .data_mut(|d| d.get_temp::<u8>(mode_id).unwrap_or(0))
            .min(2);

        let bar_card_resp = studio_card().show(ui, |ui| {
            let inner_w = (avail_w - 20.0).max(320.0);
            ui.set_min_width(inner_w);

            // Bar lane header + mode pills
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("DRAW LANE")
                        .font(FontId::new(9.5, FontFamily::Monospace))
                        .strong()
                        .color(TEXT_SECONDARY),
                );
                for (m, lbl, col) in [
                    (0u8, "VELOCITY", ACCENT_CYAN),
                    (1u8, "DURATION", ACCENT_AMBER),
                    (2u8, "PITCH ±12", ACCENT_EMERALD),
                ] {
                    let sel = lane_mode == m;
                    let btn = egui::Button::new(
                        RichText::new(lbl)
                            .font(FontId::new(9.5, FontFamily::Monospace))
                            .strong()
                            .color(if sel { col } else { TEXT_MUTED }),
                    )
                    .fill(if sel {
                        with_alpha(col, 30)
                    } else {
                        Color32::from_rgb(20, 23, 30)
                    })
                    .stroke(Stroke::new(
                        1.0_f32,
                        if sel {
                            with_alpha(col, 150)
                        } else {
                            Color32::from_rgba_unmultiplied(255, 255, 255, 16)
                        },
                    ))
                    .min_size(Vec2::new(66.0, 20.0));
                    if ui.add(btn).clicked() {
                        lane_mode = m;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new("Click or drag across bars to sculpt groove")
                            .font(FontId::new(9.5, FontFamily::Proportional))
                            .color(TEXT_MUTED),
                    );
                });
            });
            ui.ctx().data_mut(|d| d.insert_temp(mode_id, lane_mode));
            ui.add_space(4.0);

            let graph_h = (ui.available_height() - 4.0).clamp(58.0, 170.0);
            let (graph_rect, graph_resp) =
                ui.allocate_exact_size(Vec2::new(inner_w, graph_h), egui::Sense::click_and_drag());

            // Click / drag directly on any of the 16 bars to paint values smoothly
            if graph_resp.clicked() || graph_resp.dragged() {
                if let Some(pos) = graph_resp.interact_pointer_pos() {
                    if graph_rect.contains(pos) {
                        let rel_x = ((pos.x - graph_rect.left()) / graph_rect.width().max(1.0))
                            .clamp(0.0, 0.9999);
                        let idx = ((rel_x * SEQ_STEPS as f32) as usize).min(SEQ_STEPS - 1);
                        let norm_y = (1.0 - (pos.y - graph_rect.top()) / graph_rect.height().max(1.0))
                            .clamp(0.0, 1.0);
                        let step = &mut cfg.steps[idx];
                        match lane_mode {
                            0 => {
                                step.volume = (0.05 + 0.95 * norm_y).clamp(0.05, 1.0);
                                step.active = true;
                            }
                            1 => {
                                step.duration = (0.08 + 0.92 * norm_y).clamp(0.08, 1.0);
                            }
                            _ => {
                                let semis = ((norm_y * 2.0 - 1.0) * 12.0).round() as i8;
                                step.pitch_semitones = semis.clamp(-12, 12);
                            }
                        }
                        changed = true;
                    }
                }
            }

            if ui.is_rect_visible(graph_rect) {
                let p = ui.painter_at(graph_rect);
                p.rect_filled(graph_rect, CornerRadius::same(6), BG_CARD_INNER);

                // Subtle horizontal reference grid lines (25%, 50%, 75%)
                for frac in [0.25_f32, 0.5, 0.75] {
                    let y = graph_rect.top() + graph_rect.height() * frac;
                    let alpha = if (frac - 0.5).abs() < 0.01 && lane_mode == 2 {
                        52
                    } else {
                        18
                    };
                    p.line_segment(
                        [
                            egui::pos2(graph_rect.left() + 4.0, y),
                            egui::pos2(graph_rect.right() - 4.0, y),
                        ],
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, alpha)),
                    );
                }

                let col_w = graph_rect.width() / SEQ_STEPS as f32;
                let pad_x = 3.0_f32;
                let pad_y = 5.0_f32;
                let usable_h = (graph_rect.height() - pad_y * 2.0).max(8.0);
                let mid_y = graph_rect.top() + pad_y + usable_h * 0.5;

                for i in 0..SEQ_STEPS {
                    let x0 = graph_rect.left() + i as f32 * col_w;
                    let x1 = x0 + col_w;
                    let in_loop = i < cfg.length;
                    let step = cfg.steps[i];
                    let is_playing = playhead == i as i8;

                    // Subtle beat-group shading every 4 steps
                    if (i / 4) % 2 == 1 {
                        p.rect_filled(
                            egui::Rect::from_min_max(
                                egui::pos2(x0, graph_rect.top()),
                                egui::pos2(x1, graph_rect.bottom()),
                            ),
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(255, 255, 255, 6),
                        );
                    }
                    if is_playing {
                        p.rect_filled(
                            egui::Rect::from_min_max(
                                egui::pos2(x0 + 1.0, graph_rect.top() + 1.0),
                                egui::pos2(x1 - 1.0, graph_rect.bottom() - 1.0),
                            ),
                            CornerRadius::same(4),
                            with_alpha(ACCENT_AMBER, 26),
                        );
                    }

                    let bx0 = x0 + pad_x;
                    let bx1 = (x1 - pad_x).max(bx0 + 4.0);
                    let live = step.active && in_loop;

                    match lane_mode {
                        0 | 1 => {
                            let val = if lane_mode == 0 { step.volume } else { step.duration };
                            let col = if !live {
                                Color32::from_rgb(48, 52, 64)
                            } else if step.accent && lane_mode == 0 {
                                ACCENT_ROSE
                            } else if lane_mode == 0 {
                                ACCENT_CYAN
                            } else {
                                ACCENT_AMBER
                            };
                            let bar_h = (usable_h * val.clamp(0.04, 1.0)).max(3.0);
                            let y_top = graph_rect.bottom() - pad_y - bar_h;
                            let bar_rect = egui::Rect::from_min_max(
                                egui::pos2(bx0, y_top),
                                egui::pos2(bx1, graph_rect.bottom() - pad_y),
                            );
                            p.rect_filled(
                                bar_rect,
                                CornerRadius::same(3),
                                with_alpha(col, if live { 175 } else { 70 }),
                            );
                            // Crisp bright cap line on top of each active bar
                            if live {
                                p.line_segment(
                                    [egui::pos2(bx0 + 1.0, y_top + 1.0), egui::pos2(bx1 - 1.0, y_top + 1.0)],
                                    Stroke::new(2.0_f32, col),
                                );
                            }
                        }
                        _ => {
                            let semi = step.pitch_semitones as f32;
                            let norm = (semi / 12.0).clamp(-1.0, 1.0);
                            let col = if !live {
                                Color32::from_rgb(48, 52, 64)
                            } else if semi > 0.0 {
                                ACCENT_EMERALD
                            } else if semi < 0.0 {
                                ACCENT_ROSE
                            } else {
                                Color32::from_rgb(130, 140, 158)
                            };
                            let half_h = usable_h * 0.48;
                            let (y0, y1) = if norm >= 0.0 {
                                (mid_y - (half_h * norm).max(2.0), mid_y)
                            } else {
                                (mid_y, mid_y + (half_h * (-norm)).max(2.0))
                            };
                            let bar_rect = egui::Rect::from_min_max(
                                egui::pos2(bx0, y0),
                                egui::pos2(bx1, y1),
                            );
                            p.rect_filled(
                                bar_rect,
                                CornerRadius::same(3),
                                with_alpha(col, if live { 180 } else { 70 }),
                            );
                        }
                    }
                }

                p.rect_stroke(
                    graph_rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
                    egui::StrokeKind::Inside,
                );
            }
        });
        paint_neon_frame_9slice(
            ui.painter(),
            neon_frame_tex,
            bar_card_resp.response.rect,
            8,
            accent.primary,
            0.20,
        );
    }

    if changed {
        shared.mutate_sequencer(|s| {
            *s = cfg;
        });
    }
}

fn row_label(ui: &mut Ui, text: &str, h: f32, col: Color32) {
    ui.add_sized(
        Vec2::new(40.0, h),
        egui::Label::new(
            RichText::new(text)
                .font(FontId::new(9.5, FontFamily::Monospace))
                .strong()
                .color(col),
        ),
    );
}

/// Sleek recessed dark-obsidian numeric pill with color-coded neon hairline border.
fn styled_numeric_pill(
    ui: &mut Ui,
    accent: Color32,
    min_w: f32,
    add_widget: impl FnOnce(&mut Ui) -> egui::Response,
) -> egui::Response {
    let mut inner_resp = None;
    egui::Frame::NONE
        .fill(BG_CARD_INNER)
        .stroke(Stroke::new(1.0_f32, with_alpha(accent, 95)))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(5, 2))
        .show(ui, |ui| {
            ui.set_min_width(min_w);
            ui.style_mut().visuals.widgets.inactive.bg_fill = Color32::TRANSPARENT;
            ui.style_mut().visuals.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
            ui.style_mut().visuals.widgets.inactive.bg_stroke = Stroke::NONE;
            ui.style_mut().visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, accent);
            ui.style_mut().visuals.widgets.hovered.bg_fill = with_alpha(accent, 22);
            ui.style_mut().visuals.widgets.hovered.weak_bg_fill = with_alpha(accent, 22);
            ui.style_mut().visuals.widgets.hovered.bg_stroke = Stroke::NONE;
            ui.style_mut().visuals.widgets.active.bg_fill = with_alpha(accent, 36);
            ui.style_mut().visuals.widgets.active.bg_stroke = Stroke::NONE;
            inner_resp = Some(add_widget(ui));
        });
    inner_resp.unwrap()
}

/// Tactile dark-glass button for sequencer transport/library controls.
fn tactile_icon_button(ui: &mut Ui, label: &str, accent: Color32, min_w: f32) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(FontId::new(10.0, FontFamily::Monospace))
                .strong()
                .color(accent),
        )
        .fill(Color32::from_rgb(20, 24, 31))
        .stroke(Stroke::new(1.0_f32, with_alpha(accent, 115)))
        .corner_radius(CornerRadius::same(5))
        .min_size(Vec2::new(min_w, 22.0)),
    )
}

/// Recessed step cell with subtle neon fill meter behind a typeable `DragValue`.
fn step_bar_drag(
    ui: &mut Ui,
    w: f32,
    h: f32,
    norm: f32,
    col: Color32,
    lit: bool,
    add_widget: impl FnOnce(&mut Ui) -> egui::Response,
) -> egui::Response {
    let mut resp_out = None;
    let frame_resp = egui::Frame::NONE
        .fill(BG_CARD_INNER)
        .stroke(Stroke::new(
            1.0_f32,
            if lit {
                with_alpha(col, 90)
            } else {
                Color32::from_rgb(40, 42, 48)
            },
        ))
        .corner_radius(CornerRadius::same(4))
        .show(ui, |ui| {
            ui.set_min_size(Vec2::new(w, h));
            ui.set_max_size(Vec2::new(w, h));
            if lit && norm > 0.01 {
                let rect = ui.max_rect();
                let bar_h = 3.0_f32;
                let fill_w = (rect.width() - 2.0) * norm.clamp(0.0, 1.0);
                let bar_rect = egui::Rect::from_min_size(
                    egui::pos2(rect.left() + 1.0, rect.bottom() - bar_h - 1.0),
                    Vec2::new(fill_w, bar_h),
                );
                ui.painter().rect_filled(
                    bar_rect,
                    CornerRadius::same(1),
                    with_alpha(col, 155),
                );
            }
            ui.style_mut().visuals.widgets.inactive.bg_fill = Color32::TRANSPARENT;
            ui.style_mut().visuals.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
            ui.style_mut().visuals.widgets.inactive.bg_stroke = Stroke::NONE;
            ui.style_mut().visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, col);
            ui.style_mut().visuals.widgets.hovered.bg_fill = with_alpha(col, 24);
            ui.style_mut().visuals.widgets.hovered.weak_bg_fill = with_alpha(col, 24);
            ui.style_mut().visuals.widgets.hovered.bg_stroke = Stroke::NONE;
            ui.style_mut().visuals.widgets.active.bg_fill = with_alpha(col, 40);
            ui.style_mut().visuals.widgets.active.bg_stroke = Stroke::NONE;
            resp_out = Some(add_widget(ui));
        });
    let _ = frame_resp;
    resp_out.unwrap()
}

struct GrooveTemplate {
    category: &'static str,
    name: &'static str,
    subdivision: SeqSubdivision,
    shuffle: f32,
    accent_boost: f32,
    length: usize,
    active: [u8; SEQ_STEPS],
    accent: [u8; SEQ_STEPS],
    volume: [u8; SEQ_STEPS],
    duration: [u8; SEQ_STEPS],
    pitch: [i8; SEQ_STEPS],
}

const GROOVE_LIBRARY: &[GrooveTemplate] = &[
    // --- SHAKERS & PERCUSSION ---
    GrooveTemplate {
        category: "SHAKER",
        name: "Shaker 16th Straight",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.14,
        accent_boost: 0.45,
        length: 16,
        active: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        accent: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        volume: [94, 40, 68, 42, 92, 38, 66, 44, 94, 40, 68, 42, 92, 42, 70, 48],
        duration: [60, 28, 42, 28, 60, 28, 42, 30, 60, 28, 42, 28, 60, 30, 44, 32],
        pitch: [0, -1, 1, -1, 0, -1, 1, -1, 0, -1, 1, -1, 0, -1, 1, 0],
    },
    GrooveTemplate {
        category: "SHAKER",
        name: "Shaker 16th Swung Push",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.44,
        accent_boost: 0.50,
        length: 16,
        active: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        accent: [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        volume: [72, 36, 95, 45, 70, 36, 95, 48, 72, 36, 95, 45, 70, 40, 96, 52],
        duration: [42, 24, 65, 28, 42, 24, 65, 30, 42, 24, 65, 28, 42, 26, 68, 32],
        pitch: [-1, -2, 1, 0, -1, -2, 1, 0, -1, -2, 1, 0, -1, -2, 1, 0],
    },
    GrooveTemplate {
        category: "SHAKER",
        name: "Cabasa Offbeat Pocket",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.28,
        accent_boost: 0.48,
        length: 16,
        active: [1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1],
        accent: [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
        volume: [88, 0, 62, 78, 70, 0, 90, 0, 88, 0, 62, 78, 70, 0, 92, 54],
        duration: [48, 30, 36, 55, 40, 30, 62, 30, 48, 30, 36, 55, 40, 30, 62, 30],
        pitch: [0, 0, 1, 2, 0, 0, 2, 0, 0, 0, 1, 2, 0, 0, 2, -1],
    },
    GrooveTemplate {
        category: "SHAKER",
        name: "Train Beat Shuffle",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.36,
        accent_boost: 0.55,
        length: 16,
        active: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        accent: [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        volume: [55, 42, 62, 48, 98, 42, 60, 46, 55, 42, 62, 48, 98, 44, 65, 50],
        duration: [32, 26, 36, 28, 70, 26, 36, 28, 32, 26, 36, 28, 70, 28, 38, 30],
        pitch: [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    },
    // --- LATIN & AFRO-CUBAN ---
    GrooveTemplate {
        category: "LATIN",
        name: "Bossa Nova Ganza",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.10,
        accent_boost: 0.45,
        length: 16,
        active: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        accent: [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0],
        volume: [92, 42, 52, 86, 50, 40, 88, 44, 52, 40, 84, 44, 90, 42, 56, 46],
        duration: [56, 26, 32, 54, 34, 26, 56, 28, 34, 26, 52, 28, 56, 26, 36, 28],
        pitch: [0, -1, 0, 1, 0, -1, 1, -1, 0, -1, 1, -1, 0, -1, 0, 0],
    },
    GrooveTemplate {
        category: "LATIN",
        name: "Samba Batucada Push",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.22,
        accent_boost: 0.58,
        length: 16,
        active: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        accent: [1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0],
        volume: [94, 38, 48, 92, 50, 38, 48, 90, 94, 38, 48, 92, 50, 40, 90, 46],
        duration: [52, 22, 28, 58, 30, 22, 28, 58, 52, 22, 28, 58, 30, 24, 56, 26],
        pitch: [0, -1, 0, 2, 0, -1, 0, 2, 0, -1, 0, 2, 0, -1, 2, 0],
    },
    GrooveTemplate {
        category: "LATIN",
        name: "Afro-Cuban 6/8 Bembe (12)",
        subdivision: SeqSubdivision::SixteenthTriplet,
        shuffle: 0.0,
        accent_boost: 0.52,
        length: 12,
        active: [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
        accent: [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        volume: [96, 0, 64, 0, 90, 56, 0, 92, 0, 66, 0, 86, 0, 0, 0, 0],
        duration: [58, 30, 40, 30, 55, 34, 30, 55, 30, 40, 30, 50, 30, 30, 30, 30],
        pitch: [0, 0, 2, 0, 0, -2, 0, 3, 0, 2, 0, 0, 0, 0, 0, 0],
    },
    GrooveTemplate {
        category: "LATIN",
        name: "Reggae One-Drop Skank",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.50,
        accent_boost: 0.45,
        length: 16,
        active: [1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0],
        accent: [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        volume: [62, 0, 56, 0, 95, 0, 58, 48, 62, 0, 56, 0, 95, 0, 62, 0],
        duration: [35, 30, 32, 30, 68, 30, 34, 28, 35, 30, 32, 30, 68, 30, 38, 30],
        pitch: [0, 0, 0, 0, 2, 0, 0, -1, 0, 0, 0, 0, 2, 0, 0, 0],
    },
    // --- CLUB, HATS & BREAKS ---
    GrooveTemplate {
        category: "CLUB",
        name: "House Offbeat Hats",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.24,
        accent_boost: 0.55,
        length: 16,
        active: [1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1],
        accent: [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        volume: [54, 0, 96, 46, 54, 0, 96, 0, 54, 0, 96, 46, 54, 0, 96, 52],
        duration: [28, 25, 72, 24, 28, 25, 72, 25, 28, 25, 72, 24, 28, 25, 72, 28],
        pitch: [0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0],
    },
    GrooveTemplate {
        category: "CLUB",
        name: "Trap 1/32 Ratchet Hats",
        subdivision: SeqSubdivision::ThirtySecond,
        shuffle: 0.08,
        accent_boost: 0.52,
        length: 16,
        active: [1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1],
        accent: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        volume: [92, 0, 68, 0, 88, 60, 74, 86, 92, 0, 66, 0, 72, 0, 88, 70],
        duration: [42, 20, 35, 20, 30, 25, 25, 30, 42, 20, 35, 20, 38, 20, 35, 28],
        pitch: [0, 0, 0, 0, 0, -2, -4, -6, 0, 0, 0, 0, 0, 0, 2, 0],
    },
    GrooveTemplate {
        category: "CLUB",
        name: "Funk Ghost Pocket",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.30,
        accent_boost: 0.60,
        length: 16,
        active: [1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1],
        accent: [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
        volume: [92, 0, 44, 52, 98, 0, 0, 48, 0, 42, 86, 0, 98, 0, 46, 56],
        duration: [50, 25, 28, 30, 65, 25, 25, 28, 25, 26, 52, 25, 65, 25, 28, 32],
        pitch: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    },
    GrooveTemplate {
        category: "CLUB",
        name: "UK Garage 2-Step",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.56,
        accent_boost: 0.48,
        length: 16,
        active: [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1],
        accent: [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0],
        volume: [90, 0, 56, 84, 0, 0, 92, 0, 64, 52, 0, 86, 0, 0, 90, 58],
        duration: [44, 25, 32, 48, 25, 25, 58, 25, 36, 28, 25, 48, 25, 25, 56, 30],
        pitch: [0, 0, 0, 2, 0, 0, 2, 0, 0, -1, 0, 2, 0, 0, 2, 0],
    },
    // --- 303 & MELODIC ARPS ---
    GrooveTemplate {
        category: "303 / ARP",
        name: "303 Acid Classic",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.28,
        accent_boost: 0.65,
        length: 16,
        active: [1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1],
        accent: [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0],
        volume: [95, 70, 95, 72, 74, 70, 95, 72, 95, 70, 95, 70, 74, 95, 72, 70],
        duration: [75, 42, 75, 42, 45, 42, 75, 42, 75, 42, 75, 42, 45, 75, 42, 40],
        pitch: [0, 0, 12, 0, 3, 0, 7, 10, 0, 0, 12, 7, 5, 3, 0, -2],
    },
    GrooveTemplate {
        category: "303 / ARP",
        name: "303 Squelch Bassline",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.18,
        accent_boost: 0.70,
        length: 16,
        active: [1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0],
        accent: [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0],
        volume: [96, 68, 0, 92, 74, 0, 94, 0, 76, 92, 0, 70, 0, 96, 72, 0],
        duration: [80, 35, 30, 70, 48, 30, 78, 30, 45, 72, 30, 40, 30, 82, 40, 30],
        pitch: [0, 0, 0, 12, 0, 0, 10, 0, 7, 12, 0, 5, 0, 3, 0, 0],
    },
    GrooveTemplate {
        category: "303 / ARP",
        name: "Marimba Poly-Arp (12)",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.12,
        accent_boost: 0.42,
        length: 12,
        active: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        accent: [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        volume: [92, 68, 74, 90, 66, 76, 92, 70, 78, 88, 68, 74, 0, 0, 0, 0],
        duration: [65, 50, 55, 65, 50, 55, 65, 50, 55, 65, 50, 55, 40, 40, 40, 40],
        pitch: [0, 4, 7, 12, 7, 4, 2, 5, 9, 12, 9, 5, 0, 0, 0, 0],
    },
    GrooveTemplate {
        category: "303 / ARP",
        name: "Chime Pentatonic Cascade",
        subdivision: SeqSubdivision::Sixteenth,
        shuffle: 0.08,
        accent_boost: 0.35,
        length: 16,
        active: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        accent: [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        volume: [90, 82, 78, 76, 74, 72, 70, 68, 88, 80, 76, 72, 68, 64, 60, 56],
        duration: [85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85],
        pitch: [0, 2, 4, 7, 9, 12, 9, 7, 12, 9, 7, 4, 2, 0, 2, 4],
    },
];

fn apply_groove_preset(cfg: &mut SequencerConfig, idx: usize) {
    let g = &GROOVE_LIBRARY[idx.min(GROOVE_LIBRARY.len() - 1)];
    cfg.subdivision = g.subdivision;
    cfg.shuffle = g.shuffle;
    cfg.accent_boost = g.accent_boost;
    cfg.length = g.length.clamp(1, SEQ_STEPS);
    for (i, s) in cfg.steps.iter_mut().enumerate() {
        s.active = g.active[i] != 0;
        s.accent = g.accent[i] != 0;
        s.volume = (g.volume[i] as f32 * 0.01).clamp(0.05, 1.0);
        s.duration = (g.duration[i] as f32 * 0.01).clamp(0.08, 1.0);
        s.pitch_semitones = g.pitch[i].clamp(-12, 12);
    }
}
