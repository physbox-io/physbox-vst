//! Pure-`egui` cross-platform `.meshvst` / `.json` preset file browser & drag-and-drop loader.
//! Zero GTK / C dialog dependencies — never blocks DAW host UI threads on Linux or Windows.

use std::path::{Path, PathBuf};

use nih_plug_egui::egui::{
    self, Align2, Color32, Context, CornerRadius, FontFamily, FontId, Key, Pos2, Rect, RichText,
    ScrollArea, Stroke, StrokeKind, TextEdit, Vec2,
};

use super::theme::{
    with_alpha, ACCENT_AMBER, ACCENT_CYAN, ACCENT_EMERALD, ACCENT_ROSE, BG_CARD, BG_CARD_INNER,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

const MAX_PRESET_BYTES: u64 = 16 * 1024 * 1024; // 16 MB safety cap

#[derive(Debug, Clone)]
pub struct LoadedPresetPayload {
    pub raw_json: String,
    pub source_label: String,
    pub path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct DirEntryRow {
    name: String,
    path: PathBuf,
    is_dir: bool,
    size_bytes: u64,
}

pub fn is_supported_preset_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            ext.eq_ignore_ascii_case("meshvst")
                || ext.eq_ignore_ascii_case("json")
                || ext.eq_ignore_ascii_case("mesh")
        })
        .unwrap_or(false)
}

pub fn load_file_payload(path: &Path) -> Result<LoadedPresetPayload, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Cannot access '{}': {e}", path.display()))?;
    if meta.is_dir() {
        return Err(format!("'{}' is a directory, not a preset file", path.display()));
    }
    if meta.len() > MAX_PRESET_BYTES {
        return Err(format!(
            "Preset file '{}' ({:.1} MB) exceeds 16 MB limit",
            path.display(),
            meta.len() as f64 / (1024.0 * 1024.0)
        ));
    }
    let raw_json = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    let source_label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("External Preset")
        .to_string();

    Ok(LoadedPresetPayload {
        raw_json,
        source_label,
        path: Some(path.to_path_buf()),
    })
}

/// Checks `egui` raw input for hovered/dropped `.meshvst` or `.json` files and renders a
/// translucent drop-target banner while dragging a file over the plugin window.
pub fn handle_drag_and_drop(ctx: &Context) -> Option<Result<LoadedPresetPayload, String>> {
    let is_hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
    if is_hovering {
        let screen = ctx.screen_rect();
        let layer_painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("mesh_vst_drop_overlay"),
        ));
        layer_painter.rect_filled(
            screen.shrink(6.0),
            CornerRadius::same(10),
            Color32::from_rgba_unmultiplied(10, 22, 38, 220),
        );
        layer_painter.rect_stroke(
            screen.shrink(10.0),
            CornerRadius::same(10),
            Stroke::new(2.0_f32, ACCENT_CYAN),
            StrokeKind::Inside,
        );
        layer_painter.text(
            screen.center() - Vec2::new(0.0, 10.0),
            Align2::CENTER_CENTER,
            "DROP .MESHVST OR .JSON PRESET FILE",
            FontId::new(16.0, FontFamily::Proportional),
            ACCENT_CYAN,
        );
        layer_painter.text(
            screen.center() + Vec2::new(0.0, 14.0),
            Align2::CENTER_CENTER,
            "Loads 3D Mesh simulation snapshot + physical acoustics immediately",
            FontId::new(12.0, FontFamily::Proportional),
            TEXT_PRIMARY,
        );
    }

    let dropped = ctx.input(|i| i.raw.dropped_files.clone());
    let first = dropped.into_iter().next()?;

    if let Some(bytes) = first.bytes {
        if bytes.len() as u64 > MAX_PRESET_BYTES {
            return Some(Err("Dropped file exceeds 16 MB limit".to_string()));
        }
        let label = if !first.name.is_empty() {
            first.name.clone()
        } else if let Some(ref p) = first.path {
            p.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Dropped Preset")
                .to_string()
        } else {
            "Dropped Preset".to_string()
        };
        return Some(
            std::str::from_utf8(&bytes)
                .map(|s| LoadedPresetPayload {
                    raw_json: s.to_string(),
                    source_label: label,
                    path: first.path,
                })
                .map_err(|e| format!("Dropped file is not valid UTF-8 JSON: {e}")),
        );
    }

    if let Some(path) = first.path {
        return Some(load_file_payload(&path));
    }

    None
}

/// Pure-`egui` modal directory & file browser for loading `.meshvst` / `.json` presets.
pub struct PresetFileBrowser {
    pub is_open: bool,
    current_dir: PathBuf,
    path_input: String,
    search_filter: String,
    preset_extensions_only: bool,
    entries: Vec<DirEntryRow>,
    selected_path: Option<PathBuf>,
    dir_error: Option<String>,
}

impl Default for PresetFileBrowser {
    fn default() -> Self {
        Self::new()
    }
}

impl PresetFileBrowser {
    pub fn new() -> Self {
        let start_dir = default_initial_directory();
        let path_input = start_dir.to_string_lossy().into_owned();
        Self {
            is_open: false,
            current_dir: start_dir,
            path_input,
            search_filter: String::new(),
            preset_extensions_only: true,
            entries: Vec::new(),
            selected_path: None,
            dir_error: None,
        }
    }

    pub fn open(&mut self) {
        self.is_open = true;
        self.refresh_entries();
    }

    pub fn navigate_to(&mut self, dir: PathBuf) {
        self.current_dir = dir;
        self.path_input = self.current_dir.to_string_lossy().into_owned();
        self.selected_path = None;
        self.refresh_entries();
    }

    pub fn refresh_entries(&mut self) {
        self.entries.clear();
        self.dir_error = None;

        let rd = match std::fs::read_dir(&self.current_dir) {
            Ok(rd) => rd,
            Err(e) => {
                self.dir_error = Some(format!(
                    "Unable to list '{}': {e}",
                    self.current_dir.display()
                ));
                return;
            }
        };

        for entry_res in rd.flatten() {
            let path = entry_res.path();
            let Some(name_os) = path.file_name() else {
                continue;
            };
            let name = name_os.to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let (is_dir, size_bytes) = match entry_res.metadata() {
                Ok(m) => (m.is_dir(), m.len()),
                Err(_) => continue,
            };
            if !is_dir && self.preset_extensions_only && !is_supported_preset_extension(&path) {
                continue;
            }
            self.entries.push(DirEntryRow {
                name,
                path,
                is_dir,
                size_bytes,
            });
        }

        self.entries.sort_by(|a, b| {
            b.is_dir
                .cmp(&a.is_dir)
                .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
        });
    }

    /// Shows the modal file picker if open; returns `Some(Result<LoadedPresetPayload, String>)` when a preset is chosen.
    pub fn show(&mut self, ctx: &Context) -> Option<Result<LoadedPresetPayload, String>> {
        if !self.is_open {
            return None;
        }

        let mut outcome: Option<Result<LoadedPresetPayload, String>> = None;
        let mut keep_open = self.is_open;
        let mut pending_nav: Option<PathBuf> = None;
        let mut needs_refresh = false;

        egui::Window::new("Load Mesh Simulation Preset (.meshvst / .json)")
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(true)
            .default_size(Vec2::new(620.0, 420.0))
            .min_size(Vec2::new(480.0, 320.0))
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .frame(
                egui::Frame::NONE
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.2_f32, ACCENT_CYAN))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ctx, |ui| {
                // Quick-location bookmarks
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    if ui.button("⬆ Up").clicked() {
                        if let Some(parent) = self.current_dir.parent() {
                            pending_nav = Some(parent.to_path_buf());
                        }
                    }
                    for (label, target) in quick_bookmark_dirs() {
                        if ui.button(label).clicked() {
                            pending_nav = Some(target);
                        }
                    }
                    if ui.button("↻ Refresh").clicked() {
                        needs_refresh = true;
                    }
                });

                ui.add_space(4.0);

                // Direct Path / File bar
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Path:")
                            .font(FontId::new(11.0, FontFamily::Proportional))
                            .color(TEXT_SECONDARY),
                    );
                    let edit_w = (ui.available_width() - 78.0).max(120.0);
                    let resp = ui.add(
                        TextEdit::singleline(&mut self.path_input)
                            .desired_width(edit_w)
                            .font(FontId::new(11.0, FontFamily::Monospace)),
                    );
                    let enter_pressed =
                        resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if ui.button("Go / Open").clicked() || enter_pressed {
                        let candidate = PathBuf::from(self.path_input.trim());
                        if candidate.is_dir() {
                            pending_nav = Some(candidate);
                        } else if candidate.is_file() {
                            outcome = Some(load_file_payload(&candidate));
                        } else {
                            self.dir_error = Some(format!(
                                "Path '{}' does not exist",
                                candidate.display()
                            ));
                        }
                    }
                });

                // Filter bar
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Filter:")
                            .font(FontId::new(10.5, FontFamily::Proportional))
                            .color(TEXT_MUTED),
                    );
                    ui.add(
                        TextEdit::singleline(&mut self.search_filter)
                            .desired_width(180.0)
                            .hint_text("Search preset name..."),
                    );
                    if ui
                        .checkbox(&mut self.preset_extensions_only, ".meshvst / .json only")
                        .changed()
                    {
                        needs_refresh = true;
                    }
                });

                if let Some(ref err) = self.dir_error {
                    ui.colored_label(ACCENT_ROSE, err);
                }

                ui.add_space(4.0);

                // Directory listing area
                let list_h = (ui.available_height() - 38.0).max(140.0);
                egui::Frame::NONE
                    .fill(BG_CARD_INNER)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        ScrollArea::vertical()
                            .max_height(list_h)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                let needle = self.search_filter.trim().to_ascii_lowercase();
                                let mut shown = 0usize;
                                for row in &self.entries {
                                    if !needle.is_empty()
                                        && !row.name.to_ascii_lowercase().contains(&needle)
                                    {
                                        continue;
                                    }
                                    shown += 1;
                                    let is_selected =
                                        self.selected_path.as_deref() == Some(row.path.as_path());

                                    let prefix = if row.is_dir { "[DIR]" } else { "PRESET" };
                                    let prefix_col =
                                        if row.is_dir { ACCENT_AMBER } else { ACCENT_EMERALD };

                                    let (row_rect, resp) = ui.allocate_exact_size(
                                        Vec2::new(ui.available_width(), 22.0),
                                        egui::Sense::click(),
                                    );
                                    if ui.is_rect_visible(row_rect) {
                                        let p = ui.painter();
                                        if is_selected {
                                            p.rect_filled(
                                                row_rect,
                                                CornerRadius::same(4),
                                                Color32::from_rgb(22, 62, 92),
                                            );
                                        } else if resp.hovered() {
                                            p.rect_filled(
                                                row_rect,
                                                CornerRadius::same(4),
                                                Color32::from_rgb(20, 29, 44),
                                            );
                                        }
                                        p.text(
                                            Pos2::new(row_rect.left() + 6.0, row_rect.center().y),
                                            Align2::LEFT_CENTER,
                                            prefix,
                                            FontId::new(9.5, FontFamily::Monospace),
                                            prefix_col,
                                        );
                                        p.text(
                                            Pos2::new(row_rect.left() + 54.0, row_rect.center().y),
                                            Align2::LEFT_CENTER,
                                            &row.name,
                                            FontId::new(11.5, FontFamily::Proportional),
                                            TEXT_PRIMARY,
                                        );
                                        if !row.is_dir {
                                            p.text(
                                                Pos2::new(
                                                    row_rect.right() - 8.0,
                                                    row_rect.center().y,
                                                ),
                                                Align2::RIGHT_CENTER,
                                                format_file_size(row.size_bytes),
                                                FontId::new(9.5, FontFamily::Monospace),
                                                TEXT_MUTED,
                                            );
                                        }
                                    }

                                    if resp.clicked() {
                                        self.selected_path = Some(row.path.clone());
                                        if !row.is_dir {
                                            self.path_input =
                                                row.path.to_string_lossy().into_owned();
                                        }
                                    }
                                    if resp.double_clicked() {
                                        if row.is_dir {
                                            pending_nav = Some(row.path.clone());
                                        } else {
                                            outcome = Some(load_file_payload(&row.path));
                                        }
                                    }
                                }
                                if shown == 0 {
                                    ui.label(
                                        RichText::new(
                                            "No matching .meshvst or .json files in this directory.",
                                        )
                                        .color(TEXT_MUTED),
                                    );
                                }
                            });
                    });

                ui.add_space(6.0);

                // Action buttons
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Tip: You can also drag & drop .meshvst / .json files directly onto the plugin window.")
                            .font(FontId::new(10.0, FontFamily::Proportional))
                            .color(TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Cancel").clicked() {
                            self.is_open = false;
                        }
                        let can_load = self
                            .selected_path
                            .as_ref()
                            .map(|p| p.is_file())
                            .unwrap_or(false);
                        if ui
                            .add_enabled(can_load, egui::Button::new("Load Preset"))
                            .clicked()
                        {
                            if let Some(ref sel) = self.selected_path {
                                outcome = Some(load_file_payload(sel));
                            }
                        }
                    });
                });
            });

        if !keep_open {
            self.is_open = false;
        }
        if let Some(dir) = pending_nav {
            self.navigate_to(dir);
        } else if needs_refresh {
            self.refresh_entries();
        }
        if outcome.is_some() {
            self.is_open = false;
        }

        outcome
    }
}

fn candidate_preset_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            dirs.push(exe_dir.join("presets"));
            if let Some(grandparent) = exe_dir.parent().and_then(|p| p.parent()) {
                dirs.push(grandparent.join("presets"));
            }
        }
    }
    dirs.push(PathBuf::from("presets"));
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        dirs.push(PathBuf::from(home).join("physbox_vst").join("presets"));
    }
    #[cfg(target_os = "windows")]
    {
        dirs.push(PathBuf::from(r"C:\src\physbox_vst\dist\presets"));
        dirs.push(PathBuf::from(r"C:\src\physbox_vst\presets"));
    }
    #[cfg(not(target_os = "windows"))]
    {
        dirs.push(PathBuf::from("/mnt/c/src/physbox_vst/dist/presets"));
        dirs.push(PathBuf::from("/mnt/c/src/physbox_vst/presets"));
    }
    dirs
}

fn default_initial_directory() -> PathBuf {
    for candidate in candidate_preset_dirs() {
        if candidate.is_dir() {
            if let Ok(canon) = candidate.canonicalize() {
                return canon;
            }
            return candidate;
        }
    }
    std::env::current_dir()
        .or_else(|_| {
            std::env::var("HOME")
                .or_else(|_| std::env::var("USERPROFILE"))
                .map(PathBuf::from)
        })
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn quick_bookmark_dirs() -> Vec<(&'static str, PathBuf)> {
    let mut out = Vec::new();
    for p in candidate_preset_dirs() {
        if p.is_dir() {
            out.push(("Presets", p));
            break;
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        let hp = PathBuf::from(home);
        if hp.is_dir() {
            let dl = hp.join("Downloads");
            let desk = hp.join("Desktop");
            out.push(("Home", hp));
            if desk.is_dir() {
                out.push(("Desktop", desk));
            }
            if dl.is_dir() {
                out.push(("Downloads", dl));
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        let c_src = PathBuf::from(r"C:\src");
        if c_src.is_dir() {
            out.push((r"C:\src", c_src));
        }
        let c_root = PathBuf::from(r"C:\");
        if c_root.is_dir() {
            out.push((r"C:\", c_root));
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let wsl_c = PathBuf::from("/mnt/c/src");
        if wsl_c.is_dir() {
            out.push(("/mnt/c/src", wsl_c));
        }
    }
    out
}

fn format_file_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

/// Draws a sleek segmented neon LED stereo output meter (`L` and `R`) in the top strip.
pub fn draw_stereo_vu_meter(ui: &mut egui::Ui, peak_l: f32, peak_r: f32) {
    ui.allocate_ui_with_layout(
        Vec2::new(82.0, 18.0),
        egui::Layout::top_down(egui::Align::LEFT),
        |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            for (ch, pk) in [("L", peak_l), ("R", peak_r)] {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(
                        RichText::new(ch)
                            .font(FontId::new(8.5, FontFamily::Monospace))
                            .color(TEXT_MUTED),
                    );
                    let (r, _) =
                        ui.allocate_exact_size(Vec2::new(66.0, 6.5), egui::Sense::hover());
                    if ui.is_rect_visible(r) {
                        let p = ui.painter();
                        p.rect_filled(r, CornerRadius::same(3), BG_CARD_INNER);
                        let level = pk.clamp(0.0, 1.25).sqrt().clamp(0.0, 1.0);
                        let segs = 12usize;
                        let gap = 1.4_f32;
                        let seg_w =
                            ((r.width() - 4.0) - gap * (segs as f32 - 1.0)) / (segs as f32);
                        let lit = (level * segs as f32).ceil() as usize;
                        for i in 0..segs {
                            let x0 = r.left() + 2.0 + (i as f32) * (seg_w + gap);
                            let sr = Rect::from_min_size(
                                Pos2::new(x0, r.top() + 1.2),
                                Vec2::new(seg_w.max(1.5), r.height() - 2.4),
                            );
                            let col = if i >= 10 {
                                ACCENT_ROSE
                            } else if i >= 7 {
                                ACCENT_AMBER
                            } else if i >= 4 {
                                ACCENT_CYAN
                            } else {
                                ACCENT_EMERALD
                            };
                            if i < lit && level > 0.01 {
                                p.rect_filled(
                                    sr.expand(0.8),
                                    CornerRadius::same(2),
                                    with_alpha(col, 65),
                                );
                                p.rect_filled(sr, CornerRadius::same(1), col);
                            } else {
                                p.rect_filled(sr, CornerRadius::same(1), with_alpha(col, 22));
                            }
                        }
                        p.rect_stroke(
                            r,
                            CornerRadius::same(3),
                            Stroke::new(1.0_f32, with_alpha(BORDER_SUBTLE, 145)),
                            StrokeKind::Inside,
                        );
                    }
                });
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_meshvst_and_json_extensions_case_insensitively() {
        assert!(is_supported_preset_extension(Path::new("cornet.meshvst")));
        assert!(is_supported_preset_extension(Path::new("MARIMBA.MESHVST")));
        assert!(is_supported_preset_extension(Path::new("clarinet.json")));
        assert!(!is_supported_preset_extension(Path::new("readme.txt")));
        assert!(!is_supported_preset_extension(Path::new("image.png")));
    }

    #[test]
    fn browser_lists_preset_files_and_loads_payload_cleanly() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "mesh_vst_browser_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(tmp_dir.join("subbank")).unwrap();
        let preset_file = tmp_dir.join("test_horn.meshvst");
        std::fs::write(&preset_file, r#"{"name":"Test Horn"}"#).unwrap();
        std::fs::write(tmp_dir.join("ignored.txt"), "ignore me").unwrap();

        let mut browser = PresetFileBrowser::new();
        browser.navigate_to(tmp_dir.clone());
        // Should contain `subbank` (dir first) and `test_horn.meshvst`, hiding `ignored.txt`
        assert_eq!(browser.entries.len(), 2);
        assert!(browser.entries[0].is_dir);
        assert_eq!(browser.entries[0].name, "subbank");
        assert_eq!(browser.entries[1].name, "test_horn.meshvst");

        let payload = load_file_payload(&preset_file).expect("should read .meshvst payload");
        assert_eq!(payload.source_label, "test_horn.meshvst");
        assert!(payload.raw_json.contains("Test Horn"));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
