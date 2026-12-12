//! Mesh 3D simulation PNG base64 decoder, O(1) revision/hash texture cache,
//! aspect-ratio-preserving viewport renderer, and procedural acoustic schematic fallback.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use base64::Engine as _;
use nih_plug_egui::egui::{
    self, Align2, Color32, ColorImage, Context, CornerRadius, FontFamily, FontId, Pos2, Rect,
    RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2,
};

use super::theme::{
    extract_neon_accent_from_rgba, studio_card, telemetry_badge, with_alpha, InstrumentAccent,
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_EMERALD, ACCENT_VIOLET, BG_CARD_INNER, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

const MAX_IMAGE_DIM: u32 = 4096;

/// Decoded RGBA8 simulation snapshot ready for GPU texture upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPreviewImage {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Schematic fallback style used when a preset has no embedded PNG image.
#[derive(Debug, Clone)]
pub enum SchematicKind<'a> {
    WindBore {
        /// Optional normalized bore radii `[0.0..=1.0]` from mouthpiece to bell.
        profile_radii_m: &'a [f32],
        mouth_radius_m: f32,
        bell_radius_m: f32,
        is_flared: bool,
        tonehole_fractions: &'a [f32],
    },
    BowedString {
        bow_beta: f32,
        helmholtz_hz: Option<f32>,
        bridge_hill_hz: Option<f32>,
        regime_label: &'a str,
    },
    ModalPercussion {
        is_arched: bool,
        is_plate: bool,
        mode_count: usize,
    },
    PluckedString {
        has_soundbox: bool,
        inharmonicity_b: f32,
    },
}

/// Zero-allocation borrowed view-model summary for rendering the Mesh Simulation Viewport Card.
pub struct ViewportTelemetry<'a> {
    pub preset_name: &'a str,
    pub category: &'a str,
    pub description: &'a str,
    pub schematic: SchematicKind<'a>,
    pub badge_instrument: &'a str,
    pub badge_regime: &'a str,
    pub badge_pitch: &'a str,
    pub badge_geometry: &'a str,
    /// Optional 3D Vibro-Acoustic FIR pill (e.g. `"3D Vibro-IR (4096 taps)"`).
    pub badge_body_ir: Option<&'a str>,
}

/// Fast 64-bit FNV-1a hash of the base64 string so texture cache keys never allocate.
pub fn hash_b64_payload(payload: Option<&str>) -> u64 {
    let Some(s) = payload else {
        return 0;
    };
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Pure-Rust base64 -> RGBA8 PNG decoder.
/// Accepts raw base64, multi-line whitespace-wrapped base64, or `data:image/png;base64,...` URIs.
pub fn decode_preview_png_base64(b64_input: &str) -> Result<DecodedPreviewImage, String> {
    let trimmed = b64_input.trim();
    if trimmed.is_empty() {
        return Err("Empty base64 PNG payload".to_string());
    }

    let raw_b64 = if let Some(idx) = trimmed.find(";base64,") {
        &trimmed[idx + ";base64,".len()..]
    } else if let Some(rest) = trimmed.strip_prefix("data:image/png,") {
        rest
    } else {
        trimmed
    };

    // Strip any embedded ASCII whitespace/newlines cleanly if present
    let cleaned: std::borrow::Cow<'_, [u8]> = if raw_b64
        .bytes()
        .any(|b| matches!(b, b'\n' | b'\r' | b' ' | b'\t'))
    {
        std::borrow::Cow::Owned(
            raw_b64
                .bytes()
                .filter(|b| !matches!(b, b'\n' | b'\r' | b' ' | b'\t'))
                .collect(),
        )
    } else {
        std::borrow::Cow::Borrowed(raw_b64.as_bytes())
    };

    if cleaned.is_empty() {
        return Err("Empty base64 payload after stripping header/whitespace".to_string());
    }

    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(cleaned.as_ref())
        .or_else(|_| {
            let unpadded = trim_ascii_equals(cleaned.as_ref());
            base64::engine::general_purpose::STANDARD_NO_PAD.decode(unpadded)
        })
        .map_err(|e| format!("Invalid base64 encoding: {e}"))?;

    let dyn_img = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
        .map_err(|e| format!("Invalid PNG image data: {e}"))?;

    let rgba = dyn_img.to_rgba8();
    let (width, height) = rgba.dimensions();
    if width == 0 || height == 0 {
        return Err("Decoded PNG has zero width or height".to_string());
    }
    if width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(format!(
            "PNG dimensions {width}x{height} exceed maximum {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}"
        ));
    }

    Ok(DecodedPreviewImage {
        width,
        height,
        rgba8: rgba.into_raw(),
    })
}

fn trim_ascii_equals(mut bytes: &[u8]) -> &[u8] {
    while let Some((&b'=', rest)) = bytes.split_last() {
        bytes = rest;
    }
    bytes
}

/// Caches the decoded simulation preview image by `(preset_revision, content_hash)` so PNG
/// decoding and GPU texture creation ONLY run when a new preset is loaded — NEVER every frame!
#[derive(Default)]
pub struct SimulationTextureCache {
    cached_key: Option<(u64, u64)>,
    decoded_dims: Option<(u32, u32)>,
    extracted_accent: Option<InstrumentAccent>,
    last_error: Option<String>,
    texture: Option<TextureHandle>,
    /// Pending RGBA8 buffer when decoded prior to `egui::Context` upload.
    pending_rgba: Option<DecodedPreviewImage>,
    decode_count: u64,
}

impl SimulationTextureCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of times PNG decoding has actually executed (used by tests to prove O(1) frame caching).
    pub fn decode_count(&self) -> u64 {
        self.decode_count
    }

    pub fn decoded_dimensions(&self) -> Option<(u32, u32)> {
        self.decoded_dims
    }

    /// Harmonized neon accent extracted ONCE from the preset's 3D render PNG (or `None` if grayscale/missing).
    pub fn extracted_accent(&self) -> Option<InstrumentAccent> {
        self.extracted_accent
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Updates the decoded image state if `(preset_revision, hash)` changed.
    /// Does not require an OpenGL context, making cache invalidation directly unit-testable.
    pub fn sync_preset(&mut self, preset_revision: u64, preview_png_base64: Option<&str>) {
        let b64_nonempty = preview_png_base64.map(str::trim).filter(|s| !s.is_empty());
        let b64_hash = hash_b64_payload(b64_nonempty);
        let key = (preset_revision, b64_hash);
        if self.cached_key == Some(key) {
            return;
        }
        // If only physics parameters changed (revision bumped) while the embedded PNG is identical,
        // keep the already-decoded GPU texture & extracted accent without re-decoding PNG bytes!
        if b64_hash != 0
            && self.cached_key.map(|(_, prev_h)| prev_h) == Some(b64_hash)
            && self.decoded_dims.is_some()
        {
            self.cached_key = Some(key);
            return;
        }

        self.cached_key = Some(key);
        self.texture = None;
        self.pending_rgba = None;
        self.decoded_dims = None;
        self.extracted_accent = None;
        self.last_error = None;

        if let Some(b64) = b64_nonempty {
            self.decode_count += 1;
            match decode_preview_png_base64(b64) {
                Ok(img) => {
                    self.decoded_dims = Some((img.width, img.height));
                    self.extracted_accent =
                        extract_neon_accent_from_rgba(&img.rgba8, img.width, img.height);
                    self.pending_rgba = Some(img);
                }
                Err(err) => {
                    self.last_error = Some(err);
                }
            }
        }
    }

    /// Decodes a raw JPEG/PNG byte slice into `DecodedPreviewImage`.
    fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedPreviewImage, String> {
        let dyn_img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode embedded preset artwork: {e}"))?;
        let rgba = dyn_img.to_rgba8();
        let (width, height) = rgba.dimensions();
        Ok(DecodedPreviewImage {
            width,
            height,
            rgba8: rgba.into_raw(),
        })
    }

    /// Returns the embedded Nano Banana bespoke 16:9 studio artwork JPEG bytes for a built-in preset.
    fn embedded_preset_artwork_bytes(preset_name: &str) -> Option<&'static [u8]> {
        let low = preset_name.to_ascii_lowercase();
        if low.contains("ethereal") || (low.contains("cello") && low.contains("bowl")) {
            Some(include_bytes!("../../assets/presets/20_ethereal_cello_bowl_lyre.jpg"))
        } else if low.contains("leviathan") || low.contains("contrabass") {
            Some(include_bytes!("../../assets/presets/21_glass_leviathan_contrabass.jpg"))
        } else if low.contains("clarinet") {
            Some(include_bytes!("../../assets/presets/01_grenadilla_clarinet.jpg"))
        } else if low.contains("cornet") || low.contains("trumpet") || low.contains("brass") {
            Some(include_bytes!("../../assets/presets/02_spun_brass_cornet.jpg"))
        } else if low.contains("flute") {
            Some(include_bytes!("../../assets/presets/03_silver_concert_flute.jpg"))
        } else if low.contains("cello") || low.contains("violoncello") {
            Some(include_bytes!("../../assets/presets/04_cremonese_bowed_cello.jpg"))
        } else if low.contains("marimba") {
            Some(include_bytes!("../../assets/presets/05_rosewood_marimba.jpg"))
        } else if low.contains("carillon") || low.contains("glockenspiel") {
            Some(include_bytes!("../../assets/presets/06_steel_carillon.jpg"))
        } else if low.contains("lyre") || low.contains("harp") {
            Some(include_bytes!("../../assets/presets/07_soundbox_bronze_lyre.jpg"))
        } else if low.contains("whoopee") || low.contains("flatulophone") {
            Some(include_bytes!("../../assets/presets/08_whoopee_flatulophone.jpg"))
        } else if low.contains("singing bowl") || low.contains("crystal") {
            Some(include_bytes!("../../assets/presets/09_crystal_singing_bowl.jpg"))
        } else if low.contains("piano") {
            Some(include_bytes!("../../assets/presets/10_concert_grand_piano.jpg"))
        } else if low.contains("guitar") {
            Some(include_bytes!("../../assets/presets/11_concert_classical_guitar.jpg"))
        } else if low.contains("ocarina") {
            Some(include_bytes!("../../assets/presets/12_ceramic_ocarina.jpg"))
        } else if low.contains("vibraphone") {
            Some(include_bytes!("../../assets/presets/13_vibraphone_resonators.jpg"))
        } else if low.contains("tuning fork") {
            Some(include_bytes!("../../assets/presets/14_steel_tuning_fork.jpg"))
        } else if low.contains("hi-hat") || low.contains("hihat") {
            Some(include_bytes!("../../assets/presets/18_b20_closed_hihat.jpg"))
        } else if low.contains("cymbal") || low.contains("crash") {
            Some(include_bytes!("../../assets/presets/15_b20_crash_cymbal.jpg"))
        } else if low.contains("snare") {
            Some(include_bytes!("../../assets/presets/16_maple_concert_snare.jpg"))
        } else if low.contains("timpani") {
            Some(include_bytes!("../../assets/presets/17_copper_kettle_timpani.jpg"))
        } else if low.contains("mark tree") || low.contains("chime") {
            Some(include_bytes!("../../assets/presets/19_mark_tree_bar_chimes.jpg"))
        } else {
            None
        }
    }

    /// Uploads bespoke Nano Banana preset artwork (preferred for built-in presets) or falls back
    /// to the embedded `preview_png_base64` for custom user `.meshvst` files.
    pub fn get_or_upload_preset_artwork(
        &mut self,
        ctx: &Context,
        preset_revision: u64,
        preset_name: &str,
        preview_png_base64: Option<&str>,
    ) -> Option<(&TextureHandle, (u32, u32))> {
        if let Some(art_bytes) = Self::embedded_preset_artwork_bytes(preset_name) {
            let mut hasher = DefaultHasher::new();
            preset_name.hash(&mut hasher);
            art_bytes.len().hash(&mut hasher);
            let art_hash = hasher.finish() | 1;
            let key = (preset_revision, art_hash);
            if self.cached_key != Some(key) {
                let same_art = self.cached_key.map(|(_, h)| h) == Some(art_hash)
                    && self.decoded_dims.is_some();
                self.cached_key = Some(key);
                if !same_art {
                    self.texture = None;
                    self.pending_rgba = None;
                    self.decoded_dims = None;
                    self.extracted_accent = None;
                    self.last_error = None;
                    self.decode_count += 1;
                    match Self::decode_image_bytes(art_bytes) {
                        Ok(img) => {
                            self.decoded_dims = Some((img.width, img.height));
                            self.extracted_accent =
                                extract_neon_accent_from_rgba(&img.rgba8, img.width, img.height);
                            self.pending_rgba = Some(img);
                        }
                        Err(err) => {
                            self.last_error = Some(err);
                        }
                    }
                }
            }
            if let Some(img) = self.pending_rgba.take() {
                let color_image = ColorImage::from_rgba_unmultiplied(
                    [img.width as usize, img.height as usize],
                    &img.rgba8,
                );
                let handle = ctx.load_texture(
                    format!("mesh_preset_art_r{preset_revision}"),
                    color_image,
                    TextureOptions::LINEAR,
                );
                self.texture = Some(handle);
            }
            return match (&self.texture, self.decoded_dims) {
                (Some(tex), Some(dims)) => Some((tex, dims)),
                _ => None,
            };
        }
        self.get_or_upload_texture(ctx, preset_revision, preview_png_base64)
    }

    /// Ensures the GPU `egui::TextureHandle` is uploaded once per preset change and returns it.
    pub fn get_or_upload_texture(
        &mut self,
        ctx: &Context,
        preset_revision: u64,
        preview_png_base64: Option<&str>,
    ) -> Option<(&TextureHandle, (u32, u32))> {
        self.sync_preset(preset_revision, preview_png_base64);

        if let Some(img) = self.pending_rgba.take() {
            let color_image = ColorImage::from_rgba_unmultiplied(
                [img.width as usize, img.height as usize],
                &img.rgba8,
            );
            let handle = ctx.load_texture(
                format!("mesh_sim_preview_r{preset_revision}"),
                color_image,
                TextureOptions::LINEAR,
            );
            self.texture = Some(handle);
        }

        match (&self.texture, self.decoded_dims) {
            (Some(tex), Some(dims)) => Some((tex, dims)),
            _ => None,
        }
    }
}

/// Full-bleed editorial Hero Instrument Stage for the front PLAY faceplate.
/// Renders bespoke Nano Banana preset artwork (or 3D render fallback) edge-to-edge with
/// aspect-fill cropping, a smooth dark bottom gradient scrim, and crisp editorial typography
/// (no waveform clutter, no inner box borders).
#[allow(clippy::too_many_arguments)]
pub fn show_hero_instrument_stage(
    ui: &mut Ui,
    ctx: &Context,
    cache: &mut SimulationTextureCache,
    preset_revision: u64,
    preview_png_base64: Option<&str>,
    telemetry: &ViewportTelemetry<'_>,
    accent: InstrumentAccent,
    _glow_tex: Option<egui::TextureId>,
    _neon_frame_tex: Option<egui::TextureId>,
    live_energy: f32,
    _active_voices: u32,
    _time_sec: f64,
    stage_height: f32,
) {
    let stage_w = ui.available_width().max(260.0);
    let stage_h = stage_height.max(180.0);
    let (stage_rect, _) = ui.allocate_exact_size(Vec2::new(stage_w, stage_h), Sense::hover());

    let uploaded = cache
        .get_or_upload_preset_artwork(ctx, preset_revision, telemetry.preset_name, preview_png_base64)
        .map(|(tex, dims)| (tex.id(), dims));

    if !ui.is_rect_visible(stage_rect) {
        return;
    }

    let painter = ui.painter_at(stage_rect);
    let cr = CornerRadius::same(8);
    let e = live_energy.clamp(0.0, 1.0);

    // Deep obsidian base fill
    painter.rect_filled(stage_rect, cr, Color32::from_rgb(13, 15, 19));

    if let Some((tex_id, (img_w, img_h))) = uploaded {
        // Aspect-fill (cover) UV crop so artwork fills 100% edge-to-edge with zero letterboxing
        let img_aspect = (img_w as f32) / (img_h.max(1) as f32);
        let box_aspect = stage_rect.width() / stage_rect.height().max(1.0);
        let uv = if img_aspect > box_aspect {
            let keep = (box_aspect / img_aspect).clamp(0.1, 1.0);
            let pad = 0.5 * (1.0 - keep);
            Rect::from_min_max(Pos2::new(pad, 0.0), Pos2::new(1.0 - pad, 1.0))
        } else {
            let keep = (img_aspect / box_aspect).clamp(0.1, 1.0);
            let pad = 0.5 * (1.0 - keep);
            Rect::from_min_max(Pos2::new(0.0, pad), Pos2::new(1.0, 1.0 - pad))
        };

        let tint = Color32::from_rgb(
            (238.0 + 17.0 * e).min(255.0) as u8,
            (238.0 + 17.0 * e).min(255.0) as u8,
            (242.0 + 13.0 * e).min(255.0) as u8,
        );
        let img_shape = egui::epaint::RectShape::filled(stage_rect, cr, tint)
            .with_texture(tex_id, uv);
        painter.add(egui::Shape::Rect(img_shape));
    } else {
        draw_procedural_schematic(&painter, stage_rect.shrink(14.0), &telemetry.schematic);
    }

    // Smooth vertical gradient scrim over bottom 52% of hero for crisp editorial legibility
    let scrim_top = stage_rect.top() + stage_rect.height() * 0.48;
    let mut mesh = egui::Mesh::default();
    let c_top = Color32::from_rgba_unmultiplied(13, 15, 19, 0);
    let c_mid = Color32::from_rgba_unmultiplied(13, 15, 19, 145);
    let c_bot = Color32::from_rgba_unmultiplied(13, 15, 19, 238);
    let y_mid = scrim_top + (stage_rect.bottom() - scrim_top) * 0.45;
    let add_band = |mesh: &mut egui::Mesh, y0: f32, y1: f32, c0: Color32, c1: Color32| {
        let base = mesh.vertices.len() as u32;
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(stage_rect.left(), y0),
            uv: Pos2::ZERO,
            color: c0,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(stage_rect.right(), y0),
            uv: Pos2::ZERO,
            color: c0,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(stage_rect.right(), y1),
            uv: Pos2::ZERO,
            color: c1,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(stage_rect.left(), y1),
            uv: Pos2::ZERO,
            color: c1,
        });
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    add_band(&mut mesh, scrim_top, y_mid, c_top, c_mid);
    add_band(&mut mesh, y_mid, stage_rect.bottom(), c_mid, c_bot);
    painter.add(egui::Shape::mesh(mesh));

    // Clean editorial title + subtitle at bottom-left
    let title_pos = Pos2::new(stage_rect.left() + 16.0, stage_rect.bottom() - 32.0);
    painter.text(
        title_pos,
        Align2::LEFT_CENTER,
        telemetry.preset_name,
        FontId::new(17.5, FontFamily::Proportional),
        Color32::from_rgb(245, 246, 250),
    );
    let sub = format!("{}  ·  {}", telemetry.category, telemetry.badge_pitch);
    painter.text(
        Pos2::new(stage_rect.left() + 16.0, stage_rect.bottom() - 14.0),
        Align2::LEFT_CENTER,
        sub,
        FontId::new(11.0, FontFamily::Proportional),
        Color32::from_rgb(165, 172, 186),
    );

    // Subtle translucent 3D-IR pill badge at bottom-right when present
    if telemetry.badge_body_ir.is_some() {
        let ir_galley = painter.layout_no_wrap(
            "3D BODY IR".to_string(),
            FontId::new(9.5, FontFamily::Monospace),
            Color32::from_rgb(212, 220, 232),
        );
        let pill_w = ir_galley.size().x + 24.0;
        let pill_h = 20.0;
        let pill_rect = Rect::from_min_size(
            Pos2::new(stage_rect.right() - pill_w - 12.0, stage_rect.bottom() - pill_h - 10.0),
            Vec2::new(pill_w, pill_h),
        );
        painter.rect_filled(
            pill_rect,
            CornerRadius::same(10),
            Color32::from_rgba_unmultiplied(13, 15, 19, 195),
        );
        painter.rect_stroke(
            pill_rect,
            CornerRadius::same(10),
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 28)),
            StrokeKind::Inside,
        );
        painter.circle_filled(
            Pos2::new(pill_rect.left() + 9.0, pill_rect.center().y),
            3.0,
            ACCENT_EMERALD,
        );
        painter.galley(
            Pos2::new(pill_rect.left() + 16.0, pill_rect.center().y - ir_galley.size().y * 0.5),
            ir_galley,
            Color32::from_rgb(212, 220, 232),
        );
    }

    // Crisp 1px hairline border (replaces heavy neon tube)
    painter.rect_stroke(
        stage_rect,
        cr,
        Stroke::new(
            1.0_f32,
            if e > 0.05 {
                with_alpha(accent.primary, (45.0 + 75.0 * e) as u8)
            } else {
                Color32::from_rgba_unmultiplied(255, 255, 255, 20)
            },
        ),
        StrokeKind::Inside,
    );
}

/// Renders the Mesh 3D Simulation Viewport Card (cached PNG render + CAD grid + telemetry badges).
pub fn show_simulation_viewport_card(
    ui: &mut Ui,
    ctx: &Context,
    cache: &mut SimulationTextureCache,
    preset_revision: u64,
    preview_png_base64: Option<&str>,
    telemetry: &ViewportTelemetry<'_>,
    available_height: f32,
) {
    studio_card().show(ui, |ui| {
        ui.set_min_height((available_height - 20.0).max(260.0));

        // Card header row
        ui.horizontal(|ui| {
            let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
            ui.painter()
                .circle_filled(dot_rect.center(), 3.2, ACCENT_CYAN);
            ui.label(
                RichText::new("MESH 3D SIMULATION VIEWPORT")
                    .font(FontId::new(11.0, FontFamily::Proportional))
                    .strong()
                    .color(TEXT_SECONDARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(telemetry.category.to_uppercase())
                        .font(FontId::new(10.0, FontFamily::Monospace))
                        .strong()
                        .color(ACCENT_CYAN),
                );
            });
        });

        ui.add_space(4.0);

        // Reserve space at bottom for description + telemetry badges (2 rows when body_ir pill is present)
        let reserved_footer_h = if telemetry.badge_body_ir.is_some() {
            96.0
        } else {
            88.0
        };
        let viewport_h = (ui.available_height() - reserved_footer_h).max(170.0);
        let viewport_w = ui.available_width().max(220.0);
        let (viewport_rect, _) =
            ui.allocate_exact_size(Vec2::new(viewport_w, viewport_h), Sense::hover());

        // Upload/fetch cached GPU texture (O(1) on subsequent frames!)
        let uploaded = cache
            .get_or_upload_texture(ctx, preset_revision, preview_png_base64)
            .map(|(tex, dims)| (tex.id(), dims));
        let decode_err = cache.last_error().map(str::to_owned);

        if ui.is_rect_visible(viewport_rect) {
            let painter = ui.painter_at(viewport_rect);

            // Dark CAD blueprint canvas + subtle grid
            painter.rect_filled(viewport_rect, CornerRadius::same(7), BG_CARD_INNER);
            draw_cad_grid(&painter, viewport_rect);

            if let Some((tex_id, (img_w, img_h))) = uploaded {
                let pad = 8.0;
                let inner = viewport_rect.shrink(pad);
                let img_aspect = (img_w as f32) / (img_h.max(1) as f32);
                let box_aspect = inner.width() / inner.height().max(1.0);

                let fitted_size = if img_aspect > box_aspect {
                    let w = inner.width();
                    Vec2::new(w, (w / img_aspect).max(1.0))
                } else {
                    let h = inner.height();
                    Vec2::new((h * img_aspect).max(1.0), h)
                };
                let img_rect = Rect::from_center_size(inner.center(), fitted_size);

                // Subtle frame around the aspect-preserved simulation snapshot
                painter.rect_filled(
                    img_rect.expand(2.0),
                    CornerRadius::same(5),
                    Color32::from_rgba_unmultiplied(8, 12, 20, 210),
                );
                painter.image(
                    tex_id,
                    img_rect,
                    Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                painter.rect_stroke(
                    img_rect,
                    CornerRadius::same(4),
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 95)),
                    StrokeKind::Outside,
                );

                // Top-left preset title overlay pill
                draw_viewport_overlay_pill(
                    &painter,
                    Pos2::new(viewport_rect.left() + 10.0, viewport_rect.top() + 10.0),
                    telemetry.preset_name,
                    TEXT_PRIMARY,
                );

                // Subtle top-right 3D Vibro-IR pill when present
                if let Some(ir_pill) = telemetry.badge_body_ir {
                    draw_viewport_top_right_pill(
                        &painter,
                        Pos2::new(viewport_rect.right() - 10.0, viewport_rect.top() + 10.0),
                        ir_pill,
                        ACCENT_EMERALD,
                    );
                }

                // Bottom-right PNG resolution tag
                let res_tag = format!("{img_w}×{img_h} SIM PNG");
                draw_viewport_corner_tag(
                    &painter,
                    Pos2::new(viewport_rect.right() - 10.0, viewport_rect.bottom() - 10.0),
                    &res_tag,
                    ACCENT_EMERALD,
                );
            } else {
                // Clean procedural CAD cross-section fallback schematic
                draw_procedural_schematic(&painter, viewport_rect, &telemetry.schematic);

                draw_viewport_overlay_pill(
                    &painter,
                    Pos2::new(viewport_rect.left() + 10.0, viewport_rect.top() + 10.0),
                    telemetry.preset_name,
                    TEXT_PRIMARY,
                );

                if let Some(ir_pill) = telemetry.badge_body_ir {
                    draw_viewport_top_right_pill(
                        &painter,
                        Pos2::new(viewport_rect.right() - 10.0, viewport_rect.top() + 10.0),
                        ir_pill,
                        ACCENT_EMERALD,
                    );
                }

                let tag = if decode_err.is_some() {
                    "SCHEMATIC (INVALID PNG)"
                } else {
                    "PROCEDURAL CAD SCHEMATIC"
                };
                draw_viewport_corner_tag(
                    &painter,
                    Pos2::new(viewport_rect.right() - 10.0, viewport_rect.bottom() - 10.0),
                    tag,
                    ACCENT_AMBER,
                );
            }

            painter.rect_stroke(
                viewport_rect,
                CornerRadius::same(7),
                Stroke::new(1.0_f32, BORDER_SUBTLE),
                StrokeKind::Inside,
            );
        }

        ui.add_space(6.0);

        // Concise preset description
        if !telemetry.description.is_empty() {
            ui.add(
                egui::Label::new(
                    RichText::new(telemetry.description)
                        .font(FontId::new(11.0, FontFamily::Proportional))
                        .color(TEXT_SECONDARY),
                )
                .truncate(),
            );
        }

        ui.add_space(4.0);

        // Physical instrument telemetry badges
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
            telemetry_badge(ui, "TYPE", telemetry.badge_instrument, ACCENT_CYAN);
            telemetry_badge(ui, "REGIME", telemetry.badge_regime, ACCENT_AMBER);
            telemetry_badge(ui, "PITCH", telemetry.badge_pitch, ACCENT_EMERALD);
            telemetry_badge(ui, "PHYSICS", telemetry.badge_geometry, ACCENT_VIOLET);
            if let Some(ir_pill) = telemetry.badge_body_ir {
                telemetry_badge(ui, "FIR", ir_pill, ACCENT_EMERALD);
            }
        });
    });
}

fn draw_cad_grid(painter: &egui::Painter, rect: Rect) {
    let step = 24.0;
    let grid_stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(30, 42, 64, 90));
    let mut x = rect.left() + step;
    while x < rect.right() {
        painter.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            grid_stroke,
        );
        x += step;
    }
    let mut y = rect.top() + step;
    while y < rect.bottom() {
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            grid_stroke,
        );
        y += step;
    }
}

fn draw_viewport_overlay_pill(
    painter: &egui::Painter,
    top_left: Pos2,
    text: &str,
    text_color: Color32,
) {
    let galley = painter.layout_no_wrap(
        text.to_string(),
        FontId::new(11.5, FontFamily::Proportional),
        text_color,
    );
    let bg_rect = Rect::from_min_size(top_left, galley.size() + Vec2::new(14.0, 8.0));
    painter.rect_filled(
        bg_rect,
        CornerRadius::same(5),
        Color32::from_rgba_unmultiplied(10, 15, 25, 210),
    );
    painter.rect_stroke(
        bg_rect,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, BORDER_SUBTLE),
        StrokeKind::Inside,
    );
    painter.galley(top_left + Vec2::new(7.0, 4.0), galley, text_color);
}

fn draw_viewport_top_right_pill(
    painter: &egui::Painter,
    top_right: Pos2,
    text: &str,
    accent: Color32,
) {
    let galley = painter.layout_no_wrap(
        text.to_string(),
        FontId::new(9.5, FontFamily::Monospace),
        accent,
    );
    let size = galley.size() + Vec2::new(12.0, 6.0);
    let bg_rect = Rect::from_min_size(Pos2::new(top_right.x - size.x, top_right.y), size);
    painter.rect_filled(
        bg_rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(10, 22, 26, 220),
    );
    painter.rect_stroke(
        bg_rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(16, 185, 129, 130)),
        StrokeKind::Inside,
    );
    painter.galley(bg_rect.min + Vec2::new(6.0, 3.0), galley, accent);
}

fn draw_viewport_corner_tag(
    painter: &egui::Painter,
    bottom_right: Pos2,
    text: &str,
    accent: Color32,
) {
    let galley = painter.layout_no_wrap(
        text.to_string(),
        FontId::new(9.5, FontFamily::Monospace),
        accent,
    );
    let size = galley.size() + Vec2::new(12.0, 6.0);
    let bg_rect = Rect::from_min_size(bottom_right - size, size);
    painter.rect_filled(
        bg_rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(10, 15, 25, 215),
    );
    painter.rect_stroke(
        bg_rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, BORDER_SUBTLE),
        StrokeKind::Inside,
    );
    painter.galley(bg_rect.min + Vec2::new(6.0, 3.0), galley, accent);
}

pub fn draw_procedural_schematic(
    painter: &egui::Painter,
    rect: Rect,
    schematic: &SchematicKind<'_>,
) {
    let inner = rect.shrink2(Vec2::new(30.0, 36.0));
    let cy = inner.center().y;
    // Axis centerline
    painter.line_segment(
        [Pos2::new(inner.left(), cy), Pos2::new(inner.right(), cy)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(94, 110, 133, 95)),
    );

    match schematic {
        SchematicKind::WindBore {
            profile_radii_m,
            mouth_radius_m,
            bell_radius_m,
            is_flared,
            tonehole_fractions,
        } => {
            let n = 40usize;
            let max_r = profile_radii_m
                .iter()
                .copied()
                .fold(mouth_radius_m.max(*bell_radius_m).max(0.008), f32::max);
            let half_h = (inner.height() * 0.38).max(20.0);

            let mut upper = Vec::with_capacity(n);
            let mut lower = Vec::with_capacity(n);
            let mut wave = Vec::with_capacity(n);

            for i in 0..n {
                let t = i as f32 / (n - 1) as f32;
                let x = egui::lerp(inner.left()..=inner.right(), t);
                let r_m = if !profile_radii_m.is_empty() {
                    let idx_f = t * (profile_radii_m.len() - 1) as f32;
                    let i0 = (idx_f.floor() as usize).min(profile_radii_m.len() - 1);
                    let i1 = (i0 + 1).min(profile_radii_m.len() - 1);
                    let frac = idx_f - i0 as f32;
                    profile_radii_m[i0] * (1.0 - frac) + profile_radii_m[i1] * frac
                } else if *is_flared {
                    mouth_radius_m + (bell_radius_m - mouth_radius_m) * t.powf(3.2)
                } else {
                    mouth_radius_m + (bell_radius_m - mouth_radius_m) * t
                };
                let r_px = ((r_m / max_r).clamp(0.08, 1.0)) * half_h;
                upper.push(Pos2::new(x, cy - r_px));
                lower.push(Pos2::new(x, cy + r_px));

                let standing = (t * std::f32::consts::PI * 1.5).cos() * (r_px * 0.55);
                wave.push(Pos2::new(x, cy - standing));
            }

            painter.add(egui::Shape::line(
                wave,
                Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 150)),
            ));
            painter.add(egui::Shape::line(upper, Stroke::new(2.4_f32, ACCENT_AMBER)));
            painter.add(egui::Shape::line(lower, Stroke::new(2.4_f32, ACCENT_AMBER)));

            for &th in *tonehole_fractions {
                let x = egui::lerp(inner.left()..=inner.right(), th.clamp(0.05, 0.95));
                painter.circle_stroke(
                    Pos2::new(x, cy - half_h * 0.45),
                    4.0,
                    Stroke::new(1.4_f32, ACCENT_CYAN),
                );
            }
        }
        SchematicKind::BowedString {
            bow_beta,
            helmholtz_hz,
            bridge_hill_hz,
            regime_label,
        } => {
            let half_h = (inner.height() * 0.42).max(26.0);
            let x_nut = inner.left() + 12.0;
            let corpus_left = inner.left() + inner.width() * 0.25;
            let corpus_right = inner.right() - 14.0;
            let x_bridge = egui::lerp(corpus_left..=corpus_right, 0.60);
            let x_tail = corpus_right - 10.0;

            // 1. Figure-8 Cremonese cello soundbox outline + inner purfling air-chamber
            let n = 56usize;
            let mut outer_top = Vec::with_capacity(n);
            let mut outer_bot = Vec::with_capacity(n);
            let mut cav_top = Vec::with_capacity(n);
            let mut cav_bot = Vec::with_capacity(n);

            for i in 0..n {
                let t = i as f32 / (n - 1) as f32;
                let x = egui::lerp(corpus_left..=corpus_right, t);
                let env_end = (t * std::f32::consts::PI).sin().max(0.0).powf(0.42);
                let upper_bout = 0.72 * (-((t - 0.22) / 0.21).powi(2)).exp();
                let lower_bout = 0.94 * (-((t - 0.79) / 0.23).powi(2)).exp();
                let c_waist_cut = 0.42 * (-((t - 0.50) / 0.13).powi(2)).exp();
                let bout_y =
                    half_h * env_end * (0.40 + upper_bout + lower_bout - c_waist_cut).clamp(0.16, 1.0);

                outer_top.push(Pos2::new(x, cy - bout_y));
                outer_bot.push(Pos2::new(x, cy + bout_y));
                cav_top.push(Pos2::new(x, cy - bout_y * 0.86));
                cav_bot.push(Pos2::new(x, cy + bout_y * 0.86));
            }

            let purfling_col = Color32::from_rgba_unmultiplied(245, 158, 11, 85);
            painter.add(egui::Shape::line(cav_top, Stroke::new(1.0_f32, purfling_col)));
            painter.add(egui::Shape::line(cav_bot, Stroke::new(1.0_f32, purfling_col)));
            painter.add(egui::Shape::line(
                outer_top,
                Stroke::new(2.3_f32, ACCENT_AMBER),
            ));
            painter.add(egui::Shape::line(
                outer_bot,
                Stroke::new(2.3_f32, ACCENT_AMBER),
            ));

            // 2. Twin carved f-holes flanking C-bout waist & bridge
            let f_x0 = egui::lerp(corpus_left..=corpus_right, 0.48);
            let f_x1 = egui::lerp(corpus_left..=corpus_right, 0.66);
            for sign in [-1.0_f32, 1.0_f32] {
                let fy_mid = cy + sign * (half_h * 0.34);
                let mut f_pts = Vec::with_capacity(16);
                for k in 0..16 {
                    let u = k as f32 / 15.0;
                    let fx = egui::lerp(f_x0..=f_x1, u);
                    let s_curve = ((u - 0.5) * std::f32::consts::PI * 1.6).sin() * 4.2 * sign;
                    f_pts.push(Pos2::new(fx, fy_mid + s_curve));
                }
                painter.add(egui::Shape::line(
                    f_pts.clone(),
                    Stroke::new(1.8_f32, ACCENT_VIOLET),
                ));
                if let (Some(&p0), Some(&p1)) = (f_pts.first(), f_pts.last()) {
                    painter.circle_filled(p0, 2.2, ACCENT_VIOLET);
                    painter.circle_filled(p1, 2.2, ACCENT_VIOLET);
                }
            }

            // 3. Neck/fingerboard, ebony nut, standing maple bridge, soundpost, & tailpiece
            painter.line_segment(
                [Pos2::new(x_nut, cy - 9.0), Pos2::new(x_nut, cy + 9.0)],
                Stroke::new(2.6_f32, TEXT_PRIMARY),
            );
            let bridge_half = half_h * 0.25;
            painter.line_segment(
                [
                    Pos2::new(x_bridge, cy - bridge_half),
                    Pos2::new(x_bridge, cy + bridge_half),
                ],
                Stroke::new(2.8_f32, ACCENT_AMBER),
            );
            // Spruce soundpost behind treble bridge foot
            painter.circle_filled(
                Pos2::new(x_bridge + 6.5, cy + bridge_half * 0.62),
                2.8,
                ACCENT_EMERALD,
            );

            // 4. Four concert cello strings (nut -> bridge -> tailpiece)
            for idx in 0..4 {
                let frac = (idx as f32 / 3.0) - 0.5;
                let y_nut = cy + frac * 11.0;
                let y_br = cy + frac * (bridge_half * 1.55);
                let y_tl = cy + frac * 7.0;
                let str_col = Color32::from_rgba_unmultiplied(186, 198, 216, 155);
                painter.line_segment(
                    [Pos2::new(x_nut, y_nut), Pos2::new(x_bridge, y_br)],
                    Stroke::new(1.0_f32, str_col),
                );
                painter.line_segment(
                    [Pos2::new(x_bridge, y_br), Pos2::new(x_tail, y_tl)],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(180, 72, 82, 165)),
                );
            }

            // 5. Active Helmholtz stick-slip sawtooth envelope between nut and bridge
            let beta = bow_beta.clamp(0.05, 0.35);
            let x_bow = egui::lerp(x_bridge..=x_nut, beta);
            let wave_steps = 40usize;
            let mut kink_pts = Vec::with_capacity(wave_steps);
            for i in 0..wave_steps {
                let u = i as f32 / (wave_steps - 1) as f32;
                let x = egui::lerp(x_nut..=x_bridge, u);
                let kink_u = 1.0 - beta;
                let env = if u <= kink_u {
                    u / kink_u.max(0.05)
                } else {
                    (1.0 - u) / (1.0 - kink_u).max(0.05)
                };
                kink_pts.push(Pos2::new(x, cy - env * 13.5));
            }
            painter.add(egui::Shape::line(
                kink_pts,
                Stroke::new(1.6_f32, ACCENT_CYAN),
            ));

            // 6. Horsehair bow ribbon + Pernambuco stick crossing C-bout waist at β
            let bow_top = cy - half_h * 0.90;
            let bow_bot = cy + half_h * 0.90;
            painter.line_segment(
                [Pos2::new(x_bow, bow_top), Pos2::new(x_bow, bow_bot)],
                Stroke::new(2.2_f32, ACCENT_EMERALD),
            );
            painter.line_segment(
                [
                    Pos2::new(x_bow - 4.0, bow_top + 3.0),
                    Pos2::new(x_bow - 4.0, bow_bot - 3.0),
                ],
                Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(245, 158, 11, 160)),
            );

            let fh_txt = helmholtz_hz
                .map(|f| format!(" · f_H={f:.0}Hz"))
                .unwrap_or_default();
            let fbh_txt = bridge_hill_hz
                .filter(|&f| f > 100.0)
                .map(|f| format!(" · f_BH={f:.0}Hz"))
                .unwrap_or_default();
            painter.text(
                Pos2::new(inner.center().x, inner.bottom() - 2.0),
                Align2::CENTER_BOTTOM,
                format!("4/4 Bowed Corpus · {regime_label} (β={beta:.3}){fh_txt}{fbh_txt}"),
                FontId::new(9.5, FontFamily::Monospace),
                TEXT_MUTED,
            );
        }
        SchematicKind::ModalPercussion {
            is_arched,
            is_plate,
            mode_count,
        } => {
            let bar_w = inner.width() * 0.82;
            let x0 = inner.center().x - bar_w * 0.5;
            let x1 = inner.center().x + bar_w * 0.5;
            let thick = if *is_plate { 18.0 } else { 26.0 };

            // Draw bar/plate profile (with undercut arch if arched marimba bar)
            let steps = 40usize;
            let mut top_pts = Vec::with_capacity(steps);
            let mut bot_pts = Vec::with_capacity(steps);
            let mut mode_pts = Vec::with_capacity(steps);

            for i in 0..steps {
                let t = i as f32 / (steps - 1) as f32;
                let x = egui::lerp(x0..=x1, t);
                let arch = if *is_arched && (0.18..=0.82).contains(&t) {
                    let u = (t - 0.5) / 0.32;
                    (1.0 - u * u).max(0.0) * (thick * 0.58)
                } else {
                    0.0
                };
                top_pts.push(Pos2::new(x, cy - thick * 0.5));
                bot_pts.push(Pos2::new(x, cy + thick * 0.5 - arch));

                // Free-free 1st flexural mode shape overlay
                let xi = t * 2.0 - 1.0;
                let m1 = (xi * 2.365).cos() - 0.132 * (xi * 2.365).cosh();
                mode_pts.push(Pos2::new(x, cy - 34.0 - m1 * 12.0));
            }
            painter.add(egui::Shape::line(top_pts, Stroke::new(2.4_f32, ACCENT_AMBER)));
            painter.add(egui::Shape::line(bot_pts, Stroke::new(2.4_f32, ACCENT_AMBER)));
            painter.add(egui::Shape::line(mode_pts, Stroke::new(1.6_f32, ACCENT_CYAN)));

            // Nodal support pins at 0.224 L and 0.776 L
            for nodal in [0.224f32, 0.776f32] {
                let nx = egui::lerp(x0..=x1, nodal);
                painter.circle_filled(Pos2::new(nx, cy + thick * 0.5 + 6.0), 3.5, ACCENT_EMERALD);
            }

            painter.text(
                Pos2::new(inner.center().x, inner.bottom() - 4.0),
                Align2::CENTER_BOTTOM,
                format!("{mode_count} coupled Rayleigh-Ritz / Euler modes"),
                FontId::new(10.0, FontFamily::Monospace),
                TEXT_MUTED,
            );
        }
        SchematicKind::PluckedString {
            has_soundbox,
            inharmonicity_b,
        } => {
            let x0 = inner.left() + 12.0;
            let x1 = inner.right() - 12.0;
            if *has_soundbox {
                let box_rect = Rect::from_center_size(
                    Pos2::new(inner.center().x + 28.0, cy + 16.0),
                    Vec2::new(inner.width() * 0.48, 44.0),
                );
                painter.rect_stroke(
                    box_rect,
                    CornerRadius::same(8),
                    Stroke::new(1.5_f32, ACCENT_AMBER),
                    StrokeKind::Inside,
                );
                painter.circle_stroke(
                    Pos2::new(box_rect.center().x - 18.0, cy + 16.0),
                    11.0,
                    Stroke::new(1.4_f32, ACCENT_VIOLET),
                );
            }

            // Nut & bridge terminations
            for x_end in [x0, x1] {
                painter.line_segment(
                    [Pos2::new(x_end, cy - 18.0), Pos2::new(x_end, cy + 18.0)],
                    Stroke::new(2.5_f32, TEXT_SECONDARY),
                );
            }

            // Harmonics n = 1, 2, 3
            for (n, col) in [(1, ACCENT_CYAN), (2, ACCENT_EMERALD), (3, ACCENT_AMBER)] {
                let steps = 48usize;
                let mut pts = Vec::with_capacity(steps);
                for i in 0..steps {
                    let t = i as f32 / (steps - 1) as f32;
                    let x = egui::lerp(x0..=x1, t);
                    let amp = (20.0 / n as f32) * (t * std::f32::consts::PI * n as f32).sin();
                    pts.push(Pos2::new(x, cy - amp));
                }
                painter.add(egui::Shape::line(pts, Stroke::new(1.6_f32, col)));
            }

            painter.text(
                Pos2::new(inner.center().x, inner.bottom() - 4.0),
                Align2::CENTER_BOTTOM,
                format!("Fletcher stiff-string B = {:.5}", inharmonicity_b),
                FontId::new(10.0, FontFamily::Monospace),
                TEXT_MUTED,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::png::PngEncoder;
    use image::{ExtendedColorType, ImageEncoder};

    fn make_test_png_bytes(width: u32, height: u32) -> Vec<u8> {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                rgba.push((x * 7 % 256) as u8);
                rgba.push((y * 11 % 256) as u8);
                rgba.push(180u8);
                rgba.push(255u8);
            }
        }
        let mut png_bytes = Vec::new();
        PngEncoder::new(&mut png_bytes)
            .write_image(&rgba, width, height, ExtendedColorType::Rgba8)
            .expect("encode synthetic test PNG");
        png_bytes
    }

    #[test]
    fn decodes_raw_and_data_uri_base64_png_accurately() {
        let png = make_test_png_bytes(32, 24);
        let raw_b64 = base64::engine::general_purpose::STANDARD.encode(&png);

        let decoded = decode_preview_png_base64(&raw_b64).expect("raw base64 PNG should decode");
        assert_eq!(decoded.width, 32);
        assert_eq!(decoded.height, 24);
        assert_eq!(decoded.rgba8.len(), 32 * 24 * 4);
        // Verify pixel (x=3, y=2) -> r=21, g=22, b=180, a=255
        let idx = ((2 * 32 + 3) * 4) as usize;
        assert_eq!(&decoded.rgba8[idx..idx + 4], &[21, 22, 180, 255]);

        // Also test data URI + embedded newlines/whitespace
        let wrapped = format!(
            "  data:image/png;base64,\n{}\n{}\n  ",
            &raw_b64[..40],
            &raw_b64[40..]
        );
        let decoded_uri =
            decode_preview_png_base64(&wrapped).expect("data URI base64 PNG should decode");
        assert_eq!(decoded_uri, decoded);
    }

    #[test]
    fn rejects_empty_and_corrupt_base64_cleanly() {
        assert!(decode_preview_png_base64("   ").is_err());
        assert!(decode_preview_png_base64("!!!not_base64!!!").is_err());
        let not_a_png = base64::engine::general_purpose::STANDARD.encode(b"hello world");
        assert!(decode_preview_png_base64(&not_a_png).is_err());
    }

    #[test]
    fn simulation_texture_cache_decodes_only_on_preset_change() {
        let png_a = make_test_png_bytes(16, 12);
        let b64_a = base64::engine::general_purpose::STANDARD.encode(&png_a);

        let png_b = make_test_png_bytes(20, 10);
        let b64_b = base64::engine::general_purpose::STANDARD.encode(&png_b);

        let mut cache = SimulationTextureCache::new();
        assert_eq!(cache.decode_count(), 0);

        // Simulate 60 consecutive GUI frames on revision 1: must decode ONLY ONCE!
        for _ in 0..60 {
            cache.sync_preset(1, Some(&b64_a));
        }
        assert_eq!(cache.decode_count(), 1);
        assert_eq!(cache.decoded_dimensions(), Some((16, 12)));
        assert!(cache.last_error().is_none());

        // Switching to revision 2 with a new simulation image triggers exactly 1 new decode
        cache.sync_preset(2, Some(&b64_b));
        assert_eq!(cache.decode_count(), 2);
        assert_eq!(cache.decoded_dimensions(), Some((20, 10)));

        // Preset without image clears dimensions without running PNG decoder
        cache.sync_preset(3, None);
        assert_eq!(cache.decode_count(), 2);
        assert_eq!(cache.decoded_dimensions(), None);
    }

    #[test]
    fn bowed_string_procedural_schematic_and_vibro_ir_badge_render_cleanly() {
        let ctx = Context::default();
        let mut cache = SimulationTextureCache::new();
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let tel = ViewportTelemetry {
                    preset_name: "4/4 Cremonese Cello",
                    category: "Bowed Lutherie",
                    description: "26.5L spruce/maple corpus with twin f-holes and Belgian bridge",
                    schematic: SchematicKind::BowedString {
                        bow_beta: 0.094,
                        helmholtz_hz: Some(98.0),
                        bridge_hill_hz: Some(2150.0),
                        regime_label: "Helmholtz",
                    },
                    badge_instrument: "Bowed String (3D Lutherie)",
                    badge_regime: "Luthier Gut · Helmholtz",
                    badge_pitch: "65.4 Hz (C2)",
                    badge_geometry: "f_H=98Hz · f_BH=2150Hz",
                    badge_body_ir: Some("3D Vibro-IR (4096 taps)"),
                };
                show_simulation_viewport_card(ui, ctx, &mut cache, 1, None, &tel, 360.0);
            });
        });
        assert_eq!(cache.decode_count(), 0);
    }
}
