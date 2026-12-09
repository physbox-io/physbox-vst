//! Embedded bespoke boutique hardware UI textures (`faceplate_bg.png`, `knob_cap.png`),
//! decoded and uploaded to the GPU ONCE per `egui::Context` with zero runtime file I/O.

use nih_plug_egui::egui::{ColorImage, Context, TextureHandle, TextureId, TextureOptions};

const FACEPLATE_BG_PNG: &[u8] = include_bytes!("../../assets/ui/faceplate_bg.png");
const KNOB_CAP_PNG: &[u8] = include_bytes!("../../assets/ui/knob_cap.png");
const GLOW_DISC_PNG: &[u8] = include_bytes!("../../assets/ui/glow_disc.png");
const NEON_FRAME_GLOW_PNG: &[u8] = include_bytes!("../../assets/ui/neon_frame_glow.png");

/// Lazily uploaded GPU textures for the hardware chassis, rotary knob caps, and smooth optical bloom.
#[derive(Default)]
pub struct HardwareUiAssets {
    faceplate: Option<TextureHandle>,
    knob_cap: Option<TextureHandle>,
    glow_disc: Option<TextureHandle>,
    neon_frame: Option<TextureHandle>,
    initialized: bool,
}

impl HardwareUiAssets {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ensure_loaded(&mut self, ctx: &Context) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        self.faceplate = decode_embedded_png(ctx, "physbox_hw_faceplate_bg", FACEPLATE_BG_PNG);
        self.knob_cap = decode_embedded_png(ctx, "physbox_hw_knob_cap", KNOB_CAP_PNG);
        self.glow_disc = decode_embedded_png(ctx, "physbox_hw_glow_disc", GLOW_DISC_PNG);
        self.neon_frame = decode_embedded_png(ctx, "physbox_hw_neon_frame", NEON_FRAME_GLOW_PNG);
    }

    pub fn faceplate_id(&self) -> Option<TextureId> {
        self.faceplate.as_ref().map(|t| t.id())
    }

    pub fn knob_cap_id(&self) -> Option<TextureId> {
        self.knob_cap.as_ref().map(|t| t.id())
    }

    pub fn glow_disc_id(&self) -> Option<TextureId> {
        self.glow_disc.as_ref().map(|t| t.id())
    }

    pub fn neon_frame_id(&self) -> Option<TextureId> {
        self.neon_frame.as_ref().map(|t| t.id())
    }
}

fn decode_embedded_png(ctx: &Context, name: &str, bytes: &[u8]) -> Option<TextureHandle> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let color_image = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
    Some(ctx.load_texture(name, color_image, TextureOptions::LINEAR))
}
