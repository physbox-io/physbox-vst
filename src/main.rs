#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Standalone desktop synthesizer (`mesh_acoustic_vst.exe` / `mesh_acoustic_vst`).
//!
//! This is a real top-level `eframe` (winit + glow) window — NOT `nih_plug`'s baseview child-window
//! wrapper — so native window resizing, maximize and per-monitor HiDPI scaling work. Audio runs
//! through `cpal` (WASAPI shared mode using the device's own mix format) and MIDI through `midir`.
//! The VST3/CLAP exports in `lib.rs` are untouched.
//!
//! CLI: `--probe-audio` opens the real audio device, plays a test note, prints a report
//! (stdout + `mesh_acoustic_vst_probe.log` next to the exe) and exits 0 on success / 1 on failure.

use std::sync::Arc;
use std::time::Duration;

use eframe::egui;
use mesh_acoustic_vst::editor::theme::{apply_studio_theme, BG_CANVAS};
use mesh_acoustic_vst::editor::EditorGuiState;
use mesh_acoustic_vst::params::{MeshPluginParams, SharedPluginState};
use mesh_acoustic_vst::standalone_host::{run_probe, HostGuiContext, StandaloneHost};
use nih_plug::prelude::ParamSetter;

#[cfg(target_os = "windows")]
fn attach_parent_console_if_present() {
    use std::ffi::c_void;
    const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
    const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5; // -11
    const STD_ERROR_HANDLE: u32 = 0xFFFF_FFF4; // -12
    const GENERIC_READ_WRITE: u32 = 0xC000_0000;
    const FILE_SHARE_READ_WRITE: u32 = 3;
    const OPEN_EXISTING: u32 = 3;

    #[link(name = "kernel32")]
    extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
        fn GetStdHandle(n: u32) -> *mut c_void;
        fn SetStdHandle(n: u32, h: *mut c_void) -> i32;
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sec: *mut c_void,
            disp: u32,
            flags: u32,
            template: *mut c_void,
        ) -> *mut c_void;
    }

    // SAFETY: plain Win32 calls. `AttachConsole` is a harmless no-op without a parent console.
    // When we did attach, and stdout/stderr were not redirected (null handles in a GUI-subsystem
    // process), point them at the console so `println!` is visible in PowerShell/cmd.
    unsafe {
        if AttachConsole(ATTACH_PARENT_PROCESS) != 0 {
            let conout: Vec<u16> = "CONOUT$\0".encode_utf16().collect();
            for which in [STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
                let h = GetStdHandle(which);
                if h.is_null() || h as isize == -1 {
                    let con = CreateFileW(
                        conout.as_ptr(),
                        GENERIC_READ_WRITE,
                        FILE_SHARE_READ_WRITE,
                        std::ptr::null_mut(),
                        OPEN_EXISTING,
                        0,
                        std::ptr::null_mut(),
                    );
                    if !con.is_null() && con as isize != -1 {
                        SetStdHandle(which, con);
                    }
                }
            }
        }
    }
}

struct MeshApp {
    host: StandaloneHost,
    gui: EditorGuiState,
    gui_ctx: Arc<HostGuiContext>,
}

impl MeshApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_studio_theme(&cc.egui_ctx);
        let shared = Arc::new(SharedPluginState::new());
        let params = Arc::new(MeshPluginParams::new(
            shared.clone(),
            mesh_acoustic_vst::editor::default_state(),
        ));
        let mut host = StandaloneHost::new(params.clone(), shared.clone());
        host.start(true);
        Self {
            host,
            gui: EditorGuiState::new(params.clone(), shared.clone()),
            gui_ctx: Arc::new(HostGuiContext::new(params, shared)),
        }
    }
}

impl eframe::App for MeshApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // ~60 Hz refresh for live MIDI / VU meters.
        ctx.request_repaint_after(Duration::from_millis(16));
        let setter = ParamSetter::new(&*self.gui_ctx);
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_CANVAS))
            .show(ctx, |ui| {
                self.gui.show(ui, ctx, &setter, Some(&mut self.host));
            });
    }
}

fn main() {
    #[cfg(target_os = "windows")]
    attach_parent_console_if_present();

    if std::env::args().any(|a| a == "--probe-audio") {
        let (ok, report) = run_probe();
        print!("{report}");
        if let Ok(exe) = std::env::current_exe() {
            let _ = std::fs::write(exe.with_file_name("mesh_acoustic_vst_probe.log"), &report);
        }
        std::process::exit(if ok { 0 } else { 1 });
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1120.0, 740.0])
            .with_min_inner_size([760.0, 520.0])
            .with_title("Mesh Acoustic Synthesizer"),
        ..Default::default()
    };
    if let Err(e) = eframe::run_native(
        "Mesh Acoustic Synthesizer",
        options,
        Box::new(|cc| Ok(Box::new(MeshApp::new(cc)))),
    ) {
        eprintln!("Mesh Acoustic Synthesizer failed to start: {e}");
        std::process::exit(1);
    }
}
