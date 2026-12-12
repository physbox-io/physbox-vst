//! Native standalone host for `mesh_acoustic_vst.exe`: a rock-solid `cpal` output stream
//! (WASAPI shared mode on Windows, using the device's own mix format with `BufferSize::Default`),
//! a `midir` MIDI-input bridge feeding a lock-free ring buffer, and a `ParamSetter` backend so the
//! very same egui editor used by VST3 / CLAP can drive the parameters inside an `eframe` window.
//!
//! The audio callback performs **zero heap allocations**: all rendering happens in 64-frame stack
//! chunks, MIDI arrives through a fixed `[AtomicU32; 256]` ring, and GUI notes arrive through
//! `SharedPluginState::audition_queue`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, FromSample, SampleFormat, SampleRate, SizedSample, Stream, StreamConfig,
    SupportedStreamConfig,
};
use midir::{Ignore, MidiInput, MidiInputConnection};
use nih_plug::prelude::{GuiContext, ParamPtr, PluginApi, PluginState};
use nih_plug_egui::egui::{ComboBox, FontFamily, FontId, RichText, Ui};

use crate::dsp::{DspEngine, DspMacroParams};
use crate::editor::theme::{
    header_bar_frame, paint_neon_frame_9slice, ACCENT_CYAN, ACCENT_EMERALD, ACCENT_ROSE,
    TEXT_MUTED, TEXT_SECONDARY,
};
use crate::editor::HostBar;
use crate::params::{AuditionEvent, MeshPluginParams, SharedPluginState};

const MIDI_RING_CAP: usize = 256;
const CHUNK: usize = 64;

// ---------------------------------------------------------------------------------------------
// MIDI ring buffer
// ---------------------------------------------------------------------------------------------

/// Fixed-capacity MIDI event ring. Producers are `midir` callback threads (serialised through a
/// mutex, which is fine because those threads are not real-time); the single consumer is the audio
/// callback, which pops lock-free.
pub struct MidiRing {
    buf: [AtomicU32; MIDI_RING_CAP],
    write_idx: AtomicUsize,
    read_idx: AtomicUsize,
    producer_lock: Mutex<()>,
}

impl Default for MidiRing {
    fn default() -> Self {
        Self::new()
    }
}

impl MidiRing {
    pub fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| AtomicU32::new(0)),
            write_idx: AtomicUsize::new(0),
            read_idx: AtomicUsize::new(0),
            producer_lock: Mutex::new(()),
        }
    }

    /// Pushes a raw 3-byte channel message (`status`, `d1`, `d2`). Returns `false` if full.
    pub fn push(&self, status: u8, d1: u8, d2: u8) -> bool {
        let _guard = self.producer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let w = self.write_idx.load(Ordering::Relaxed);
        let r = self.read_idx.load(Ordering::Acquire);
        if w.wrapping_sub(r) >= MIDI_RING_CAP {
            return false;
        }
        let packed = ((status as u32) << 16) | ((d1 as u32) << 8) | d2 as u32;
        self.buf[w % MIDI_RING_CAP].store(packed, Ordering::Relaxed);
        self.write_idx.store(w.wrapping_add(1), Ordering::Release);
        true
    }

    /// Parses a raw `midir` message and enqueues it if it is a channel voice message we handle.
    pub fn push_raw_bytes(&self, bytes: &[u8]) {
        let Some(&status) = bytes.first() else {
            return;
        };
        match status & 0xF0 {
            0x80 | 0x90 | 0xB0 | 0xE0 if bytes.len() >= 3 => {
                self.push(status, bytes[1] & 0x7F, bytes[2] & 0x7F);
            }
            0xD0 if bytes.len() >= 2 => {
                self.push(status, bytes[1] & 0x7F, 0);
            }
            _ => {}
        }
    }

    #[inline]
    pub fn pop(&self) -> Option<(u8, u8, u8)> {
        let r = self.read_idx.load(Ordering::Relaxed);
        let w = self.write_idx.load(Ordering::Acquire);
        if r == w {
            return None;
        }
        let packed = self.buf[r % MIDI_RING_CAP].load(Ordering::Relaxed);
        self.read_idx.store(r.wrapping_add(1), Ordering::Release);
        Some((
            ((packed >> 16) & 0xFF) as u8,
            ((packed >> 8) & 0x7F) as u8,
            (packed & 0x7F) as u8,
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Audio-thread renderer
// ---------------------------------------------------------------------------------------------

struct Renderer {
    dsp: DspEngine,
    params: Arc<MeshPluginParams>,
    shared: Arc<SharedPluginState>,
    midi: Arc<MidiRing>,
    loaded_rev: u64,
    loaded_seq_rev: u64,
    channels: usize,
    callbacks: Arc<AtomicU64>,
    frames: Arc<AtomicU64>,
    max_abs_bits: Arc<AtomicU32>,
}

impl Renderer {
    #[inline]
    fn sync_preset(&mut self) {
        let rev = self.shared.revision();
        if rev != self.loaded_rev {
            if let Some(guard) = self.shared.active_patch.try_read() {
                self.dsp.set_patch(guard.clone());
                self.loaded_rev = rev;
            }
        }
        let seq_rev = self.shared.sequencer_revision();
        if seq_rev != self.loaded_seq_rev {
            if let Some(guard) = self.shared.sequencer.try_read() {
                self.dsp.set_sequencer_config(guard.clone());
                self.loaded_seq_rev = seq_rev;
            }
        }
    }

    #[inline]
    fn drain_events(&mut self, macros: &DspMacroParams) {
        while let Some(ev) = self.shared.audition_queue.pop() {
            match ev {
                AuditionEvent::NoteOn { note, velocity } => self.dsp.note_on(note, velocity, macros),
                AuditionEvent::NoteOff { note } => self.dsp.note_off(note, macros),
                AuditionEvent::AllNotesOff => self.dsp.control_change(123, 0.0, macros),
                AuditionEvent::SetArticulation { mode } => {
                    self.dsp
                        .set_articulation(crate::preset::ArticulationMode::from_u8(mode));
                }
            }
        }
        while let Some((status, d1, d2)) = self.midi.pop() {
            match status & 0xF0 {
                0x90 if d2 > 0 => self.dsp.note_on(d1, d2 as f32 / 127.0, macros),
                0x90 | 0x80 => self.dsp.note_off(d1, macros),
                0xB0 => self.dsp.control_change(d1, d2 as f32 / 127.0, macros),
                0xE0 => {
                    let raw = ((d2 as i32) << 7) | d1 as i32;
                    self.dsp.set_pitch_bend((raw - 8192) as f32 / 8192.0);
                }
                0xD0 => self
                    .dsp
                    .control_change(1, (d1 as f32 / 127.0) * 0.65, macros),
                _ => {}
            }
        }
    }

    fn render<T: SizedSample + FromSample<f32>>(&mut self, data: &mut [T]) {
        self.callbacks.fetch_add(1, Ordering::Relaxed);
        self.sync_preset();
        let macros_now = self.params.unsmoothed_macros();
        self.drain_events(&macros_now);

        let ch = self.channels.max(1);
        let frames = data.len() / ch;
        let zero = T::from_sample(0.0_f32);
        let mut peak = 0.0_f32;
        let mut done = 0usize;
        while done < frames {
            let n = CHUNK.min(frames - done);
            let mut l = [0.0_f32; CHUNK];
            let mut r = [0.0_f32; CHUNK];
            let mut macros = self.params.snapshot_macros();
            for _ in 1..n {
                macros = self.params.snapshot_macros();
            }
            self.dsp.process_block(&mut l[..n], &mut r[..n], &macros);
            for i in 0..n {
                let a = if l[i].is_finite() { l[i].clamp(-1.0, 1.0) } else { 0.0 };
                let b = if r[i].is_finite() { r[i].clamp(-1.0, 1.0) } else { 0.0 };
                peak = peak.max(a.abs()).max(b.abs());
                let base = (done + i) * ch;
                let frame = &mut data[base..base + ch];
                if ch == 1 {
                    frame[0] = T::from_sample(0.5 * (a + b));
                } else {
                    frame[0] = T::from_sample(a);
                    frame[1] = T::from_sample(b);
                    for s in &mut frame[2..] {
                        *s = zero;
                    }
                }
            }
            done += n;
        }
        // Trailing partial frame (should never happen) stays silent.
        for s in &mut data[frames * ch..] {
            *s = zero;
        }

        self.frames.fetch_add(frames as u64, Ordering::Relaxed);
        // Positive floats order identically as u32 bit patterns.
        self.max_abs_bits.fetch_max(peak.to_bits(), Ordering::Relaxed);
        self.shared.publish_telemetry(&self.dsp.telemetry());
    }
}

// ---------------------------------------------------------------------------------------------
// Audio device handling
// ---------------------------------------------------------------------------------------------

pub struct AudioHandle {
    _stream: Stream,
    pub host_name: String,
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: String,
    pub callbacks: Arc<AtomicU64>,
    pub frames: Arc<AtomicU64>,
    max_abs_bits: Arc<AtomicU32>,
    stream_error: Arc<Mutex<Option<String>>>,
}

impl AudioHandle {
    pub fn max_abs(&self) -> f32 {
        f32::from_bits(self.max_abs_bits.load(Ordering::Relaxed))
    }

    pub fn stream_error(&self) -> Option<String> {
        self.stream_error.lock().ok().and_then(|g| g.clone())
    }
}

#[cfg(all(target_os = "windows", feature = "asio"))]
fn open_asio_control_panel() {
    extern "C" {
        #[link_name = "?ASIOControlPanel@@YAJXZ"]
        fn asio_control_panel() -> i32;
    }
    // SAFETY: `asio.lib` is statically linked via `cpal/asio` (`asio-sys`), and this is only
    // invoked while an ASIO stream is active (driver loaded & initialized).
    unsafe {
        let _ = asio_control_panel();
    }
}

/// Lists the names of all output devices on the specified cpal host (falling back to default host).
pub fn list_output_devices_for_host(host_id: cpal::HostId) -> Vec<String> {
    let host = cpal::host_from_id(host_id).unwrap_or_else(|_| cpal::default_host());
    host.output_devices()
        .map(|it| it.filter_map(|d| d.name().ok()).collect())
        .unwrap_or_default()
}

/// Lists the names of all output devices on the default cpal host.
pub fn list_output_devices() -> Vec<String> {
    list_output_devices_for_host(cpal::default_host().id())
}

#[allow(clippy::too_many_arguments)]
fn build_typed<T: SizedSample + FromSample<f32> + Send + 'static>(
    device: &cpal::Device,
    config: &StreamConfig,
    mut renderer: Renderer,
    err: Arc<Mutex<Option<String>>>,
) -> Result<Stream, String> {
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| renderer.render(data),
            move |e| {
                if let Ok(mut g) = err.lock() {
                    *g = Some(e.to_string());
                }
            },
            None,
        )
        .map_err(|e| e.to_string())
}

fn try_open_config(
    host_name: &str,
    device_name: &str,
    device: &cpal::Device,
    supported: &SupportedStreamConfig,
    params: &Arc<MeshPluginParams>,
    shared: &Arc<SharedPluginState>,
    midi: &Arc<MidiRing>,
) -> Result<AudioHandle, String> {
    let mut config: StreamConfig = supported.config();
    config.buffer_size = BufferSize::Default;
    let sr = config.sample_rate.0 as f32;
    let channels = config.channels as usize;
    if channels == 0 {
        return Err("device reports 0 channels".into());
    }

    shared.set_host_sample_rate(sr);
    params.reset_smoothers();
    let mut dsp = DspEngine::new();
    dsp.initialize(sr);
    dsp.set_patch(shared.active_patch.read().clone());
    dsp.set_sequencer_config(shared.sequencer_config());

    let callbacks = Arc::new(AtomicU64::new(0));
    let frames = Arc::new(AtomicU64::new(0));
    let max_abs_bits = Arc::new(AtomicU32::new(0));
    let stream_error = Arc::new(Mutex::new(None));
    let renderer = Renderer {
        dsp,
        params: params.clone(),
        shared: shared.clone(),
        midi: midi.clone(),
        loaded_rev: shared.revision(),
        loaded_seq_rev: shared.sequencer_revision(),
        channels,
        callbacks: callbacks.clone(),
        frames: frames.clone(),
        max_abs_bits: max_abs_bits.clone(),
    };

    let fmt = supported.sample_format();
    let err = stream_error.clone();
    let stream = match fmt {
        SampleFormat::F32 => build_typed::<f32>(device, &config, renderer, err),
        SampleFormat::F64 => build_typed::<f64>(device, &config, renderer, err),
        SampleFormat::I16 => build_typed::<i16>(device, &config, renderer, err),
        SampleFormat::I32 => build_typed::<i32>(device, &config, renderer, err),
        SampleFormat::I64 => build_typed::<i64>(device, &config, renderer, err),
        SampleFormat::U16 => build_typed::<u16>(device, &config, renderer, err),
        SampleFormat::U32 => build_typed::<u32>(device, &config, renderer, err),
        SampleFormat::U64 => build_typed::<u64>(device, &config, renderer, err),
        SampleFormat::I8 => build_typed::<i8>(device, &config, renderer, err),
        SampleFormat::U8 => build_typed::<u8>(device, &config, renderer, err),
        other => Err(format!("unsupported sample format {other:?}")),
    }?;
    stream.play().map_err(|e| e.to_string())?;

    Ok(AudioHandle {
        _stream: stream,
        host_name: host_name.to_string(),
        device_name: device_name.to_string(),
        sample_rate: config.sample_rate.0,
        channels: config.channels,
        sample_format: format!("{fmt:?}"),
        callbacks,
        frames,
        max_abs_bits,
        stream_error,
    })
}

fn try_open_device(
    host_name: &str,
    device_name: &str,
    device: &cpal::Device,
    params: &Arc<MeshPluginParams>,
    shared: &Arc<SharedPluginState>,
    midi: &Arc<MidiRing>,
) -> Result<AudioHandle, String> {
    let mut last_err = String::new();
    // 1. Try the device's own default config immediately BEFORE probing `supported_output_configs()`
    //    (essential on ASIO where probing multiple sample rates can reset/lock the driver).
    if let Ok(c) = device.default_output_config() {
        match try_open_config(host_name, device_name, device, &c, params, shared, midi) {
            Ok(h) => return Ok(h),
            Err(e) => last_err = e,
        }
    }
    // 2. Fallback: try other supported formats, preferring stereo near 48 kHz.
    let mut candidates: Vec<SupportedStreamConfig> = Vec::new();
    if let Ok(iter) = device.supported_output_configs() {
        let mut ranges: Vec<_> = iter.filter(|r| r.channels() > 0).collect();
        ranges.sort_by_key(|r| {
            let target = 48_000u32.clamp(r.min_sample_rate().0, r.max_sample_rate().0);
            (r.channels() != 2, target.abs_diff(48_000))
        });
        for r in ranges {
            let sr = 48_000u32.clamp(r.min_sample_rate().0, r.max_sample_rate().0);
            candidates.push(r.with_sample_rate(SampleRate(sr)));
        }
    }
    if candidates.is_empty() {
        return Err(if last_err.is_empty() {
            "no usable output configuration".into()
        } else {
            last_err
        });
    }
    for cfg in candidates.iter().take(6) {
        match try_open_config(host_name, device_name, device, cfg, params, shared, midi) {
            Ok(h) => return Ok(h),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

fn open_best_output(
    host_id: cpal::HostId,
    selected: Option<&str>,
    params: &Arc<MeshPluginParams>,
    shared: &Arc<SharedPluginState>,
    midi: &Arc<MidiRing>,
) -> Result<AudioHandle, String> {
    let host = cpal::host_from_id(host_id).unwrap_or_else(|_| cpal::default_host());
    let host_name = host.id().name().to_string();
    let is_asio = host_name.eq_ignore_ascii_case("ASIO");

    // CRITICAL FOR ASIO: Steinberg's ASIO SDK (`asio-sys`) holds a single global `theAsioDriver`
    // pointer, and `cpal`'s `Devices::next()` calls `load_driver()` on every driver it yields!
    // Never `.collect()` all ASIO devices into a Vec — stop iterating immediately on the chosen
    // driver so subsequent drivers (like FlexASIO) cannot overwrite the active ASIO singleton.
    if is_asio {
        if let Some(target) = selected {
            if let Ok(iter) = host.output_devices() {
                for device in iter {
                    let Ok(name) = device.name() else {
                        continue;
                    };
                    if name == target {
                        return try_open_device(&host_name, &name, &device, params, shared, midi);
                    }
                }
            }
            return Err(format!("ASIO driver '{target}' not found"));
        } else {
            if let Some(device) = host.default_output_device() {
                let name = device.name().unwrap_or_else(|_| "Default ASIO".into());
                if let Ok(h) = try_open_device(&host_name, &name, &device, params, shared, midi) {
                    return Ok(h);
                }
            }
            let mut errors = Vec::new();
            if let Ok(iter) = host.output_devices() {
                for device in iter {
                    let Ok(name) = device.name() else {
                        continue;
                    };
                    match try_open_device(&host_name, &name, &device, params, shared, midi) {
                        Ok(h) => return Ok(h),
                        Err(e) => errors.push(format!("{name}: {e}")),
                    }
                }
            }
            return Err(if errors.is_empty() {
                "No ASIO output devices found".into()
            } else {
                errors.join(" | ")
            });
        }
    }

    let default_name = host.default_output_device().and_then(|d| d.name().ok());
    let mut devices: Vec<(String, cpal::Device)> = host
        .output_devices()
        .map(|it| {
            it.filter_map(|d| d.name().ok().map(|n| (n, d)))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if devices.is_empty() {
        if let Some(d) = host.default_output_device() {
            devices.push((d.name().unwrap_or_else(|_| "Default".into()), d));
        }
    }
    if devices.is_empty() {
        return Err("No audio output devices found".into());
    }
    devices.sort_by_key(|(n, _)| {
        if Some(n.as_str()) == selected {
            0
        } else if Some(n) == default_name.as_ref() {
            1
        } else if n.contains("Main") {
            2
        } else {
            3
        }
    });

    let mut errors = Vec::new();
    for (name, device) in &devices {
        match try_open_device(&host_name, name, device, params, shared, midi) {
            Ok(h) => return Ok(h),
            Err(e) => errors.push(format!("{name}: {e}")),
        }
    }
    Err(errors.join(" | "))
}

// ---------------------------------------------------------------------------------------------
// Parameter backend for `ParamSetter` in the standalone window
// ---------------------------------------------------------------------------------------------

pub struct HostGuiContext {
    params: Arc<MeshPluginParams>,
    shared: Arc<SharedPluginState>,
}

impl HostGuiContext {
    pub fn new(params: Arc<MeshPluginParams>, shared: Arc<SharedPluginState>) -> Self {
        Self { params, shared }
    }
}

impl GuiContext for HostGuiContext {
    fn plugin_api(&self) -> PluginApi {
        PluginApi::Standalone
    }

    fn request_resize(&self) -> bool {
        false
    }

    unsafe fn raw_begin_set_parameter(&self, _param: ParamPtr) {}

    unsafe fn raw_set_parameter_normalized(&self, param: ParamPtr, normalized: f32) {
        self.params
            .host_set_normalized(param, normalized, self.shared.host_sample_rate());
    }

    unsafe fn raw_end_set_parameter(&self, _param: ParamPtr) {}

    fn get_state(&self) -> PluginState {
        PluginState {
            version: String::new(),
            params: BTreeMap::new(),
            fields: BTreeMap::new(),
        }
    }

    fn set_state(&self, _state: PluginState) {}
}

// ---------------------------------------------------------------------------------------------
// Host object (audio + MIDI) and its UI bar
// ---------------------------------------------------------------------------------------------

pub struct StandaloneHost {
    params: Arc<MeshPluginParams>,
    shared: Arc<SharedPluginState>,
    midi_ring: Arc<MidiRing>,
    available_hosts: Vec<cpal::HostId>,
    selected_host: cpal::HostId,
    pub audio: Option<AudioHandle>,
    pub audio_error: Option<String>,
    audio_devices: Vec<String>,
    /// `None` = automatic (host default output, falling back across other devices).
    selected_audio: Option<String>,
    midi_conns: Vec<MidiInputConnection<()>>,
    midi_ports: Vec<String>,
    /// `None` = All / Auto (connect every available input).
    selected_midi: Option<String>,
    midi_status: String,
}

impl StandaloneHost {
    pub fn new(params: Arc<MeshPluginParams>, shared: Arc<SharedPluginState>) -> Self {
        let available_hosts = cpal::available_hosts();
        let selected_host = cpal::default_host().id();
        Self {
            params,
            shared,
            midi_ring: Arc::new(MidiRing::new()),
            available_hosts,
            selected_host,
            audio: None,
            audio_error: None,
            audio_devices: Vec::new(),
            selected_audio: None,
            midi_conns: Vec::new(),
            midi_ports: Vec::new(),
            selected_midi: None,
            midi_status: String::new(),
        }
    }

    pub fn start_audio(&mut self) {
        let had_audio = self.audio.is_some();
        self.audio = None; // drop (stop) any previous stream first
        if had_audio && self.selected_host.name().eq_ignore_ascii_case("ASIO") {
            // Give Windows Audio Engine a brief moment to release the WASAPI endpoint
            // before ASIO claims exclusive control of the USB audio interface.
            std::thread::sleep(Duration::from_millis(90));
        }
        match open_best_output(
            self.selected_host,
            self.selected_audio.as_deref(),
            &self.params,
            &self.shared,
            &self.midi_ring,
        ) {
            Ok(h) => {
                self.audio_error = None;
                self.audio = Some(h);
            }
            Err(e) => self.audio_error = Some(e),
        }
    }

    pub fn refresh_audio_devices(&mut self) {
        self.audio_devices = list_output_devices_for_host(self.selected_host);
    }

    pub fn refresh_midi_ports(&mut self) {
        self.midi_ports = MidiInput::new("mesh-midi-list")
            .map(|m| {
                m.ports()
                    .iter()
                    .filter_map(|p| m.port_name(p).ok())
                    .collect()
            })
            .unwrap_or_default();
    }

    pub fn connect_midi(&mut self) {
        self.midi_conns.clear();
        self.refresh_midi_ports();
        let wanted: Vec<String> = match &self.selected_midi {
            Some(n) if self.midi_ports.contains(n) => vec![n.clone()],
            Some(_) | None => self.midi_ports.clone(),
        };
        for (i, name) in wanted.iter().enumerate() {
            let Ok(mut input) = MidiInput::new("mesh-midi-in") else {
                continue;
            };
            input.ignore(Ignore::All);
            let Some(port) = input
                .ports()
                .into_iter()
                .find(|p| input.port_name(p).ok().as_deref() == Some(name.as_str()))
            else {
                continue;
            };
            let ring = self.midi_ring.clone();
            if let Ok(conn) = input.connect(
                &port,
                &format!("mesh-in-{i}"),
                move |_ts, bytes, _| ring.push_raw_bytes(bytes),
                (),
            ) {
                self.midi_conns.push(conn);
            }
        }
        self.midi_status = if self.midi_ports.is_empty() {
            "No MIDI inputs detected".to_string()
        } else if self.midi_conns.is_empty() {
            "MIDI connect failed".to_string()
        } else {
            format!("{} input(s) active", self.midi_conns.len())
        };
    }

    /// Initial bring-up: enumerate, auto-start audio, auto-connect MIDI.
    pub fn start(&mut self, with_midi: bool) {
        self.refresh_audio_devices();
        self.start_audio();
        if with_midi {
            self.connect_midi();
        }
    }
}

impl HostBar for StandaloneHost {
    fn draw(
        &mut self,
        ui: &mut Ui,
        accent: nih_plug_egui::egui::Color32,
        neon_frame_tex: Option<nih_plug_egui::egui::TextureId>,
    ) {
        let mut pick_host: Option<cpal::HostId> = None;
        let mut pick_audio: Option<Option<String>> = None;
        let mut pick_midi: Option<Option<String>> = None;
        let mut refresh = false;

        // Surface asynchronous stream errors (e.g. device unplugged).
        if let Some(err) = self.audio.as_ref().and_then(|a| a.stream_error()) {
            self.audio_error = Some(err);
        }

        let bar_resp = header_bar_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                // Driver selector (WASAPI / ASIO) when multiple cpal hosts are compiled in
                if self.available_hosts.len() > 1 {
                    ui.label(
                        RichText::new("DRIVER")
                            .font(FontId::new(10.0, FontFamily::Proportional))
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    ComboBox::from_id_salt("mesh_host_audio_driver")
                        .width(78.0)
                        .selected_text(self.selected_host.name())
                        .show_ui(ui, |ui| {
                            for &hid in &self.available_hosts {
                                if ui
                                    .selectable_label(self.selected_host == hid, hid.name())
                                    .clicked()
                                {
                                    pick_host = Some(hid);
                                }
                            }
                        });

                    #[cfg(all(target_os = "windows", feature = "asio"))]
                    if self.selected_host.name().eq_ignore_ascii_case("ASIO")
                        && self.audio.is_some()
                    {
                        if ui
                            .small_button("ASIO Panel")
                            .on_hover_text("Open the active ASIO driver's hardware control panel")
                            .clicked()
                        {
                            open_asio_control_panel();
                        }
                    }
                }

                ui.label(
                    RichText::new("AUDIO OUT")
                        .font(FontId::new(10.0, FontFamily::Proportional))
                        .strong()
                        .color(TEXT_SECONDARY),
                );
                let active_name = self
                    .audio
                    .as_ref()
                    .map(|a| a.device_name.clone())
                    .unwrap_or_else(|| "No device".to_string());
                let shown = match &self.selected_audio {
                    Some(n) => n.clone(),
                    None => format!("Auto: {active_name}"),
                };
                ComboBox::from_id_salt("mesh_host_audio_device")
                    .width((ui.available_width() * 0.24).clamp(120.0, 230.0))
                    .selected_text(shown)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(self.selected_audio.is_none(), "Auto (system default)")
                            .clicked()
                        {
                            pick_audio = Some(None);
                        }
                        for dev in &self.audio_devices {
                            let sel = self.selected_audio.as_deref() == Some(dev.as_str());
                            if ui.selectable_label(sel, dev).clicked() {
                                pick_audio = Some(Some(dev.clone()));
                            }
                        }
                    });

                if let Some(err) = &self.audio_error {
                    ui.label(
                        RichText::new(format!("⚠ Audio error: {err}"))
                            .font(FontId::new(10.0, FontFamily::Monospace))
                            .color(ACCENT_ROSE),
                    );
                } else if let Some(a) = &self.audio {
                    ui.label(
                        RichText::new(format!(
                            "{:.1}kHz · {}ch · {} · {}",
                            a.sample_rate as f32 / 1000.0,
                            a.channels,
                            a.sample_format,
                            a.host_name
                        ))
                        .font(FontId::new(10.0, FontFamily::Monospace))
                        .color(ACCENT_EMERALD),
                    );
                }

                ui.add_space(8.0);
                ui.label(
                    RichText::new("MIDI IN")
                        .font(FontId::new(10.0, FontFamily::Proportional))
                        .strong()
                        .color(TEXT_SECONDARY),
                );
                let midi_text = self
                    .selected_midi
                    .clone()
                    .unwrap_or_else(|| "All / Auto".to_string());
                ComboBox::from_id_salt("mesh_host_midi_input")
                    .width((ui.available_width() * 0.30).clamp(110.0, 240.0))
                    .selected_text(midi_text)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(self.selected_midi.is_none(), "All / Auto")
                            .clicked()
                        {
                            pick_midi = Some(None);
                        }
                        for port in &self.midi_ports {
                            let sel = self.selected_midi.as_deref() == Some(port.as_str());
                            if ui.selectable_label(sel, port).clicked() {
                                pick_midi = Some(Some(port.clone()));
                            }
                        }
                    });
                ui.label(
                    RichText::new(&self.midi_status)
                        .font(FontId::new(10.0, FontFamily::Monospace))
                        .color(if self.midi_conns.is_empty() {
                            TEXT_MUTED
                        } else {
                            ACCENT_CYAN
                        }),
                );
                if ui
                    .small_button("⟳ Refresh")
                    .on_hover_text("Re-scan audio output devices and MIDI inputs")
                    .clicked()
                {
                    refresh = true;
                }
            });
        });
        paint_neon_frame_9slice(
            ui.painter(),
            neon_frame_tex,
            bar_resp.response.rect,
            10,
            accent,
            0.22,
        );

        if refresh {
            self.refresh_audio_devices();
            self.connect_midi();
            if self.audio.is_none() || self.audio_error.is_some() {
                self.start_audio();
            }
        }
        if let Some(hid) = pick_host {
            if hid != self.selected_host {
                self.selected_host = hid;
                self.selected_audio = None;
                self.refresh_audio_devices();
                self.start_audio();
            }
        }
        if let Some(sel) = pick_audio {
            self.selected_audio = sel;
            self.start_audio();
        }
        if let Some(sel) = pick_midi {
            self.selected_midi = sel;
            self.connect_midi();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// `--probe-audio`
// ---------------------------------------------------------------------------------------------

/// Opens the real audio device, plays a test note for ~0.4 s and reports whether callbacks fired
/// and produced non-silent audio. Returns `(ok, report)`.
pub fn run_probe() -> (bool, String) {
    let shared = Arc::new(SharedPluginState::new());
    let params = Arc::new(MeshPluginParams::new(
        shared.clone(),
        crate::editor::default_state(),
    ));
    let mut host = StandaloneHost::new(params, shared.clone());
    host.refresh_audio_devices();
    host.start_audio();

    let mut report = String::new();
    report.push_str("Mesh Acoustic standalone audio probe\n");
    report.push_str(&format!(
        "Output devices: {}\n",
        if host.audio_devices.is_empty() {
            "(none)".to_string()
        } else {
            host.audio_devices.join(" | ")
        }
    ));
    let Some(audio) = host.audio.as_ref() else {
        report.push_str(&format!(
            "RESULT: FAIL - could not open any output stream: {}\n",
            host.audio_error.clone().unwrap_or_default()
        ));
        return (false, report);
    };

    shared.audition_queue.push_note_on(60, 0.9);
    std::thread::sleep(Duration::from_millis(400));
    shared.audition_queue.push_note_off(60);
    std::thread::sleep(Duration::from_millis(50));

    let callbacks = audio.callbacks.load(Ordering::Relaxed);
    let frames = audio.frames.load(Ordering::Relaxed);
    let peak = audio.max_abs();
    let ok = callbacks > 0 && frames > 0 && peak > 1.0e-5 && audio.stream_error().is_none();
    report.push_str(&format!(
        "Host: {}\nDevice: {}\nSample rate: {} Hz\nChannels: {}\nSample format: {}\nCallbacks: {}\nFrames rendered: {} ({:.3} s)\nPeak output: {:.5}\nStream error: {}\n",
        audio.host_name,
        audio.device_name,
        audio.sample_rate,
        audio.channels,
        audio.sample_format,
        callbacks,
        frames,
        frames as f64 / audio.sample_rate.max(1) as f64,
        peak,
        audio.stream_error().unwrap_or_else(|| "none".into()),
    ));
    report.push_str(if ok {
        "RESULT: OK - real audio callbacks fired with non-silent synthesized output\n"
    } else {
        "RESULT: FAIL - stream opened but no non-silent audio was rendered\n"
    });
    (ok, report)
}
