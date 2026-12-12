#![allow(semicolon_in_expressions_from_non_local_macros)]

//! Mesh Acoustic Synthesizer v2 — VST3, CLAP & Standalone Instrument (`nih_plug` + `nih_plug_egui`).
//! Loads `.meshvst` / `.json` presets exported from Mesh 3D simulations (with embedded 3D
//! simulation PNG previews & 4096-tap 3D Vibro-Acoustic Impulse Responses) and synthesizes
//! polyphonic MIDI via 1D Conical TMM Wind Bores (+ Fletcher sub-resonant Rosenberg flap-valves),
//! Helmholtz/Schelleng Bowed Strings (4/4 Stradivarius Cello), Legendre Rayleigh-Ritz Modal
//! Percussion, and Mersenne/Fletcher Soundbox-Coupled Plucked Strings.

pub mod dsp;
pub mod editor;
pub mod params;
pub mod preset;
pub mod preset_bank;
#[cfg(feature = "standalone")]
pub mod standalone_host;

use std::num::NonZeroU32;
use std::sync::Arc;

use nih_plug::prelude::*;

use crate::dsp::DspEngine;
use crate::params::{AuditionEvent, MeshPluginParams, SharedPluginState};

const MAX_SUB_BLOCK: usize = 64;

pub struct MeshAcousticPlugin {
    params: Arc<MeshPluginParams>,
    shared: Arc<SharedPluginState>,
    dsp: DspEngine,
    loaded_preset_revision: u64,
    loaded_seq_revision: u64,
}

impl Default for MeshAcousticPlugin {
    fn default() -> Self {
        let shared = Arc::new(SharedPluginState::new());
        let params = Arc::new(MeshPluginParams::new(
            shared.clone(),
            editor::default_state(),
        ));
        let mut dsp = DspEngine::new();
        let initial_patch = shared.active_patch.read().clone();
        dsp.set_patch(initial_patch);
        let rev = shared.revision();
        let seq_rev = shared.sequencer_revision();
        dsp.set_sequencer_config(shared.sequencer_config());

        Self {
            params,
            shared,
            dsp,
            loaded_preset_revision: rev,
            loaded_seq_revision: seq_rev,
        }
    }
}

impl MeshAcousticPlugin {
    #[inline]
    fn sync_preset_nonblocking(&mut self) {
        let current_rev = self.shared.revision();
        if current_rev != self.loaded_preset_revision {
            if let Some(patch_guard) = self.shared.active_patch.try_read() {
                self.dsp.set_patch(patch_guard.clone());
                self.loaded_preset_revision = current_rev;
            }
        }
        let seq_rev = self.shared.sequencer_revision();
        if seq_rev != self.loaded_seq_revision {
            if let Some(seq_guard) = self.shared.sequencer.try_read() {
                self.dsp.set_sequencer_config(seq_guard.clone());
                self.loaded_seq_revision = seq_rev;
            }
        }
    }

    #[inline]
    fn drain_audition_events(&mut self, macros: &crate::dsp::DspMacroParams) {
        while let Some(ev) = self.shared.audition_queue.pop() {
            match ev {
                AuditionEvent::NoteOn { note, velocity } => {
                    self.dsp.note_on(note, velocity, macros);
                }
                AuditionEvent::NoteOff { note } => {
                    self.dsp.note_off(note, macros);
                }
                AuditionEvent::AllNotesOff => {
                    self.dsp.control_change(123, 0.0, macros);
                }
                AuditionEvent::SetArticulation { mode } => {
                    self.dsp
                        .set_articulation(crate::preset::ArticulationMode::from_u8(mode));
                }
            }
        }
    }

    #[inline]
    fn handle_note_event(
        &mut self,
        event: NoteEvent<()>,
        macros: &crate::dsp::DspMacroParams,
    ) {
        match event {
            NoteEvent::NoteOn { note, velocity, .. } => {
                self.dsp.note_on(note, velocity, macros);
            }
            NoteEvent::NoteOff { note, .. } | NoteEvent::Choke { note, .. } => {
                self.dsp.note_off(note, macros);
            }
            NoteEvent::MidiPitchBend { value, .. } => {
                // nih_plug normalizes pitch bend to [0.0, 1.0] with 0.5 = center
                self.dsp.set_pitch_bend((value - 0.5) * 2.0);
            }
            NoteEvent::MidiCC { cc, value, .. } => {
                self.dsp.control_change(cc, value, macros);
            }
            NoteEvent::MidiChannelPressure { pressure, .. } => {
                // Map channel aftertouch smoothly to expression/vibrato lift if used
                self.dsp.control_change(1, pressure * 0.65, macros);
            }
            _ => {}
        }
    }
}

impl Plugin for MeshAcousticPlugin {
    const NAME: &'static str = "Mesh Acoustic Synthesizer";
    const VENDOR: &'static str = "PhysBox";
    const URL: &'static str = "https://mesh.physbox.io";
    const EMAIL: &'static str = "support@physbox.io";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    // Stereo output synthesizer (no audio input required)
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: None,
        main_output_channels: NonZeroU32::new(2),
        aux_input_ports: &[],
        aux_output_ports: &[],
        names: PortNames::const_default(),
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;
    const MIDI_OUTPUT: MidiConfig = MidiConfig::None;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        editor::create(self.params.clone(), self.shared.clone())
    }

    fn initialize(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl InitContext<Self>,
    ) -> bool {
        self.dsp.initialize(buffer_config.sample_rate);
        self.shared.set_host_sample_rate(buffer_config.sample_rate);
        let patch = self.shared.active_patch.read().clone();
        self.dsp.set_patch(patch);
        self.loaded_preset_revision = self.shared.revision();
        true
    }

    fn reset(&mut self) {
        self.dsp.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        self.sync_preset_nonblocking();
        self.dsp.set_host_bpm(context.transport().tempo);

        let num_samples = buffer.samples();
        if num_samples == 0 {
            return ProcessStatus::Normal;
        }

        let initial_macros = self.params.unsmoothed_macros();
        self.drain_audition_events(&initial_macros);

        let output = buffer.as_slice();
        if output.len() < 2 {
            return ProcessStatus::Normal;
        }
        let (left_slice, right_rest) = output.split_at_mut(1);
        let out_l = &mut left_slice[0][..num_samples];
        let out_r = &mut right_rest[0][..num_samples];

        let mut next_event = context.next_event();
        let mut block_start = 0usize;

        while block_start < num_samples {
            let macros_now = self.params.unsmoothed_macros();
            loop {
                match next_event {
                    Some(ev) if (ev.timing() as usize) <= block_start => {
                        self.handle_note_event(ev, &macros_now);
                        next_event = context.next_event();
                    }
                    _ => break,
                }
            }

            let next_ev_sample = next_event
                .map(|ev| (ev.timing() as usize).min(num_samples))
                .unwrap_or(num_samples);
            let block_end = (block_start + MAX_SUB_BLOCK)
                .min(next_ev_sample)
                .max(block_start + 1)
                .min(num_samples);

            // Advance parameter smoothers across this sub-block
            let mut macros = self.params.snapshot_macros();
            for _ in 1..(block_end - block_start) {
                macros = self.params.snapshot_macros();
            }

            self.dsp.process_block(
                &mut out_l[block_start..block_end],
                &mut out_r[block_start..block_end],
                &macros,
            );
            block_start = block_end;
        }

        let tel = self.dsp.telemetry();
        self.shared.publish_telemetry(&tel);

        ProcessStatus::KeepAlive
    }
}

impl ClapPlugin for MeshAcousticPlugin {
    const CLAP_ID: &'static str = "local.mesh.acoustic-synthesizer";
    const CLAP_DESCRIPTION: Option<&'static str> = Some(
        "Physical 3D Bore TMM, Bowed Cello Lutherie, Modal Percussion & 3D Vibro-Acoustic FIR Synthesizer for Mesh",
    );
    const CLAP_MANUAL_URL: Option<&'static str> = Some(Self::URL);
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::Instrument,
        ClapFeature::Synthesizer,
        ClapFeature::Stereo,
    ];
}

#[cfg(feature = "vst3")]
impl Vst3Plugin for MeshAcousticPlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"MeshAcousticVST3";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Instrument,
        Vst3SubCategory::Synth,
        Vst3SubCategory::Stereo,
    ];
}

nih_export_clap!(MeshAcousticPlugin);
#[cfg(feature = "vst3")]
nih_export_vst3!(MeshAcousticPlugin);


#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::preset::InstrumentKind;

    #[cfg(not(debug_assertions))]
    mod release_alloc_tracker {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        pub struct CountingSystemAlloc;

        thread_local! {
            static TRACKING: Cell<bool> = const { Cell::new(false) };
            static ALLOCS: Cell<usize> = const { Cell::new(0) };
        }

        unsafe impl GlobalAlloc for CountingSystemAlloc {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                TRACKING.with(|t| {
                    if t.get() {
                        ALLOCS.with(|c| c.set(c.get() + 1));
                    }
                });
                unsafe { System.alloc(layout) }
            }

            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                unsafe { System.dealloc(ptr, layout) }
            }
        }

        #[global_allocator]
        static GLOBAL: CountingSystemAlloc = CountingSystemAlloc;

        pub fn assert_zero_allocs<T>(f: impl FnOnce() -> T) -> T {
            ALLOCS.with(|c| c.set(0));
            TRACKING.with(|t| t.set(true));
            let res = f();
            TRACKING.with(|t| t.set(false));
            let count = ALLOCS.with(|c| c.get());
            assert_eq!(count, 0, "Expected 0 audio-thread heap allocations, got {count}");
            res
        }
    }

    fn assert_zero_audio_allocs<T>(f: impl FnOnce() -> T) -> T {
        #[cfg(debug_assertions)]
        {
            assert_no_alloc::assert_no_alloc(f)
        }
        #[cfg(not(debug_assertions))]
        {
            release_alloc_tracker::assert_zero_allocs(f)
        }
    }

    #[test]
    fn plugin_loads_all_eight_factory_presets_across_sample_rates_without_allocs() {
        for &sr in &[44_100.0_f32, 48_000.0_f32, 96_000.0_f32] {
            let mut plugin = MeshAcousticPlugin::default();
            plugin.dsp.initialize(sr);
            plugin.shared.set_host_sample_rate(sr);

            let presets = crate::preset::factory_presets();
            assert!(presets.len() >= 19);

            for (idx, preset) in presets.iter().enumerate() {
                plugin
                    .shared
                    .select_factory_preset(idx)
                    .expect("select factory preset");
                let next_patch = plugin.shared.active_patch.read().clone();
                assert_zero_audio_allocs(|| {
                    plugin.dsp.set_patch(next_patch);
                });
                plugin.loaded_preset_revision = plugin.shared.revision();

                let test_note = match preset.instrument_kind {
                    InstrumentKind::BowedString => 50, // D3 = 146.83 Hz
                    _ if preset.id == "whoopee_flatulophone" => 41, // F2 = 87.31 Hz (sub-resonant flap!)
                    _ => 60, // C4 = 261.63 Hz
                };
                assert!(plugin.shared.audition_queue.push_note_on(test_note, 0.85));
                let macros = plugin.params.unsmoothed_macros();
                assert_zero_audio_allocs(|| {
                    plugin.drain_audition_events(&macros);
                });

                let mut out_l = [0.0_f32; 512];
                let mut out_r = [0.0_f32; 512];
                assert_zero_audio_allocs(|| {
                    plugin.dsp.process_block(&mut out_l, &mut out_r, &macros);
                });

                let energy: f32 = out_l.iter().chain(out_r.iter()).map(|s| s * s).sum();
                assert!(
                    energy > 1.0e-6 && energy.is_finite(),
                    "Factory preset '{}' ({:?}) @ {sr} Hz produced invalid energy: {energy}",
                    preset.name,
                    preset.instrument_kind
                );

                let tel = plugin.dsp.telemetry();
                plugin.shared.publish_telemetry(&tel);
                assert!(
                    plugin
                        .shared
                        .active_voice_count
                        .load(std::sync::atomic::Ordering::Relaxed)
                        >= 1
                );
                if preset.instrument_kind == InstrumentKind::WindBore {
                    assert!(plugin.shared.breath_kpa() > 0.5);
                }

                assert_zero_audio_allocs(|| {
                    plugin.dsp.note_off(test_note, &macros);
                });
            }
        }
    }
}
