# PhysBox Acoustic VST (`physbox_vst`) Guidelines

## 1. 1:1 Sync from `~/mesh` (No Hand-Authored Stubs)
- **Never hand-author simplified Rust preset stubs** (`body_ir: None`, synthetic reflection IRs) for instruments that exist in `~/mesh`. Always export real `.meshvst` files directly from `~/mesh` using `buildMeshVstPreset()` so realistic presets carry their genuine 3D FDTD `body_ir`, `bridge_admittance`, `reflection_ir`, `nonlinear_plate`, `membrane`, `rim_singing`, and `voicing`.
- **Verify the exported candidate node**: Inspect `discoverVstCandidates(scene)` and pass an explicit `nodeId` for the actual sounding body (e.g. `steel_tuning_fork`, `snare_batter_head`, `timpani_head`, `crash_cymbal`) rather than a stand, frame, or shell.
- **Match `~/mesh/src/utils/modalAudioWorklet.ts` routing 1:1**: Keep trichord unison (3 detuned strings per hammered piano key sharing `SharedBridgeBus`), exact dry/wet soundboard radiation gains (`Hammer: 0.22/1.38`, `Pluck: 0.35/1.55`), and full reflection-IR tap capacity (`MAX_REFLECTION_IR_TAPS >= 1024`) in sync with Mesh.
- Keep `src/preset_bank.rs` strictly for VST-native multi-layer hybrids and surreal/physically impossible instruments.

## 2. Preset State & UI Invariants
- **Reinitialize macro & FX defaults on preset load**: Expressive settings (`default_macros`: bow force/breath, embouchure/pos, damping, vibrato, attack, release, reverb) and `default_fx` belong to the preset and must reinitialize when loading a preset (only preserving FX when `FX LOCK` is active).
- **Per-layer controls**: Stacked layers (Layers 2–3) carry independent macro settings and articulations focused via `[L1] [L2] [L3]` / layer cards.
- **Typeable numeric controls**: Always pair sliders/dials with typeable `DragValue` inputs.

## 3. RT-Safety & Memory Discipline
- **No stack-constructed large arrays**: Allocate large voice pools, delay lines, and IR buffers via `vec![...].into_boxed_slice()` (never `Box::new([0.0; N])`), preventing debug-test stack overflows.
- **Zero audio-thread allocs/deallocs**: Keep replaced `Arc<BodyIrPatch>`s in `SharedPluginState::retired_patches` off the audio thread, and always tick `BodyConvolver` so 12 ms fade-outs complete cleanly when switching to non-IR presets.

## 4. WSL + Windows Dual-Tree Build Workflow
- Run `export PATH="$HOME/.cargo/bin:$PATH" && cargo test` in WSL (`/home/boab/physbox_vst`) to verify all presets (concert pitch, Nyquist safety, zero audio-thread allocs).
- Sync **both** `src/` and `presets/` to `C:\src\physbox_vst\` and build the standalone Windows `.exe` non-interactively:
  ```bash
  rsync -a --delete /home/boab/physbox_vst/src/ /mnt/c/src/physbox_vst/src/ && \
  rsync -a --delete /home/boab/physbox_vst/presets/ /mnt/c/src/physbox_vst/presets/ && \
  /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -NonInteractive -InputFormat None \
    -Command "Set-Location 'C:\src\physbox_vst'; & 'C:\Users\tomgr\.cargo\bin\cargo.exe' build --release --features standalone" < /dev/null
  ```
