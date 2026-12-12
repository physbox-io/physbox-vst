---
name: sync-mesh-preset
description: >-
  Exports real .meshvst presets directly from ~/mesh scenes (with genuine 3D FDTD body IRs,
  bridge admittance modes, reflection FIRs, membranes, and nonlinear plates), wires them into
  physbox_vst, runs Rust audio/zero-alloc tests, and rebuilds the Windows standalone .exe.
  Use when syncing any instrument or physics update from ~/mesh into physbox_vst.
---

# Sync Real Instrument Presets from `~/mesh` into `physbox_vst`

## Steps

1. **Discover exact sounding candidates in `~/mesh`**:
   Run a temporary Vitest harness in `/home/boab/mesh` calling `discoverVstCandidates(PRESETS.<key>.scene)` to confirm the exact `nodeId` of the sounding body (not a stand, frame, or shell).
2. **Export real `.meshvst` JSON via `buildMeshVstPreset`**:
   Call `buildMeshVstPreset(scene, { nodeId })` and write `res.json` directly into `/home/boab/physbox_vst/presets/<NN>_<slug>.meshvst`. Remove the temporary Vitest file immediately afterward.
3. **Verify exported physics payloads**:
   Confirm non-zero `body_ir.tap_count` (soundboard/soundbox instruments), `bridge_admittance.modes.length`, `wind.reflection_ir_taps` (non-tubular cavities), `membrane` (drums), or `nonlinear_plate` (cymbals). Set clean display `name` and `category` without altering physics fields.
4. **Register & test in `physbox_vst`**:
   Add the `.meshvst` file to `FACTORY_PRESET_JSONS` in `src/preset.rs`, then run:
   ```bash
   export PATH="$HOME/.cargo/bin:$PATH" && cargo test
   ```
   Verify all presets pass validation, concert-pitch accuracy, Nyquist safety, and zero audio-thread allocations.
5. **Sync & build Windows standalone `.exe`**:
   `rsync -a --delete` both `src/` and `presets/` to `/mnt/c/src/physbox_vst/` and build with `cargo.exe build --release --features standalone` via non-interactive `powershell.exe` (`< /dev/null`).
