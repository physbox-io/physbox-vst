# PhysBox Acoustic VST

The companion **VST3**, **CLAP**, and **Standalone** physical-modeling synthesizer for [Mesh](https://mesh.physbox.io).

Design 3D acoustic wind bores, Cremonese bowed strings, undercut marimba bars, metallic carillons, and hollowed soundbox-coupled strings inside Mesh's 3D physics studio, export them as self-contained `.meshvst` presets — complete with an embedded 3D simulation render and a 4096-tap 3D FDTD Vibro-Acoustic Impulse Response — and play them polyphonically over MIDI in your DAW or directly from the desktop app.

---

## Quick start

**Linux (Ubuntu 22.04+ / Debian 12+)**

```bash
sudo apt-get update
sudo apt-get install -y build-essential pkg-config \
  libasound2-dev libjack-jackd2-dev \
  libx11-dev libx11-xcb-dev libxcursor-dev libxext-dev libxfixes-dev \
  libxi-dev libxinerama-dev libxrandr-dev libxrender-dev \
  libxcb1-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev libxcb-icccm4-dev \
  libxkbcommon-dev libxkbcommon-x11-dev libgl1-mesa-dev

# Run DSP, preset, and zero-allocation audio-thread test suites
cargo test --release --all-features

# Build standalone desktop synthesizer (ALSA + MIDI + OpenGL)
cargo build --release --no-default-features --features standalone --bin mesh_acoustic_vst

# Bundle VST3 and CLAP plugins into target/bundled/
cargo xtask bundle mesh_acoustic_vst --release

./target/release/mesh_acoustic_vst
```

**Windows (MSVC)**

Requires **Visual Studio 2022** (*Desktop development with C++* workload) and [rustup](https://rustup.rs) (`stable-x86_64-pc-windows-msvc`):

```powershell
cargo test --release --all-features
cargo build --release --no-default-features --features standalone --bin mesh_acoustic_vst
cargo xtask bundle mesh_acoustic_vst --release
powershell -ExecutionPolicy Bypass -File scripts\package-windows.ps1 -Version 0.2.0
```

---

## Architecture & Physical Models

Every voice model in `src/dsp/` is a sample-accurate, real-time Rust port of Mesh's TypeScript/Worklet acoustic solvers (`windAcoustics.ts`, `stringAcoustics.ts`, `modalAudio.ts`, `solidAcoustics3D.ts`, and `modalAudioWorklet.ts`). What the web studio and this instrument share is the `.meshvst` preset contract: Mesh solves the 3D geometry and exports the physical parameters and 3D impulse response; `mesh_acoustic_vst` synthesizes 16-voice polyphonic audio with **zero heap allocations** on the real-time audio thread.

- **1D Conical TMM Wind Bore & Flap-Valve (`src/dsp/wind.rs`)**:
  - Solves exact 1D Conical Transfer-Matrix (Caussé et al. 1984) input impedance $Z_{\text{in}}(f)$ (or open-open flute admittance $Y_{\text{in}}(f)$) with Kirchhoff thermo-viscous boundary losses, Levine–Schwinger unflanged bell radiation (+ mute reactance), and Keefe complex tonehole shunt admittances.
  - Evaluates physical harmonics $H_1 \dots H_{28}$ weighted by bore impedance peaks across single/double reed, brass lip-reed, and turbulent air-jet flute exciters, followed by nonlinear $\tanh$ reed saturation and breath turbulence.
  - **Fletcher / Cullen Sub-Resonant Autonomous Flap-Valve**: When lip/membrane natural frequency drops well below the first bore resonance ($f_{\text{emb}} < 0.68\,f_{\text{bore},1}$), smoothly enters autonomous mucosal flap-valve synthesis — 26 band-limited Rosenberg asymmetric saw-pulse harmonics, an audio-rate FM-cross-modulated vowel-formant squelch filter (`320–1280 Hz`), lip flutter, and per-cycle puff-gated turbulence.
- **Helmholtz / Schelleng Bowed String & 3D Lutherie (`src/dsp/bowed.rs`)**:
  - Enforces the Schelleng (1973) bow-force wedge ($F_{\min} = 0.042\,Z_0 |v_{\text{bow}}| / \beta^2$, $F_{\max} = 4.6\,Z_0 |v_{\text{bow}}| / \beta$) separating airy *Flautando* surface skate, pure single-slip *Helmholtz* sawtooth lock, and *Raucous* multiple-slip over-pressure crunch.
  - Shapes 24 strictly band-limited harmonics by Cremer rosin corner-rounding, bow contact position $\beta$ node comb, *sul ponticello* / *sul tasto* tilt, and finite horsehair ribbon width $\operatorname{sinc}$.
  - Renders a **3-ribbon detuned Helmholtz ensemble** (`0.0`, `-3.6`, `+4.1` cents) with Schumacher stochastic rosin stick-slip flyback jitter and delayed left-hand vibrato bloom.
- **Legendre Rayleigh–Ritz Modal Percussion & Hertzian Strike (`src/dsp/modal.rs`)**:
  - Evaluates 12-basis Legendre polynomial spatial mode shapes $|\psi_m(\xi_{\text{hit}})|$ so sweeping the **Embouchure / Tone** macro knob (`-1.0` to `+1.0`) continuously moves the virtual mallet from bar center ($\xi = 0$, pure symmetric fundamental with odd/antisymmetric node suppression) to bar edge ($\xi = 0.95$, bright metallic/woody overtones).
  - Scales contact duration with velocity via Landau–Lifshitz / Rayleigh–Hertz two-body impact mechanics ($\tau_c \propto v_{\text{rel}}^{-0.2}$), applying half-sine Hertzian force rolloff and a Koss–Alfredson transient contact pulse.
- **Mersenne / Fletcher Soundbox-Coupled Plucked String (`src/dsp/modal.rs`, `src/preset.rs`)**:
  - Synthesizes stiff strings ($f_n = n f_0 \sqrt{1 + B n^2}$) weighted by pluck-position comb $|\sin(n\pi x_{\text{pluck}})|$, while keeping coupled Helmholtz cavity ($f_H$) and spruce top-plate modes (`fixed_body_mode = true`) anchored to the physical corpus geometry rather than transposing with MIDI pitch.
- **Zero-Latency UPOLS 3D Body Convolver (`src/dsp/convolver.rs`)**:
  - Convolves the stereo voice bus with Mesh's simulated 4096-tap 3D FDTD / Kirchhoff shell-and-cavity impulse response (`body_ir`, 85.3 ms @ 48 kHz, automatically resampled via 4-point Catmull–Rom interpolation with $\Delta t$ gain conservation across 44.1 / 48 / 96 / 192 kHz).
  - **Hybrid Uniform Partitioned Overlap-Save (UPOLS)**: Partition 0 (`taps 0..63`) runs as a 64-tap direct time-domain FIR for **0 samples of input-to-output latency**; Partitions `1..P-1` run via 128-point radix-2 FFT overlap-save, packing stereo $z[n] = x_L[n] + i\,x_R[n]$ into a **single complex FFT** (`Re = L`, `Im = R`) with dual-slot A/B click-free crossfading on preset swaps.
- **Studio Chamber FDN Reverb (`src/dsp/reverb.rs`)**:
  - Discrete asymmetric stereo early reflections (`11–46 ms`) feeding a 4-channel Householder Feedback Delay Network (~0.68 s tight studio room decay) with a `1850 Hz` presence EQ shelf.
- **Real-Time Audio-Thread Guarantees**:
  - Zero heap allocations and zero blocking locks inside `Plugin::process()` and the standalone `cpal` callback — enforced by `nih_plug`'s `assert_process_allocs` in debug builds and a custom `#[global_allocator]` allocation counter in release integration tests (`src/lib.rs`).

---

## Building from Source

### Prerequisites

| Platform | Toolchain & Packages |
|---|---|
| **Rust** | `1.80+` stable via [rustup](https://rustup.rs) (`cargo`, `rustc`, `clippy`) |
| **Linux** | GCC/Clang, `pkg-config`, ALSA (`libasound2-dev`), JACK headers (`libjack-jackd2-dev`), X11/XCB (`libx11-dev`, `libxcursor-dev`, `libxi-dev`, `libxrandr-dev`, `libxinerama-dev`, `libxcb1-dev`, `libxcb-render0-dev`, `libxcb-shape0-dev`, `libxcb-xfixes0-dev`, `libxcb-icccm4-dev`, `libxkbcommon-dev`), OpenGL (`libgl1-mesa-dev`) |
| **Windows** | Visual Studio 2022 (*Desktop development with C++* workload) + Windows 10/11 SDK |

### Cargo Features & Targets

| Command | Output | License Footprint |
|---|---|---|
| `cargo xtask bundle mesh_acoustic_vst --release` | `target/bundled/mesh_acoustic_vst.vst3` + `mesh_acoustic_vst.clap` | Dual `PPPL-1.0 OR GPL-3.0-or-later` (`vst3` default feature enabled) |
| `cargo xtask bundle mesh_acoustic_vst --release --no-default-features` | `target/bundled/mesh_acoustic_vst.clap` (CLAP only) | Pure `PPPL-1.0` (zero GPL dependencies) |
| `cargo build --release --no-default-features --features standalone --bin mesh_acoustic_vst` | `target/release/mesh_acoustic_vst[.exe]` | Pure `PPPL-1.0` (zero GPL dependencies) |

### WSL + Windows Dual-Tree Workflow

If your primary git checkout lives inside WSL (`~/physbox_vst`) while your DAW and audio hardware run on Windows:

1. Mirror the source tree onto the native NTFS filesystem (`C:\src\physbox_vst`) rather than building across `\\wsl$\...` — `cmd.exe`/MSVC linker invocations are dramatically faster on NTFS and avoid UNC working-directory pitfalls.
2. From PowerShell in `C:\src\physbox_vst` (or invoked non-interactively from WSL):
   ```bash
   /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe \
     -NoProfile -NonInteractive -InputFormat None -ExecutionPolicy Bypass \
     -Command "cd C:\src\physbox_vst; cargo test --release --all-features; cargo build --release --no-default-features --features standalone --bin mesh_acoustic_vst; cargo xtask bundle mesh_acoustic_vst --release" < /dev/null
   ```
3. Package the distributable archive:
   - **Linux**: `scripts/package-linux.sh --version 0.2.0` -> `dist/PhysBox-VST-0.2.0-linux-x86_64.tar.gz`
   - **Windows**: `powershell -ExecutionPolicy Bypass -File scripts\package-windows.ps1 -Version 0.2.0` -> `dist\PhysBox-VST-0.2.0-windows-x64.zip`

---

## Installing, Audio Setup & Controls

### Plugin Installation Paths

| Format | Windows | Linux |
|---|---|---|
| **VST3** | `C:\Program Files\Common Files\VST3\mesh_acoustic_vst.vst3` | `~/.vst3/mesh_acoustic_vst.vst3` |
| **CLAP** | `C:\Program Files\Common Files\CLAP\mesh_acoustic_vst.clap` | `~/.clap/mesh_acoustic_vst.clap` |
| **Standalone** | Run `mesh_acoustic_vst.exe` from any folder | Run `./mesh_acoustic_vst` from any folder |

> **Note on `.vst3` bundles**: `mesh_acoustic_vst.vst3` is a directory bundle (`Contents/x86_64-win/mesh_acoustic_vst.vst3` on Windows, `Contents/x86_64-linux/mesh_acoustic_vst.so` on Linux). Always copy the entire `mesh_acoustic_vst.vst3` folder into your VST3 directory.

### Standalone Audio Self-Test (`--probe-audio`) & Driver Notes

- **Diagnostic CLI probe**:
  ```bash
  ./mesh_acoustic_vst --probe-audio
  ```
  Opens the default system output device via `cpal`, triggers a live synthesized note, verifies non-zero audio callback frame delivery and finite peak levels, prints a structured report to stdout (plus `mesh_acoustic_vst_probe.log` beside the executable), and exits `0` on pass / `1` on error.
- **WASAPI Shared vs ASIO in DAWs**:
  - The **Standalone** app uses `cpal` (WASAPI shared mode on Windows, ALSA on Linux) at the device's native mix format (`44.1` / `48` / `96` kHz) with `BufferSize::Default`, so it shares audio cleanly with browsers, Mesh, and video players without taking exclusive hardware locks.
  - Inside a **DAW** (Reaper, Ableton Live, Bitwig, FL Studio, Cubase, Studio One), prefer **ASIO** (or **WASAPI Shared/Exclusive** at `128–256` samples) for ultra-low-latency MIDI performance.

### Computer QWERTY Piano & Macro Parameters

When playing in the Standalone app (or when the plugin editor has keyboard focus), the bottom audition strip maps two chromatic octaves across your computer keyboard alongside a 29-key clickable piano widget and octave transpose selector:

| Octave | Keys (`C` -> `C`) |
|---|---|
| **Lower Octave** (`+0..+12` semitones) | `Z` `S` `X` `D` `C` `V` `G` `B` `H` `N` `J` `M` `,` |
| **Upper Octave** (`+12..+24` semitones) | `Q` `2` `W` `3` `E` `R` `5` `T` `6` `Y` `7` `U` `I` |

All 8 macro knobs expose smoothed, sample-accurate DAW automation (`nih_plug` `FloatParam`s) and adapt to the active physical model:

| Parameter ID | Label | Physical Mapping |
|---|---|---|
| `master_gain` | **Master Gain** | Output trim (`-36 dB` to `+12 dB`, default `-1.0 dB`) |
| `breath_drive` | **Breath / Drive** | Blowing pressure kPa (Wind), bow velocity/force drive (Bowed), mallet strike velocity (Modal) |
| `embouchure_brightness` | **Embouchure / Tone** | Lip/reed frequency offset (Wind), bow bridge distance $\beta$ (Bowed), Legendre hit position $\xi_{\text{hit}}$ (Modal/Pluck) |
| `bell_damping` | **Bell / Sustain** | Bell cutoff & radiation (Wind), corpus resonance sustain (Bowed), modal decay $T_{60}$ scale (Modal/Pluck) |
| `vibrato_depth` | **Vibrato** | Breath/lip vibrato or left-hand string vibrato depth (`0%` – `100%`) |
| `reverb_mix` | **Studio Room** | Dry/wet blend into the early-reflection + Householder FDN studio chamber (`0%` – `100%`) |
| `attack_ms` | **Attack** | Exciter pressure / bow-contact attack time (`1 ms` – `500 ms`) |
| `release_ms` | **Release** | Breath tail / sympathetic string & damper release time (`8 ms` – `2500 ms`) |

---

## `.meshvst` Preset Schema v2 & Factory Bank

A `.meshvst` file is UTF-8 JSON (`version: 2`) exported directly from [Mesh](https://mesh.physbox.io) (and persisted verbatim inside DAW project state via `#[persist = "preset_json"]`, so moving a DAW session to another computer carries the custom 3D instrument, its simulation render, and its 3D impulse response with zero external broken file links):

```json
{
  "version": 2,
  "id": "cremonese_bowed_cello",
  "name": "4/4 Cremonese Violoncello (Duport Strad)",
  "category": "Bowed String (3D Lutherie)",
  "description": "Stradivarius 'Duport' 4/4 cello with 26.5 L corpus & 4096-tap 3D FIR.",
  "preview_png_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "instrument_kind": "bowed_string",
  "bowed": {
    "material": "gut",
    "length_m": 0.69,
    "diameter_mm": 1.38,
    "tension_n": 69.8,
    "open_fundamental_hz": 146.83,
    "wave_impedance_z0": 0.3713,
    "bow_beta": 0.094,
    "soundbox": { "has_hollow_cavity": true, "cavity_volume_litres": 26.5, "helmholtz_hz": 98.0, "top_plate_hz": 392.0, "body_mode_hz": 580.0, "radiation_gain": 1.35 }
  },
  "body_ir": {
    "sample_rate": 48000,
    "radiation_gain": 1.25,
    "signature": "duport_cello_fdtd_4096",
    "f32_base64": "..."
  }
}
```

- `instrument_kind`: `"wind_bore"`, `"bowed_string"`, `"modal_percussion"`, or `"plucked_string"` (accepts `camelCase` or `snake_case` field aliases from TypeScript exports).
- `preview_png_base64`: RGBA PNG snapshot of the 3D Mesh scene, decoded once off-thread and cached on the GPU texture atlas by content hash.
- `body_ir`: Optional 3D Vibro-Acoustic Impulse Response (`f32_base64` little-endian IEEE-754 floats, `wav_base64` 16-bit PCM / 32-bit float RIFF WAVE, or inline `samples` up to 4096 taps @ 48 kHz).

### Built-In Factory Presets (`presets/*.meshvst`)

All eight factory presets are compiled into the binary (`include_str!`) and also shipped alongside packaged builds in `presets/`:

| File | Instrument | Engine (`instrument_kind`) | 3D Body FIR | Acoustic Highlights |
|---|---|---|---|---|
| `01_grenadilla_clarinet.meshvst` | **Grenadilla Clarinet** | `wind_bore` (`reed`) | — | Cylindrical Grenadilla bore + flared bell & 4 silver toneholes; odd-harmonic chalumeau warmth |
| `02_spun_brass_cornet.meshvst` | **3-Valve Spun-Brass Cornet** | `wind_bore` (`brass_lip`) | — | Folded conical brass bore with Ø96 mm Bessel bell flare; cooperative whole-integer horn bloom |
| `03_silver_concert_flute.meshvst` | **Silver Boehm Concert Flute** | `wind_bore` (`flute_jet`) | — | Open-open sterling silver flute solved via admittance $Y_{\text{in}}(f)$ + parabolic headjoint |
| `04_cremonese_bowed_cello.meshvst` | **4/4 Cremonese Violoncello** | `bowed_string` | **4096 taps** | 'Duport' Stradivarius 26.5 L spruce/maple corpus ($f_H = 98\text{ Hz}$), Belgian bridge hill ($2.18\text{ kHz}$), Schelleng bow wedge |
| `05_rosewood_marimba.meshvst` | **Luthier Rosewood Marimba** | `modal_percussion` | — | Parabolic undercut Honduran rosewood bar (`1 : 4 : 9.2` arch) with 10-basis Legendre mode shapes $\psi_m(\xi)$ |
| `06_steel_carillon.meshvst` | **Brushed Steel Carillon** | `modal_percussion` | — | High-carbon Euler–Bernoulli free-free bars ($Q = 950$, `1 : 2.757 : 5.404 : 8.933` partials) |
| `07_soundbox_bronze_lyre.meshvst` | **80/20 Bronze Soundbox Lyre** | `plucked_string` | **4096 taps** | Phosphor-bronze string with Fletcher dispersion across a 2.52 L Alpine spruce soundbox ($f_H = 122.4\text{ Hz}$) |
| `08_whoopee_flatulophone.meshvst` | **Whoopee Cushion Flatulophone** | `wind_bore` (sub-resonant flap) | — | Fletcher autonomous mucosal flap-valve regime: 26 Rosenberg saw-pulse harmonics + sweeping vowel squelch |

---

## Repository Layout & CI/CD Pipeline

```text
src/
  lib.rs               nih_plug VST3 & CLAP entrypoints, sample-accurate sub-block automation, zero-alloc tests
  main.rs              Native eframe/glow standalone desktop window + `--probe-audio` CLI
  standalone_host.rs   Lock-free cpal WASAPI/ALSA audio host + midir hardware MIDI input bridge
  params.rs            8 smoothed DAW macro FloatParams, DAW state persistence, atomic DSP <-> GUI telemetry
  preset.rs            .meshvst v2 codec, PNG preview decoder, Catmull-Rom Body IR resampler, factory presets
  dsp/                 Real-time physical models: wind.rs, bowed.rs, modal.rs, convolver.rs, reverb.rs, biquad.rs
  editor/              Studio egui interface: 3D Mesh viewport card, impedance/modal plot, knobs, QWERTY piano
presets/               8 factory .meshvst instruments (with procedural 3D blueprint PNGs & 3D FDTD Body IRs)
xtask/                 nih_plug_xtask bundler (`cargo xtask bundle mesh_acoustic_vst --release`)
scripts/               Release packaging (`package-linux.sh`, `package-windows.ps1`, `sign-windows.ps1`)
.github/workflows/     CI & GCS release pipelines (`linux.yml`, `windows.yml`, `release.yml`)
```

### Continuous Integration & Releases

- **`linux.yml` & `windows.yml`**: Run on every push to `main` and every pull request (`ubuntu-22.04` and `windows-2022` with `Swatinem/rust-cache@v2`). Enforce `cargo clippy -D warnings` (both `--all-features` and GPL-free `--no-default-features --features standalone`), run the full release test suite, build the standalone binary and VST3/CLAP bundles, optionally Authenticode-sign Windows binaries, and verify the packaged `.tar.gz` / `.zip` archives.
- **`release.yml`**: Triggered on `v*` tags (e.g. `git tag v0.2.0 && git push origin v0.2.0`). Calls both platform workflows, computes SHA-256 checksums into `manifest.json`, authenticates to Google Cloud via **Workload Identity Federation** (no long-lived service account keys), uploads archives to `gs://physbox-downloads/vst/<version>/`, and publishes `gs://physbox-downloads/vst/manifest.json` (`Cache-Control: no-store`), where signed-in PhysBox users download them via `GET https://api.physbox.io/api/downloads?product=vst`.

---

## Licensing

PhysBox Acoustic VST is governed by the **PhysBox Permissive Public License (`PPPL-1.0`)** in [`LICENSE`](LICENSE), with an explicit **GNU GPLv3 (`GPL-3.0-or-later`) Dual-License Compatibility Grant** for VST3 builds (full text in [`LICENSE-GPL3`](LICENSE-GPL3)):

1. **100% Royalty-Free Musical & Audio Outputs (`PPPL-1.0` § 1–2)**: All music, audio recordings, synthesized stems, soundtracks, sample packs, sound design, live performances, and `.meshvst` presets created with PhysBox Acoustic VST belong completely to you for unrestricted commercial or non-commercial distribution.
2. **Standalone, CLAP & Core Engine (`PPPL-1.0`)**: The standalone desktop synthesizer (`mesh_acoustic_vst` / `.exe`), the CLAP plugin (`mesh_acoustic_vst.clap`), the DSP engine, GUI, and factory presets use exclusively permissive, non-copyleft dependencies (`nih_plug` under `ISC`; `clap-sys`, `eframe`, `egui`, `cpal`, `midir`, `serde`, and `image` under `MIT OR Apache-2.0`). Building with `--no-default-features` (for CLAP-only or `--features standalone`) produces binaries with zero GPL code under `PPPL-1.0`.
3. **VST3 Plugin Compatibility (`PPPL-1.0 OR GPL-3.0-or-later`)**: Enabling the default `vst3` Cargo feature links `vst3-sys` (`RustAudio/vst3-sys`, licensed under `GPL-3.0-or-later`). Accordingly, the source code in this repository and any `.vst3` binary built with the `vst3` feature are dual-licensed under `PPPL-1.0 OR GPL-3.0-or-later` at the recipient's option (see [`LICENSE`](LICENSE) § 5 and [`LICENSE-GPL3`](LICENSE-GPL3)).
