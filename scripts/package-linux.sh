#!/usr/bin/env bash
# Stages and archives the Linux x86_64 Standalone, VST3, CLAP and factory presets.
#
# Usage:
#   scripts/package-linux.sh --version 0.2.0
#   scripts/package-linux.sh --version 0.2.0 --bin target/release/mesh_acoustic_vst --bundled-dir target/bundled

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

version=""
bin="target/release/mesh_acoustic_vst"
bundled_dir="target/bundled"

while [ $# -gt 0 ]; do
    case "$1" in
        --version)     version="$2";     shift 2 ;;
        --bin)         bin="$2";         shift 2 ;;
        --bundled-dir) bundled_dir="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -n "$version" ] || { echo "--version is required" >&2; exit 2; }
[ -x "$bin" ] || { echo "standalone executable not found at $bin" >&2; exit 1; }

vst3_src="$bundled_dir/mesh_acoustic_vst.vst3"
vst3_so="$vst3_src/Contents/x86_64-linux/mesh_acoustic_vst.so"
clap_src="$bundled_dir/mesh_acoustic_vst.clap"

[ -f "$vst3_so" ] || { echo "VST3 bundle shared object not found at $vst3_so" >&2; exit 1; }
[ -f "$clap_src" ] || { echo "CLAP plugin not found at $clap_src" >&2; exit 1; }

preset_count=$(find presets -maxdepth 1 -name '*.meshvst' | wc -l)
if [ "$preset_count" -lt 8 ]; then
    echo "expected at least 8 factory presets in presets/*.meshvst, found $preset_count" >&2
    exit 1
fi

pkg_name="PhysBox-VST-${version}-linux-x86_64"
stage="dist/${pkg_name}"
archive="dist/${pkg_name}.tar.gz"

rm -rf "$stage" "$archive"
mkdir -p "$stage/presets"

cp "$bin" "$stage/mesh_acoustic_vst"
chmod +x "$stage/mesh_acoustic_vst"
cp -r "$vst3_src" "$stage/mesh_acoustic_vst.vst3"
cp "$clap_src" "$stage/mesh_acoustic_vst.clap"
cp presets/*.meshvst "$stage/presets/"
[ -f LICENSE ]      && cp LICENSE      "$stage/LICENSE"
[ -f LICENSE-GPL3 ] && cp LICENSE-GPL3 "$stage/LICENSE-GPL3"

cat > "$stage/README.txt" <<EOF
PhysBox Acoustic VST v${version} (Linux x86_64)
====================================================================
Companion physical-modeling VST3, CLAP, and Standalone instrument for
Mesh (https://mesh.physbox.io).

Contents
--------
  mesh_acoustic_vst           Standalone desktop synthesizer (ALSA + X11/OpenGL)
  mesh_acoustic_vst.vst3/     VST3 instrument bundle (x86_64-linux)
  mesh_acoustic_vst.clap      CLAP instrument plugin (x86_64-linux)
  presets/*.meshvst           8 factory presets (also compiled into the plugin)
  LICENSE                     PhysBox Permissive Public License (PPPL-1.0)
  LICENSE-GPL3                GNU GPLv3 (applicable to VST3 builds)

Quick Install
-------------
  * Standalone:
      ./mesh_acoustic_vst
  * VST3 DAWs (Reaper, Bitwig Studio, Ardour, Carla, Renoise):
      mkdir -p ~/.vst3 && cp -r mesh_acoustic_vst.vst3 ~/.vst3/
  * CLAP DAWs (Reaper, Bitwig Studio, Ardour, Qtractor):
      mkdir -p ~/.clap && cp mesh_acoustic_vst.clap ~/.clap/

Audio Self-Test
---------------
  ./mesh_acoustic_vst --probe-audio
EOF

du -sh "$stage"
tar -C dist -czf "$archive" "$pkg_name"
ls -lh "$archive"
