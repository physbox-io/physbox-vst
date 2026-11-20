# Stages and zips the Windows Standalone, VST3, CLAP and factory presets.
#
# Signing runs separately through scripts/sign-windows.ps1 before packaging (or
# via -Sign when CERT_PFX_BASE64 is present) so the binaries inside the zip
# carry their Authenticode signatures.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\package-windows.ps1 -Version 0.2.0

param(
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$ExePath = 'target\release\mesh_acoustic_vst.exe',
    [string]$BundledDir = 'target\bundled',
    [switch]$Sign
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

Push-Location $root
try {
    $vst3Src = Join-Path $BundledDir 'mesh_acoustic_vst.vst3'
    $vst3Dll = Join-Path $vst3Src 'Contents\x86_64-win\mesh_acoustic_vst.vst3'
    $clapSrc = Join-Path $BundledDir 'mesh_acoustic_vst.clap'

    if (-not (Test-Path $ExePath)) { throw "Standalone executable not found at $ExePath" }
    if (-not (Test-Path $vst3Dll)) { throw "VST3 bundle binary not found at $vst3Dll" }
    if (-not (Test-Path $clapSrc)) { throw "CLAP plugin not found at $clapSrc" }

    $presetFiles = Get-ChildItem -Path 'presets\*.meshvst'
    if ($presetFiles.Count -lt 8) {
        throw "Expected at least 8 factory presets in presets\*.meshvst, found $($presetFiles.Count)"
    }

    $stage = 'dist\PhysBox-VST'
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
    New-Item -ItemType Directory -Force -Path "$stage\presets" | Out-Null

    Copy-Item $ExePath "$stage\mesh_acoustic_vst.exe" -Force
    Copy-Item $vst3Src "$stage\mesh_acoustic_vst.vst3" -Recurse -Force
    Copy-Item $clapSrc "$stage\mesh_acoustic_vst.clap" -Force
    Copy-Item 'presets\*.meshvst' "$stage\presets\" -Force
    if (Test-Path 'LICENSE')      { Copy-Item 'LICENSE'      "$stage\LICENSE.txt"      -Force }
    if (Test-Path 'LICENSE-GPL3') { Copy-Item 'LICENSE-GPL3' "$stage\LICENSE-GPL3.txt" -Force }

    $readmeText = @"
PhysBox Acoustic VST v$Version (Windows x64)
====================================================================
Companion physical-modeling VST3, CLAP, and Standalone instrument for
Mesh (https://mesh.physbox.io).

Contents
--------
  mesh_acoustic_vst.exe       Standalone desktop synthesizer (WASAPI + MIDI)
  mesh_acoustic_vst.vst3\     VST3 instrument bundle (64-bit Windows)
  mesh_acoustic_vst.clap      CLAP instrument plugin (64-bit Windows)
  presets\*.meshvst           8 factory presets (also compiled into the plugin)
  LICENSE.txt                 PhysBox Permissive Public License (PPPL-1.0)
  LICENSE-GPL3.txt            GNU GPLv3 (applicable to VST3 builds)

Quick Install
-------------
  * Standalone: Run mesh_acoustic_vst.exe directly — no installation needed.
  * VST3 DAWs (Ableton Live, Reaper, Cubase, FL Studio, Studio One, Bitwig):
      Copy the entire folder `mesh_acoustic_vst.vst3` into:
      C:\Program Files\Common Files\VST3\
  * CLAP DAWs (Reaper, Bitwig Studio, FL Studio, MultitrackStudio):
      Copy `mesh_acoustic_vst.clap` into:
      C:\Program Files\Common Files\CLAP\

Loading Custom Presets from Mesh
--------------------------------
  Export any 3D wind bore, bowed string, modal percussion bar, or coupled
  soundbox scene from https://mesh.physbox.io as a `.meshvst` file, then
  click "Load .meshvst..." inside the synthesizer header.

Audio Self-Test (Troubleshooting)
---------------------------------
  Run `.\mesh_acoustic_vst.exe --probe-audio` from PowerShell to verify your
  default Windows WASAPI output device and inspect `mesh_acoustic_vst_probe.log`.
"@
    [IO.File]::WriteAllText((Join-Path $stage 'README.txt'), ($readmeText -replace "`r?`n", "`r`n"), [Text.Encoding]::UTF8)

    if ($Sign) {
        & (Join-Path $PSScriptRoot 'sign-windows.ps1') -Targets @(
            "$stage\mesh_acoustic_vst.exe",
            "$stage\mesh_acoustic_vst.clap",
            "$stage\mesh_acoustic_vst.vst3\Contents\x86_64-win\mesh_acoustic_vst.vst3"
        )
    }

    Get-ChildItem -Recurse $stage | Where-Object { -not $_.PSIsContainer } |
        Measure-Object -Property Length -Sum |
        ForEach-Object { Write-Host ("Staged {0:N1} MB across {1} files" -f ($_.Sum / 1MB), $_.Count) }

    $zip = "dist\PhysBox-VST-$Version-windows-x64.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Compress-Archive -Path "$stage\*" -DestinationPath $zip
    Write-Host "-> $zip"
}
finally {
    Pop-Location
}
