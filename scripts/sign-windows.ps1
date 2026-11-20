# Authenticode-signs the files it is given, or does nothing at all when no
# certificate is configured - forks and PRs have no secrets and must still
# build. Unsigned binaries trip SmartScreen on first run.
#
# The certificate comes from the environment, not the command line, so it never
# reaches a process listing or a log: CERT_PFX_BASE64 and CERT_PASSWORD.
#
# Usage:
#   powershell -File scripts\sign-windows.ps1 -Targets 'a.exe','b.clap','c.vst3'

param([Parameter(Mandatory = $true)][string[]]$Targets)

$ErrorActionPreference = 'Stop'

if (-not $env:CERT_PFX_BASE64) {
    Write-Host "No signing certificate configured - skipping."
    exit 0
}

# No ternary here: that is PowerShell 7 syntax and this has to run under
# Windows PowerShell 5.1 as well.
$tempDir = $env:RUNNER_TEMP
if (-not $tempDir) { $tempDir = $env:TEMP }
$pfx = Join-Path $tempDir 'cert.pfx'
[IO.File]::WriteAllBytes($pfx, [Convert]::FromBase64String($env:CERT_PFX_BASE64))
try {
    $signtool = Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe' |
                Sort-Object FullName | Select-Object -Last 1
    if (-not $signtool) { throw "signtool.exe not found" }
    foreach ($target in $Targets) {
        if (-not (Test-Path $target)) { throw "Sign target not found: $target" }
        & $signtool.FullName sign /f $pfx /p $env:CERT_PASSWORD `
            /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 $target
        if ($LASTEXITCODE -ne 0) { throw "signtool failed on $target" }
    }
}
finally {
    Remove-Item $pfx -Force -ErrorAction SilentlyContinue
}
