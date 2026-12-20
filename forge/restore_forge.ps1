# Restore the gitignored forge-src/ clone from the tracked overlay.
# See forge/RESTORE.md. Safe by default: refuses to overwrite an existing clone.
param(
    [switch]$Build,
    [string]$ForgeDir = "",
    [string]$Upstream = "https://github.com/pengx17/live2d-forge"
)
$ErrorActionPreference = "Stop"
$Lab = Split-Path -Parent $PSScriptRoot
if (-not $ForgeDir) { $ForgeDir = Join-Path $Lab "forge-src" }
$State = Get-Content (Join-Path $PSScriptRoot "FORGE-STATE.json") -Raw | ConvertFrom-Json
$Manifest = Get-Content (Join-Path $PSScriptRoot "MANIFEST.json") -Raw | ConvertFrom-Json
$Pin = $State.pinned_commit

if (Test-Path (Join-Path $ForgeDir ".git")) {
    Write-Host "forge-src already exists at $ForgeDir - not overwriting."
} else {
    Write-Host "cloning $Upstream at $Pin"
    git clone $Upstream $ForgeDir
    git -C $ForgeDir checkout $Pin
}
$Patch = Join-Path $PSScriptRoot "patches\0001-local-stage-and-qa.patch"
if ((Get-Item $Patch).Length -gt 0) {
    Write-Host "applying local patch"
    git -C $ForgeDir apply --3way --ignore-whitespace --whitespace=nowarn $Patch
    if ($LASTEXITCODE -ne 0) { throw "patch failed to apply" }
}
Write-Host "restoring archived assets"
foreach ($prop in $Manifest.files.PSObject.Properties) {
    $rel = $prop.Name -replace '/', '\'
    $src = Join-Path (Join-Path $PSScriptRoot "archive") $rel
    $dst = Join-Path $ForgeDir $rel
    New-Item -ItemType Directory -Force (Split-Path -Parent $dst) | Out-Null
    Copy-Item -Force $src $dst
}
Write-Host "verifying hashes"
$Bad = 0
foreach ($prop in $Manifest.files.PSObject.Properties) {
    $rel = $prop.Name -replace '/', '\'
    $p = Join-Path $ForgeDir $rel
    $h = (Get-FileHash $p -Algorithm SHA256).Hash.ToLower()
    if ($h -ne $prop.Value.sha256) { Write-Warning "hash mismatch: $rel"; $Bad++ }
}
if ($Bad -gt 0) { throw "$Bad archived files failed verification" }
if ($Build) {
    Write-Host "rebuilding binary (see BUILD.md for the Pion/MinGW toolchain)"
    Push-Location $ForgeDir
    try {
        if (Test-Path "scripts\build-forge.sh") { bash scripts/build-forge.sh } else { Write-Warning "no build script found" }
    } finally { Pop-Location }
}
Write-Host "forge restoration complete: $ForgeDir"
