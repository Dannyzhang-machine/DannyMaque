# Build the Rust extension mjvalue_rs on Windows.
# Prerequisite: run `python scripts/setup_engine.py` from the repository root first.
# Usage (from utils/value):
#   powershell -ExecutionPolicy Bypass -File scripts/build_rust.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
if ($cargoCmd) {
    $cargo = $cargoCmd.Source
} else {
    $cargo = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
}
if (-not (Test-Path $cargo)) { throw "cargo not found; install Rust >= 1.85 via https://rustup.rs" }
$repoRoot = (Resolve-Path (Join-Path (Get-Location) "..\..")).Path
$libriichiCargo = Join-Path $repoRoot "external\libriichi\Cargo.toml"
if (-not (Test-Path $libriichiCargo)) {
    throw "Missing $libriichiCargo. Run 'python scripts/setup_engine.py' from the repository root first."
}
$env:PYO3_PYTHON = (Get-Command python).Source
Push-Location mjvalue_rs
& $cargo build --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo build failed" }
Pop-Location
Copy-Item mjvalue_rs\target\release\mjvalue_rs.dll mjvalue\mjvalue_rs.pyd -Force
python -c "import sys; sys.path.insert(0, '.'); from mjvalue import load_ext; e = load_ext(); print('mjvalue_rs ready:', e.OBS_SHAPE)"
