# 构建 Rust 扩展 mjvalue_rs（Windows 本机）。在 training/value 目录执行：
#   powershell -ExecutionPolicy Bypass -File scripts/build_rust.ps1
# 使用已有的 Rust 工具链（~/.cargo/bin）和当前 python；不安装任何东西。
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$cargo = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
if (-not (Test-Path $cargo)) { throw "没有找到 $cargo" }
$env:PYO3_PYTHON = (Get-Command python).Source
Push-Location mjvalue_rs
& $cargo build --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo build 失败" }
Pop-Location
Copy-Item mjvalue_rs\target\release\mjvalue_rs.dll mjvalue\mjvalue_rs.pyd -Force
python -c "import sys; sys.path.insert(0, '.'); from mjvalue import load_ext; e = load_ext(); print('mjvalue_rs ready', e.OBS_SHAPE)"
