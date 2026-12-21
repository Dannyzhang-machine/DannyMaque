param([string]$Python = '', [string]$OfflineMahjongSource = '')
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$botDir = Join-Path $taskRoot 'mjai_bot\example'
$venv = Join-Path $botDir '.ChiShu\venv'
if (!$Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
$env:UV_CACHE_DIR = Join-Path $taskRoot 'runtime\uv-cache'
$env:PYTHONUTF8 = '1'
$venvPython = Join-Path $venv 'Scripts\python.exe'
if (!(Test-Path -LiteralPath $venvPython)) {
    & $Python -m venv --system-site-packages $venv
    if ($LASTEXITCODE) { throw 'Failed to create Python environment.' }
}
if ($OfflineMahjongSource) {
    $packagePath = Join-Path $OfflineMahjongSource 'mahjong'
    if (!(Test-Path -LiteralPath $packagePath)) { throw 'Offline mahjong package is missing.' }
    if (!(Test-Path -LiteralPath (Join-Path $venv 'Lib\site-packages\mahjong'))) {
        Copy-Item -LiteralPath $packagePath -Destination (Join-Path $venv 'Lib\site-packages\mahjong') -Recurse
        Get-ChildItem -LiteralPath $OfflineMahjongSource -Directory -Filter 'mahjong-*.dist-info' | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $venv 'Lib\site-packages') -Recurse
        }
    }
} else {
    & $venvPython -m pip install 'mahjong>=1.2,<2'
    if ($LASTEXITCODE) { throw 'mahjong install failed; specify -OfflineMahjongSource for an existing installation.' }
}
# OpenVINO runs the model on the Intel NPU / iGPU / CPU. Optional: without it
# the bot falls back to PyTorch. Installed only into this bot venv.
& $venvPython -m pip install 'openvino>=2025.1'
if ($LASTEXITCODE) { Write-Warning 'openvino install failed; NPU/iGPU inference will be unavailable and the bot falls back to PyTorch.' }
Push-Location $taskRoot
try {
    & $venvPython -c "import sys,torch,numpy,mahjong,importlib.util; sys.path.insert(0,'mjai_bot/example'); import libriichi; print('Model environment ready:',sys.version.split()[0],torch.__version__,'CUDA:',torch.cuda.is_available()); print('obs_shape(v4):',libriichi.consts.obs_shape(4),'actions:',libriichi.consts.ACTION_SPACE); print('OpenVINO:', importlib.util.find_spec('openvino') is not None)"
    if ($LASTEXITCODE) { throw 'Torch/numpy/mahjong/libriichi import failed. Install torch and numpy for the chosen Python first.' }
    $projectStat = Get-Item -LiteralPath (Join-Path $botDir 'pyproject.toml')
    $lockStat = Get-Item -LiteralPath (Join-Path $botDir 'uv.lock')
    $projectMtime = ([DateTimeOffset]$projectStat.LastWriteTimeUtc).ToUnixTimeSeconds()
    $lockMtime = ([DateTimeOffset]$lockStat.LastWriteTimeUtc).ToUnixTimeSeconds()
    $stamp = 'v1|{0}:{1}|{2}:{3}' -f $projectMtime,$projectStat.Length,$lockMtime,$lockStat.Length
    [IO.File]::WriteAllText((Join-Path $botDir '.ChiShu\synced.stamp'),$stamp)
} finally { Pop-Location }
