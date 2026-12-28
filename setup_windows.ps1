# YT Commentary Studio — Windows setup for Kashan's GTX 1660 SUPER PC
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Write-Ok($msg) { Write-Host "    $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "    $msg" -ForegroundColor Yellow }

Write-Host "YT Commentary Studio setup" -ForegroundColor White
Write-Host "Target: Windows 10/11 · Ryzen 7 3700X · GTX 1660 SUPER 6 GB · 32 GB RAM"

Write-Step "Checking Python 3.10+"
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) { throw "Python was not found. Install Python 3.11 or 3.12 from python.org and re-run." }
$pyVersion = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ([version]$pyVersion -lt [version]"3.10") { throw "Python $pyVersion is too old. Need 3.10+." }
Write-Ok "Python $pyVersion"

Write-Step "Checking FFmpeg"
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
$ffprobe = Get-Command ffprobe -ErrorAction SilentlyContinue
if (-not $ffmpeg -or -not $ffprobe) {
    throw "FFmpeg/ffprobe not on PATH. Install a full build (gyan.dev or winget install Gyan.FFmpeg) and reopen PowerShell."
}
Write-Ok (& ffmpeg -version | Select-Object -First 1)

Write-Step "Checking NVIDIA driver / NVENC"
$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvsmi) {
    & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    Write-Ok "NVIDIA GPU detected. The studio will probe h264_nvenc at launch."
} else {
    Write-Warn "nvidia-smi not found. Renders will fall back to libx264 until the NVIDIA driver is installed."
}

Write-Step "Checking Ollama"
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Write-Warn "Ollama is not installed. Install from https://ollama.com then re-run this script to pull models."
} else {
    Write-Ok "Ollama found"
    try {
        ollama pull qwen3.5:4b
        Write-Ok "Pulled qwen3.5:4b"
        # Urdu, Hindi and other languages. About 7 GB.
        ollama pull gemma4:12b-it-qat
        Write-Ok "Pulled gemma4:12b-it-qat"
    } catch {
        Write-Warn "Could not pull Ollama models yet. Start Ollama and run: ollama pull qwen3.5:4b and ollama pull gemma4:12b-it-qat"
    }
}

Write-Step "Creating virtual environment"
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
$venvPython = Join-Path $Root ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
Write-Ok ".venv ready"

Write-Step "Installing core studio dependencies"
& $venvPython -m pip install -r requirements.txt

Write-Step "Installing CUDA PyTorch for GTX 1660 SUPER (Turing)"
try {
    & $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu124
} catch {
    Write-Warn "CUDA torch install failed; installing CPU torch so the pipeline still runs."
    & $venvPython -m pip install torch
}

Write-Step "Installing local ML extras (Whisper, Kokoro, Demucs)"
& $venvPython -m pip install -r requirements-ml.txt
try {
    & $venvPython -m pip install onnxruntime-gpu
} catch {
    Write-Warn "onnxruntime-gpu not installed; Kokoro will use CPU onnxruntime."
}

Write-Step "Downloading Kokoro voice weights"
& $venvPython scripts\download_models.py

Write-Step "Creating working folders"
New-Item -ItemType Directory -Force -Path "data\uploads","data\jobs","data\models","exports" | Out-Null

Write-Step "Running verification tests"
& $venvPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed. Fix the errors above before launching." }

Write-Step "Adding the app icon"
& (Join-Path $Root "scripts\create_shortcut.ps1")

Write-Host "`nSetup complete. Double-click YT Commentary Studio on your Desktop." -ForegroundColor Green
Write-Host "Studio URL: http://localhost:8000"
