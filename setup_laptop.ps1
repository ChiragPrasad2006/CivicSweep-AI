<#
.SYNOPSIS
    Idempotent one-command bootstrapper for CivicSweep-AI on a Windows RTX 4050 (6 GB) + Ryzen 7 laptop.

.DESCRIPTION
    1. Verifies Python 3.10-3.12, Node.js, and NVIDIA GPU (nvidia-smi).
    2. Creates .venv\ (if missing), installs CUDA PyTorch + torchvision, then requirements.txt.
    3. Pre-downloads yolo26s-pose.pt and yolo26n.pt into models/baselines/.
    4. Triggers a 1-time CPU PaddleOCR model cache warmup so zero weights download at the venue.
    5. Runs npm install + npm run build inside frontend/.
    6. Runs a CUDA + import + Stage 1/2 model load smoke test and prints READY FOR STAGE.
#>
[CmdletBinding()]
param(
    [string]$CudaIndex = 'cu126',
    [switch]$SkipFrontend
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $RepoRoot

Write-Host ''
Write-Host '  CivicSweep-AI  |  RTX 4050 Laptop Bootstrapper' -ForegroundColor Cyan
Write-Host "  Repo: $RepoRoot"
Write-Host ''

# ---------------------------------------------------------------------------
# 1. Verify Python 3.10-3.12, Node.js, and nvidia-smi
# ---------------------------------------------------------------------------
function Find-SupportedPython {
    $candidates = @(
        @('py', '-3.10'),
        @('py', '-3.11'),
        @('py', '-3.12'),
        @('python')
    )
    foreach ($cand in $candidates) {
        $exe = $cand[0]
        $extra = if ($cand.Length -gt 1) { $cand[1..($cand.Length - 1)] } else { @() }
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            $ver = & $exe @extra -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver -match '^3\.(10|11|12)\.') {
                return @{ Exe = $exe; Args = $extra; Version = $ver.Trim() }
            }
        } catch {}
    }
    return $null
}

$pyInfo = Find-SupportedPython
if ($null -eq $pyInfo) {
    Write-Error 'Python 3.10, 3.11, or 3.12 is required. Install Python 3.10/3.11 from python.org and re-run.'
    exit 1
}
Write-Host "  [OK] Python $($pyInfo.Version) ($($pyInfo.Exe) $($pyInfo.Args -join ' '))" -ForegroundColor Green

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Error 'Node.js (v18+) is required. Install Node.js LTS from nodejs.org and re-run.'
    exit 1
}
$nodeVer = (& node --version).Trim()
Write-Host "  [OK] Node.js $nodeVer" -ForegroundColor Green

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Warning 'nvidia-smi not found on PATH; GPU check skipped (CPU fallback still works).'
} else {
    $gpuLine = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | Select-Object -First 1)
    Write-Host "  [OK] GPU: $gpuLine" -ForegroundColor Green
}

# ---------------------------------------------------------------------------
# 2. Create .venv\ and install CUDA PyTorch + requirements.txt
# ---------------------------------------------------------------------------
$VenvDir = Join-Path $RepoRoot '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
if (-not (Test-Path $VenvPython)) {
    Write-Host '  Creating .venv\ ...' -ForegroundColor Yellow
    & $pyInfo.Exe @($pyInfo.Args) -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create .venv' }
} else {
    Write-Host '  [OK] Existing .venv\ found.' -ForegroundColor DarkGray
}

Write-Host '  Upgrading pip...' -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade pip wheel setuptools
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }

# Install CUDA PyTorch first if missing or CPU-only.
$hasCudaTorch = $false
try {
    $probe = & $VenvPython -c "import torch; print('1' if torch.cuda.is_available() else '0')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $probe.Trim() -eq '1') { $hasCudaTorch = $true }
} catch {}

if (-not $hasCudaTorch) {
    Write-Host "  Installing PyTorch CUDA ($CudaIndex)..." -ForegroundColor Yellow
    & $VenvPython -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$CudaIndex"
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch CUDA install failed' }
} else {
    Write-Host '  [OK] CUDA PyTorch already installed.' -ForegroundColor Green
}

Write-Host '  Installing requirements.txt (CPU paddlepaddle, Ultralytics, FastAPI, OR-Tools)...' -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade-strategy only-if-needed -r (Join-Path $RepoRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'requirements.txt install failed' }

# ---------------------------------------------------------------------------
# 3. Pre-download baseline YOLO weights + PaddleOCR cache warmup
# ---------------------------------------------------------------------------
Write-Host '  Pre-downloading baseline YOLO weights into models\baselines\...' -ForegroundColor Yellow
$baselineCode = @"
from pathlib import Path
from ultralytics import YOLO

base_dir = Path('models/baselines')
base_dir.mkdir(parents=True, exist_ok=True)
for name in ('yolo26s-pose.pt', 'yolo26n.pt'):
    target = base_dir / name
    if not target.exists():
        print(f'Downloading {target}...')
        YOLO(str(target))
    else:
        print(f'[OK] Cached: {target}')
"@
$baselineCode | & $VenvPython -
if ($LASTEXITCODE -ne 0) { throw 'YOLO baseline download failed' }

Write-Host '  Warming up CPU PaddleOCR cache (1-time model download)...' -ForegroundColor Yellow
$ocrWarmupCode = @"
import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
import torch  # noqa: F401 - Windows DLL order
import cv2
import numpy as np
from vision.stage2.plate_ocr import PlateOCR

ocr = PlateOCR()
blank = np.full((96, 240, 3), 255, dtype=np.uint8)
cv2.putText(blank, 'KA01AB1234', (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
res = ocr.read(blank, source_crop='setup_warmup')
print('[OK] PaddleOCR cached; sample read:', res.formatted_text or res.normalized_text)
"@
$ocrWarmupCode | & $VenvPython -
if ($LASTEXITCODE -ne 0) { throw 'PaddleOCR cache warmup failed' }

# ---------------------------------------------------------------------------
# 4. Frontend npm install + production build
# ---------------------------------------------------------------------------
if (-not $SkipFrontend) {
    $FrontendDir = Join-Path $RepoRoot 'frontend'
    Push-Location $FrontendDir
    try {
        Write-Host '  Installing frontend npm dependencies...' -ForegroundColor Yellow
        & npm.cmd install
        if ($LASTEXITCODE -ne 0) { throw 'npm install failed' }

        Write-Host '  Building frontend production bundle...' -ForegroundColor Yellow
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'npm run build failed' }
    } finally {
        Pop-Location
    }
}

# ---------------------------------------------------------------------------
# 5. Final CUDA + import smoke test
# ---------------------------------------------------------------------------
Write-Host '  Running CUDA + import smoke test...' -ForegroundColor Yellow
$smokeCode = @"
import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
import torch
import fastapi, uvicorn, ortools, cv2, httpx, websockets
from ultralytics import YOLO
from backend.app import create_app

assert torch.cuda.is_available(), 'CUDA is NOT available in PyTorch!'
dev_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f'[OK] PyTorch {torch.__version__} | GPU: {dev_name} ({vram_gb:.1f} GB VRAM)')
for w in ('models/baselines/yolo26s-pose.pt', 'models/baselines/yolo26n.pt', 'models/trained/waste_yolo26s.pt', 'models/trained/plates_yolo26n.pt'):
    assert os.path.exists(w), f'Missing weight: {w}'
print('[OK] All 4 YOLO weights verified.')
"@
$smokeCode | & $VenvPython -
if ($LASTEXITCODE -ne 0) { throw 'Smoke test failed' }

Write-Host ''
Write-Host '  ==========================================' -ForegroundColor Green
Write-Host '   READY FOR STAGE' -ForegroundColor Green
Write-Host '  ==========================================' -ForegroundColor Green
Write-Host '  Next:' -ForegroundColor Cyan
Write-Host '   Terminal 1: .\start_civicsweep.ps1'
Write-Host '   Terminal 2: .\.venv\Scripts\python.exe -m demo.live_stage_controller --api-url http://127.0.0.1:8000 --warmup'
Write-Host ''
