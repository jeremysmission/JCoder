# JCODER QLORA DEPENDENCIES INSTALLER
# Run from anywhere:  scripts\install_qlora_deps.ps1 [-VenvPath <dir>]
# Creates a SEPARATE venv so we don't pollute JCoder's main .venv
# Venv location: -VenvPath, else $env:JCODER_QLORA_VENV, else C:\QLoRA_Training\.venv

param(
    [string]$VenvPath = $(if ($env:JCODER_QLORA_VENV) { $env:JCODER_QLORA_VENV } else { "C:\QLoRA_Training\.venv" })
)

$ErrorActionPreference = "Stop"

# "Stop" does not stop on a failing native command (python, pip): without
# this check a failed install scrolled past and the script printed DONE.
function Assert-LastExit([string]$What) {
    if ($LASTEXITCODE -ne 0) {
        throw "$What failed (exit code $LASTEXITCODE)"
    }
}

Write-Host "`n=== STEP 1: Create QLoRA venv ===" -ForegroundColor Cyan
if (-not (Test-Path $VenvPath)) {
    python -m venv $VenvPath
    Assert-LastExit "python -m venv"
    Write-Host "Created venv at $VenvPath"
} else {
    Write-Host "Venv already exists at $VenvPath"
}

# Activate
& "$VenvPath\Scripts\Activate.ps1"

Write-Host "`n=== STEP 2: Install PyTorch (CUDA 12.4) ===" -ForegroundColor Cyan
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
Assert-LastExit "pip install torch"

Write-Host "`n=== STEP 3: Install Unsloth ===" -ForegroundColor Cyan
pip install unsloth
Assert-LastExit "pip install unsloth"

Write-Host "`n=== STEP 4: Install TRL + Transformers ===" -ForegroundColor Cyan
pip install trl transformers datasets pyyaml accelerate bitsandbytes
Assert-LastExit "pip install trl/transformers"

Write-Host "`n=== STEP 5: Verify ===" -ForegroundColor Cyan
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
Assert-LastExit "PyTorch import check"
python -c "import unsloth; print(f'Unsloth {unsloth.__version__}')"
Assert-LastExit "Unsloth import check"

Write-Host "`n=== STEP 6: Set environment variables ===" -ForegroundColor Cyan
Write-Host "Add these to your session before training:"
Write-Host '  $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"'
Write-Host '  $env:CUDA_VISIBLE_DEVICES = "0"'

Write-Host "`n=== DONE ===" -ForegroundColor Green
Write-Host "To run the smoke test:"
Write-Host '  $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"'
Write-Host '  $env:CUDA_VISIBLE_DEVICES = "0"'
$SmokeTest = Join-Path $PSScriptRoot "smoke_test_qlora.py"
Write-Host "  $(Join-Path $VenvPath 'Scripts\python.exe') $SmokeTest"
