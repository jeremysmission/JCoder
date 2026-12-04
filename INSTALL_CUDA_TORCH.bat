@REM === NON-PROGRAMMER GUIDE ===
@REM What this does: Replaces any CPU-only torch in the Forge .venv with the official CUDA-enabled build.
@REM When to run: Right after INSTALL_WORKSTATION.bat on any workstation with an NVIDIA GPU. Not for CPU-only machines.
@REM Operator view: Prints step 1/6 through 6/6. Success ends with [DONE]. Any failure ends with [FAIL] and exits nonzero.
@REM Prerequisites: .venv already exists (INSTALL_WORKSTATION.bat ran), nvidia-smi works, internet or proxy reaches download.pytorch.org.
@REM Inputs:  Repo-local .venv plus internet or proxy access to download.pytorch.org.
@REM Outputs: CUDA torch installed in .venv and a verification check against the detected GPU.
@REM ============================
@echo off
setlocal enabledelayedexpansion
title CorpusForge -- Install CUDA Torch (Workstation)
for /f "tokens=2 delims=:." %%A in ('chcp') do set "_PREV_CP=%%A"
set "_PREV_CP=%_PREV_CP: =%"
chcp 65001 >nul 2>&1

REM UTF-8 safety + pip defaults so corporate proxies and certs behave.
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "NO_PROXY=127.0.0.1,localhost"
set "no_proxy=127.0.0.1,localhost"
REM TRUSTED = extra hosts pip is allowed to fetch from without cert complaints.
set "TRUSTED=--trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --trusted-host download.pytorch.org"

REM Point at the repo-local .venv Python and pip so we never touch system Python.
set "PROJECT_ROOT=%~dp0"
set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
set "PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"
set "PIP=%PROJECT_ROOT%\.venv\Scripts\pip.exe"
set "CA_BUNDLE=%PROJECT_ROOT%\.venv\ca-bundle.pem"

if exist "%CA_BUNDLE%" (
    set "PIP_CERT=%CA_BUNDLE%"
    set "SSL_CERT_FILE=%CA_BUNDLE%"
    set "REQUESTS_CA_BUNDLE=%CA_BUNDLE%"
)

echo.
echo  ============================================================
echo    CorpusForge -- Install CUDA Torch For Workstations
echo.
echo    Purpose:
echo      - replace CPU-only torch with the official cu128 build
echo      - match the working HybridRAG3 Blackwell workstation lane
echo.
echo    Uses:
echo      torch==2.7.1 from https://download.pytorch.org/whl/cu128
echo.
echo    Why:
echo      Blackwell-class GPUs need the CUDA 12.8 wheel line.
echo      If CPU-only torch is already installed, pip may need
echo      --force-reinstall to replace it cleanly.
echo  ============================================================
echo.
echo  Proxy / pip state:
echo    HTTP_PROXY=%HTTP_PROXY%
echo    HTTPS_PROXY=%HTTPS_PROXY%
echo    NO_PROXY=%NO_PROXY%
if exist "%PROJECT_ROOT%\.venv\pip.ini" (
    echo    pip.ini=%PROJECT_ROOT%\.venv\pip.ini
) else (
    echo    pip.ini=missing - run INSTALL_WORKSTATION.bat if corporate proxy/cert handling is needed
)
if exist "%CA_BUNDLE%" (
    echo    PIP_CERT=%PIP_CERT%
) else (
    echo    ca-bundle=missing - run INSTALL_WORKSTATION.bat for full proxy hardening
)
echo.

if not exist "%PYTHON%" (
    echo  [FAIL] Python venv not found at:
    echo         %PYTHON%
    echo         Run INSTALL_WORKSTATION.bat first.
    goto :fail
)

echo  === Step 1/6: Python Runtime ===
for /f "usebackq delims=" %%I in (`"%PYTHON%" -c "import sys,struct; print(sys.version.split()[0]); print('cp%d%d'%%sys.version_info[:2]); print('64bit=' + str(struct.calcsize('P')*8==64))" 2^>nul`) do (
    echo  %%I
)
echo.

echo  === Step 2/6: pip Certificate Support ===
"%PIP%" show pip-system-certs >nul 2>&1
if !errorlevel! neq 0 (
    echo  Installing pip-system-certs...
    "%PIP%" install pip-system-certs %TRUSTED% 2>&1
)
if exist "%CA_BUNDLE%" (
    echo  [OK] CA bundle env vars set:
    echo       PIP_CERT=%PIP_CERT%
) else (
    echo  [WARN] .venv\ca-bundle.pem not found. Run INSTALL_WORKSTATION.bat for full proxy hardening.
)
echo  [OK] pip-system-certs check complete.
echo.

echo  === Step 3/6: NVIDIA GPU Check ===
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader 2>nul
if !errorlevel! neq 0 (
    echo  [FAIL] nvidia-smi not found or no NVIDIA GPU detected.
    goto :fail
)
echo  [OK] NVIDIA GPU detected.
echo.

REM Uninstall any previous torch/torchvision/torchaudio so the CUDA wheels land cleanly.
echo  === Step 4/6: Remove Existing Torch Packages ===
"%PIP%" uninstall torch torchvision torchaudio -y 2>nul
echo  [OK] Existing torch packages removed if present.
echo.

REM Install the CUDA 12.8 torch wheel (cu128). Blackwell-class GPUs need this wheel line.
echo  === Step 5/6: Install Official cu128 Torch ===
echo  Command:
echo    .venv\Scripts\pip.exe install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-deps %TRUSTED%
echo.
"%PIP%" install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-deps %TRUSTED%
if !errorlevel! neq 0 (
    echo.
    echo  [FAIL] CUDA torch install failed.
    echo.
    echo  This usually means one of these:
    echo    1. Corporate proxy is blocking download.pytorch.org
    echo    2. Python is not a supported Windows wheel tag
    echo    3. The wheel must be brought in manually
    echo.
    echo  Official sources:
    echo    https://pytorch.org/get-started/previous-versions/
    echo    https://download.pytorch.org/whl/cu128/torch/
    echo.
    echo  Manual fallback for Python 3.12 x64:
    echo    Direct browser URL:
    echo    https://download.pytorch.org/whl/cu128/torch/torch-2.7.1%%2Bcu128-cp312-cp312-win_amd64.whl
    echo    torch-2.7.1+cu128-cp312-cp312-win_amd64.whl
    echo.
    echo  If this machine already has a working HybridRAG torch install:
    echo    COPY_TORCH_FROM_EXISTING_HYBRIDRAG.bat
    echo.
    goto :fail
)
echo  [OK] CUDA torch installed.
echo.

REM Import torch and confirm CUDA is actually usable against the detected GPU.
echo  === Step 6/6: Verify CUDA ===
"%PYTHON%" -c "import torch; print('Version:', torch.__version__); print('CUDA built-in:', torch.version.cuda); print('Available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'); print('Compute capability:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'N/A')" 2>nul
if !errorlevel! neq 0 (
    echo  [FAIL] torch import or CUDA verification failed.
    goto :fail
)
"%PYTHON%" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>nul
if !errorlevel! neq 0 (
    echo.
    echo  [FAIL] torch installed but CUDA is not available.
    echo.
    echo  Check:
    echo    - NVIDIA driver version in nvidia-smi
    echo    - PyTorch cu128 wheel was installed, not CPU-only torch
    echo    - Blackwell systems should be on a CUDA 12.8-compatible driver
    goto :fail
)
"%PYTHON%" -c "import torch; arch_list=torch.cuda.get_arch_list(); cc=torch.cuda.get_device_capability(0); arch='sm_%d%d'%%cc; print('Torch arch list:', ','.join(arch_list)); print('Detected arch:', arch); raise SystemExit(0 if cc[0] < 12 or arch in arch_list else 1)" 2>nul
if !errorlevel! neq 0 (
    echo.
    echo  [FAIL] torch CUDA is available, but the wheel does not advertise the detected GPU architecture.
    echo.
    echo  For RTX 50-series / Blackwell, this usually means sm_120 is missing.
    echo  Install a PyTorch CUDA 12.8+ wheel that includes sm_120 support.
    goto :fail
)
echo.
echo  [DONE] CUDA torch is ready for CorpusForge.
echo.
echo  Next checks before an overnight ingest:
echo    INSTALL_WORKSTATION.bat
echo    PRECHECK_WORKSTATION_700GB.bat --config config\config.yaml
echo.
echo  The precheck verifies sentence_transformers, ONNX CUDAExecutionProvider,
echo  and the real CorpusForge embedding speed gate.
set "_EXITCODE=0"
goto :cleanup

:fail
set "_EXITCODE=1"

:cleanup
echo.
if not "!_EXITCODE!"=="0" (
    echo  Press any key to close.
    pause >nul
) else if /i not "%CORPUSFORGE_NO_PAUSE%"=="1" if /i not "%HYBRIDRAG_NO_PAUSE%"=="1" (
    echo  Closing in 20 seconds. Set CORPUSFORGE_NO_PAUSE=1 to skip.
    timeout /t 20 >nul
)
if defined _PREV_CP chcp %_PREV_CP% >nul 2>&1
endlocal & exit /b %_EXITCODE%
