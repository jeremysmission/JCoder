@echo off
setlocal EnableExtensions

rem JCoder GUI launcher.
rem   gui_launch.bat             start the GUI
rem   gui_launch.bat --dry-run   show what would be started, start nothing
rem   gui_launch.bat --harness   run the GUI/CLI parity smoke test
rem
rem The embedding model shares the machine with the chat model.  When NVIDIA
rem GPUs are present this picks the least busy one and shows only that card
rem to JCoder, so embedding does not land on the card the chat model is
rem using.  With no NVIDIA GPU (or no nvidia-smi) nothing is restricted and
rem embedding runs on CPU or through an embedding server.

cd /d "%~dp0"

set "GPU_INDEX="
for /f "usebackq delims=" %%I in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $rows = @(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null); if (-not $rows) { exit 1 }; $gpus = foreach ($row in $rows) { $parts = $row -split ',\s*'; if ($parts.Count -lt 3) { continue }; [pscustomobject]@{ Index = [int]$parts[0]; Util = [int]$parts[1]; Memory = [int]$parts[2] } }; if (-not $gpus) { exit 1 }; ($gpus | Sort-Object Util, Memory, Index | Select-Object -First 1 -ExpandProperty Index)" 2^>nul`) do (
    set "GPU_INDEX=%%I"
)

if not defined GPU_INDEX goto no_gpu
set "JCODER_GPU_PHYSICAL=%GPU_INDEX%"
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
set "CUDA_VISIBLE_DEVICES=%GPU_INDEX%"
rem Only one card is visible, so it is cuda:0 inside JCoder.  The embedder
rem still checks that the card has free memory before loading onto it.
if not defined JCODER_EMBED_DEVICE set "JCODER_EMBED_DEVICE=cuda:0"
goto gpu_done
:no_gpu
set "JCODER_GPU_PHYSICAL=none"
:gpu_done

set "PYTHON_EXE=python.exe"
set "PYTHONW_EXE=pythonw.exe"
if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if exist ".venv\Scripts\pythonw.exe" set "PYTHONW_EXE=%CD%\.venv\Scripts\pythonw.exe"

if /i "%~1"=="--dry-run" (
    echo repo_root=%CD%
    echo selected_gpu_physical=%JCODER_GPU_PHYSICAL%
    echo cuda_visible_devices=%CUDA_VISIBLE_DEVICES%
    echo embed_device=%JCODER_EMBED_DEVICE%
    echo command="%PYTHONW_EXE%" -m gui.app
    exit /b 0
)

if /i "%~1"=="--harness" (
    "%PYTHON_EXE%" -m pytest tests/test_gui_cli_parity_harness.py::test_real_harness_smoke_tracks_gui_parity
    exit /b %ERRORLEVEL%
)

rem pythonw has no console: without this check a missing package makes the
rem GUI fail to appear with no message at all.
"%PYTHON_EXE%" -c "import tkinter, click, rich, yaml, httpx" 2>nul
if errorlevel 1 (
    echo JCoder GUI cannot start: Python or a required package is missing.
    echo.
    echo   Interpreter: %PYTHON_EXE%
    echo   Fix:         "%PYTHON_EXE%" -m pip install -r requirements.txt
    echo.
    "%PYTHON_EXE%" -c "import tkinter, click, rich, yaml, httpx"
    pause
    exit /b 1
)

title JCoder GUI [GPU %JCODER_GPU_PHYSICAL%]
start "" "%PYTHONW_EXE%" -m gui.app
exit /b 0
