@echo off
rem Location-independent: the repo root is the parent of this script's folder.
setlocal
set "JCODER_ROOT=%~dp0.."
set "JCODER_PY=%JCODER_ROOT%\.venv\Scripts\python.exe"
if not exist "%JCODER_PY%" set "JCODER_PY=python"
cd /d "%JCODER_ROOT%"
"%JCODER_PY%" "%~dp0weekly_knowledge_update.py" --latest
exit /b %ERRORLEVEL%
