@echo off
setlocal EnableExtensions

rem Detach JCoder: it will not contact any model server until attached again.
rem   jcoder_detach.bat
rem
rem JCoder is only a client of the model server: this never starts, stops or
rem changes Strata or any other server.

cd /d "%~dp0"
set "PYTHON_EXE=python.exe"
if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"

"%PYTHON_EXE%" main.py detach %*
set "RESULT=%ERRORLEVEL%"

rem Keep the window open when this file was double-clicked.
echo %CMDCMDLINE% | findstr /i /c:"/c" >nul && pause
exit /b %RESULT%
