@echo off
setlocal EnableExtensions

rem Attach JCoder to a model server (default: the last one, or the first one running).
rem   jcoder_attach.bat            jcoder_attach.bat strata            jcoder_attach.bat http://127.0.0.1:8080/v1
rem
rem JCoder is only a client of the model server: this never starts, stops or
rem changes Strata or any other server.

cd /d "%~dp0"
set "PYTHON_EXE=python.exe"
if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"

"%PYTHON_EXE%" main.py attach %*
set "RESULT=%ERRORLEVEL%"

rem Keep the window open when this file was double-clicked.
echo %CMDCMDLINE% | findstr /i /c:"/c" >nul && pause
exit /b %RESULT%
