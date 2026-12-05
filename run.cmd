@echo off
setlocal
cd /d "%~dp0"
set "ASL_PYTHON=%LOCALAPPDATA%\BCG586-ASL\venv\Scripts\python.exe"
if not exist "%ASL_PYTHON%" (
    echo Run setup.ps1 first. See README.md for Windows setup.
    pause
    exit /b 1
)
if "%~1"=="" (
    "%ASL_PYTHON%" app.py
) else (
    "%ASL_PYTHON%" %*
)
if errorlevel 1 (
    echo The command failed. See the error above.
    if "%~1"=="" pause
    exit /b 1
)
