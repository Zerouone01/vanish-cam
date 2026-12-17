@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ==================================================
echo   VanishCam - Windows 1-Click Setup
echo ==================================================
echo.

REM Find Python 3.12 or 3.11 (recommended for MediaPipe wheels)
set "PY="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
    if not defined PY py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11"
    if not defined PY py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
)
if not defined PY (
    where python >nul 2>&1 && set "PY=python"
)

if not defined PY (
    echo [ERROR] Python 3.11 or 3.12 was not found!
    echo Please install Python 3.12 from https://www.python.org/downloads/
    echo (Check "Add Python to PATH" during installation) and run this script again.
    pause
    exit /b 1
)

echo [1/4] Creating virtual environment (.venv)...
%PY% -m venv .venv
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create .venv.
    pause
    exit /b 1
)

echo [2/4] Installing Python dependencies...
call .venv\Scripts\python.exe -m pip install --upgrade pip
call .venv\Scripts\pip.exe install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] pip install failed. Make sure you use Python 3.11 or 3.12.
    pause
    exit /b 1
)

echo [3/4] Downloading official MediaPipe AI models (~27 MB)...
call .venv\Scripts\python.exe download_models.py
if %errorlevel% neq 0 (
    echo [ERROR] Failed to download MediaPipe models.
    pause
    exit /b 1
)

echo [4/4] Generating all 15 sound effects (sfx/)...
call .venv\Scripts\python.exe -c "import build_assets; build_assets.build_sfx()"
call .venv\Scripts\python.exe build_vfx_sfx.py
call .venv\Scripts\python.exe build_vfx_sfx_v5.py

echo.
echo ==================================================
echo   DONE! Double-click run_windows.bat to start!
echo   Tip: Install OBS Studio to get "OBS Virtual Camera"
echo   inside Discord / Zoom (no need to keep OBS open).
echo ==================================================
pause
