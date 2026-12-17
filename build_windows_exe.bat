@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Please run setup_windows.bat first!
    pause
    exit /b 1
)

echo [1/2] Installing PyInstaller...
call .venv\Scripts\pip.exe install pyinstaller

echo [2/2] Building standalone dist\VanishCam\VanishCam.exe ...
call .venv\Scripts\pyinstaller.exe ^
  --noconfirm --clean --onedir --windowed ^
  --name VanishCam ^
  --add-data "assets;assets" ^
  --add-data "models;models" ^
  --add-data "sfx;sfx" ^
  --collect-all mediapipe ^
  --collect-all pyvirtualcam ^
  --collect-all glcontext ^
  --collect-all moderngl ^
  --hidden-import PIL.ImageTk ^
  --hidden-import winsound ^
  --hidden-import vanish_cam ^
  launcher_win.py

if %errorlevel% neq 0 (
    echo [ERROR] Build failed!
    pause
    exit /b 1
)

echo.
echo [OK] Built dist\VanishCam\VanishCam.exe !
echo Zip the entire dist\VanishCam folder to share with friends.
pause
