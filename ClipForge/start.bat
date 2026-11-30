@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 (
  echo ERROR: Cannot enter the ClipForge folder.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\pythonw.exe" (
  echo ERROR: ClipForge has not been installed.
  echo Run install.bat once, while connected to the internet.
  pause
  exit /b 1
)
if not exist "aifortt\whisper-small\model.bin" (
  echo ERROR: The local Whisper small model is missing.
  echo Run install.bat once while connected to the internet.
  pause
  exit /b 1
)

rem Enforce offline mode for every normal application launch.
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HUB_DISABLE_PROGRESS_BARS=1"

rem pythonw.exe runs without a console window. This window closes right away.
rem Startup errors are shown in a message box and saved to clipforge_error.log.
start "" ".venv\Scripts\pythonw.exe" "main.py"
exit /b 0
