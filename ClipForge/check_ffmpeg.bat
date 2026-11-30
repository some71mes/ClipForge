@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 (
  echo ERROR: Cannot enter the ClipForge folder.
  goto :failed
)

echo === Checking FFmpeg and FFprobe ===
where ffmpeg.exe >nul 2>nul
if errorlevel 1 (
  echo ERROR: ffmpeg.exe was not found in PATH.
  goto :failed
)
where ffprobe.exe >nul 2>nul
if errorlevel 1 (
  echo ERROR: ffprobe.exe was not found in PATH.
  goto :failed
)

ffmpeg -version >nul 2>nul
if errorlevel 1 (
  echo ERROR: ffmpeg.exe was found but cannot be started.
  goto :failed
)
ffprobe -version >nul 2>nul
if errorlevel 1 (
  echo ERROR: ffprobe.exe was found but cannot be started.
  goto :failed
)

echo FFmpeg and FFprobe are installed and working.
if /I not "%~1"=="--no-pause" pause
exit /b 0

:failed
echo.
echo Install FFmpeg, add its bin folder to the system PATH, and reopen the terminal.
if /I not "%~1"=="--no-pause" pause
exit /b 1
