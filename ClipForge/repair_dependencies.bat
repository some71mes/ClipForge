@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 (
  echo ERROR: Cannot enter the ClipForge folder.
  pause
  exit /b 1
)

echo ======================================
echo      ClipForge dependency repair
echo ======================================
echo.
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Python environment not found.
  echo Run install.bat first.
  pause
  exit /b 1
)

echo [1/2] Installing a PyAV version compatible with faster-whisper...
".venv\Scripts\python.exe" -m pip install --only-binary=:all: "av>=11,<19"
if errorlevel 1 goto :error

echo.
echo [2/2] Verifying audio dependencies...
".venv\Scripts\python.exe" -c "import av, faster_whisper; v=av.__version__; print('faster-whisper:', faster_whisper.__version__ if hasattr(faster_whisper,'__version__') else 'installed'); print('PyAV:',v); raise SystemExit(0 if 11 <= int(v.split('.')[0]) < 19 else 1)"
if errorlevel 1 goto :error

echo.
echo ======================================
echo REPAIR COMPLETE
echo You can now run start.bat.
echo Your local Whisper model was not changed.
echo ======================================
pause
exit /b 0

:error
echo.
echo REPAIR FAILED. Check the error above.
echo Make sure the computer is connected to the internet while PyAV is being repaired.
pause
exit /b 1
