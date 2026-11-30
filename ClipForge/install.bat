@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 (
  echo ERROR: Cannot enter the application folder.
  echo Extract the project to a normal folder, for example C:\ClipForge.
  goto :error
)

echo ======================================
echo          ClipForge first setup
echo ======================================
echo.

echo [1/4] Checking FFmpeg and FFprobe...
call "%~dp0check_ffmpeg.bat" --no-pause
if errorlevel 1 goto :ffmpeg_error

echo.
echo [2/4] Looking for supported Python (3.10 - 3.12)...
set "PYTHON_EXE="
set "PYTHON_ARGS="

rem Prefer the Python Launcher so the required version is selected explicitly.
call :test_python "py" "-3.12"
call :test_python "py" "-3.11"
call :test_python "py" "-3.10"

rem Fall back to Python commands in PATH. The version is checked before use.
call :test_python "python" ""
call :test_python "python3" ""
call :test_python "python3.12" ""

rem Also check the standard per-user and all-users Python 3.12 install folders.
if defined LocalAppData call :test_python "%LocalAppData%\Programs\Python\Python312\python.exe" ""
if defined ProgramFiles call :test_python "%ProgramFiles%\Python312\python.exe" ""
if defined ProgramFiles(x86) call :test_python "%ProgramFiles(x86)%\Python312\python.exe" ""
call :test_python "C:\Python312\python.exe" ""

if not defined PYTHON_EXE (
  echo ERROR: Python 3.10, 3.11 or 3.12 was not detected.
  echo.
  echo The Python Launcher is optional with this updated installer.
  echo Please open a NEW Command Prompt and run:
  echo   python --version
  echo   py -0p
  echo If Python 3.12 is installed but neither command works, run the Python installer again,
  echo choose Modify, and enable Add python.exe to PATH or install the Python Launcher.
  goto :error
)

"%PYTHON_EXE%" %PYTHON_ARGS% --version

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,13) else 1)" >nul 2>nul
  if errorlevel 1 (
    echo Existing virtual environment uses an unsupported Python version. Recreating it...
    rmdir /s /q ".venv"
  )
)
if not exist ".venv\Scripts\python.exe" (
  "%PYTHON_EXE%" %PYTHON_ARGS% -m venv ".venv"
  if errorlevel 1 goto :error
)

echo.
echo [3/4] Installing Python dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 goto :error

echo.
echo Checking faster-whisper and compatible PyAV version...
".venv\Scripts\python.exe" -c "import av, faster_whisper; v=av.__version__; print('faster-whisper:', faster_whisper.__version__ if hasattr(faster_whisper,'__version__') else 'installed'); print('PyAV:',v); raise SystemExit(0 if 11 <= int(v.split('.')[0]) < 19 else 1)"
if errorlevel 1 goto :pyav_error

echo.
echo [4/4] Installing and verifying Whisper small (one-time download)...
".venv\Scripts\python.exe" "main.py" --install-whisper
if errorlevel 1 goto :error

echo.
echo ======================================
echo SETUP COMPLETE
echo Whisper is saved in: aifortt\whisper-small
echo Run start.bat to use ClipForge offline.
echo ======================================
pause
exit /b 0

:pyav_error
echo.
echo ERROR: PyAV is incompatible with faster-whisper.
echo The required version is PyAV 11.x - 18.x.
echo Close ClipForge and run repair_dependencies.bat.
echo The local Whisper model will be kept; it will not be downloaded again.
goto :error

:ffmpeg_error
echo.
echo Setup cannot continue until FFmpeg and FFprobe are available in PATH.
echo See README.md for installation instructions.
goto :error

:error
echo.
echo SETUP FAILED. Read the error above and correct the problem.
echo Run install.bat again after fixing it. A completed local Whisper model will not be downloaded again.
pause
exit /b 1

:test_python
if defined PYTHON_EXE exit /b 0
set "CANDIDATE_EXE=%~1"
set "CANDIDATE_ARGS=%~2"
if not defined CANDIDATE_EXE exit /b 0
"%CANDIDATE_EXE%" %CANDIDATE_ARGS% --version >nul 2>nul
if errorlevel 1 exit /b 0
"%CANDIDATE_EXE%" %CANDIDATE_ARGS% -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,13) else 1)" >nul 2>nul
if errorlevel 1 exit /b 0
set "PYTHON_EXE=%CANDIDATE_EXE%"
set "PYTHON_ARGS=%CANDIDATE_ARGS%"
exit /b 0
