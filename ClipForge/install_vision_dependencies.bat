@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo ClipForge virtual environment not found. Run install.bat first.
  pause
  exit /b 1
)
echo Installing local Vision runtime dependencies.
echo PyTorch can require a large download. For NVIDIA CUDA, use a matching PyTorch wheel.
".venv\Scripts\python.exe" -m pip install -r requirements-vision.txt
if errorlevel 1 (
  echo Vision dependencies installation failed.
  pause
  exit /b 1
)
echo Vision runtime dependencies installed.
pause
