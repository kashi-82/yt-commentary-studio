@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment missing. Run setup_windows.ps1 first.
  pause
  exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo FFmpeg is not on PATH. Install FFmpeg and reopen this window.
  pause
  exit /b 1
)

echo Starting YT Commentary Studio at http://localhost:8000
start "" http://localhost:8000
".venv\Scripts\python.exe" -m studio
pause
