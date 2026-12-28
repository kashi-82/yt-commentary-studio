@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo First setup. This downloads several GB and can take a while.
  powershell -NoProfile -ExecutionPolicy Bypass -File setup_windows.ps1
  if errorlevel 1 goto failed
)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\create_shortcut.ps1
if errorlevel 1 goto failed
echo.
echo Done. Double-click "YT Commentary Studio" on your Desktop to open it.
pause
exit /b 0
:failed
echo.
echo Setup did not finish. The reason is above.
pause
exit /b 1
