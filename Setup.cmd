@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Ready. Open Run Live Demo.cmd to test your own photo.
pause
exit /b 0
:fail
echo Setup failed. Check your Python 3.13 installation and internet connection.
pause
exit /b 1
