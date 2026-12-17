@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  call Setup.cmd
  if errorlevel 1 exit /b 1
)
echo Rebuilding results in the separate reproduction folder.
echo 1 - CPU    2 - Intel GPU
choice /C 12 /N /M "Choose 1 or 2: "
if errorlevel 2 goto gpu
".venv\Scripts\python.exe" -u src\run_all.py
goto done
:gpu
".venv\Scripts\python.exe" -m pip install -r requirements-intel.txt
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u src\run_all.py --gpu
:done
if errorlevel 1 echo The run stopped. See the message above. Run again to resume.
pause
