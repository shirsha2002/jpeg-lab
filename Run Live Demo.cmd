@echo off
setlocal
cd /d "%~dp0"
title JPEG Lab - close this window to end the local session
if not exist ".venv\Scripts\python.exe" (
  call Setup.cmd
  if errorlevel 1 exit /b 1
)
echo Loading ResNet-18 and DeiT-Tiny. Your browser will open automatically.
echo Keep this window open while you use the demo.
".venv\Scripts\python.exe" -u src\demo.py --serve
if errorlevel 1 pause
