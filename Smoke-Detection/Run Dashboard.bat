@echo off
cd /d "%~dp0"
if not exist ".venv310\Scripts\python.exe" (
  echo Python environment is missing. Please run setup first.
  pause
  exit /b 1
)
".venv310\Scripts\python.exe" run_dashboard.py
if errorlevel 1 pause
