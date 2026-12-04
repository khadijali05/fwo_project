@echo off
cd /d "%~dp0"
set "PY=.venv310\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment is missing. Please run setup first.
  pause
  exit /b 1
)
"%PY%" run_dashboard.py
if errorlevel 1 pause
