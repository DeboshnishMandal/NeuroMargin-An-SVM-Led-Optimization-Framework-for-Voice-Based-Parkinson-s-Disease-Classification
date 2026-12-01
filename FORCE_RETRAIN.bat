@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run START_NEUROMARGIN.bat first.
  pause
  exit /b 1
)
set NEUROMARGIN_FORCE_RETRAIN=1
".venv\Scripts\python.exe" scripts\bootstrap.py
if errorlevel 1 pause
endlocal
