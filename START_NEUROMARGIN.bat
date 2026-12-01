@echo off
setlocal
cd /d "%~dp0"
title NeuroMargin - CVXOPT SVM and Quantum PCA

echo ============================================================
echo       NEUROMARGIN - CVXOPT SVM + SIGNAL PROCESSING + QPCA
echo ============================================================

if not exist ".venv\Scripts\python.exe" (
    echo [SETUP] Creating Python 3.13 virtual environment...
    py -3.13 -m venv .venv
    if errorlevel 1 goto :error
)

".venv\Scripts\python.exe" scripts\bootstrap.py
if errorlevel 1 goto :error

goto :end

:error
echo.
echo NeuroMargin stopped because a setup, training, or dashboard step failed.
echo Your existing data and virtual environment have not been deleted.
pause
exit /b 1

:end
endlocal
