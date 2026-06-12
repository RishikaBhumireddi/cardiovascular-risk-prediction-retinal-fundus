@echo off
setlocal
cd /d "%~dp0"
title BilatFusion Training
set "PYTHON_EXE=C:\Python313\python.exe"
set "PYTHON_ARGS="

if not exist "%PYTHON_EXE%" set "PYTHON_EXE="
if not defined PYTHON_EXE for %%I in (python.exe) do if not defined PYTHON_EXE set "PYTHON_EXE=%%~$PATH:I"
if not defined PYTHON_EXE for %%I in (py.exe) do if not defined PYTHON_EXE if not "%%~$PATH:I"=="" (
    set "PYTHON_EXE=%%~$PATH:I"
    set "PYTHON_ARGS=-3"
)
if not defined PYTHON_EXE (
    echo Python could not be found. Install Python 3.13 or add Python to PATH.
    pause
    exit /b 1
)

echo Starting upgraded BilatFusion training...
echo Live batch and epoch updates will appear in this window.
echo This run uses the full local dataset, extracted retinal structure features, seed 42, and early stopping with a 30-epoch cap.
echo.
"%PYTHON_EXE%" %PYTHON_ARGS% -u -B src\train.py --epochs 30 --seed 42 --resume --skip-data-prep
echo.
echo Training ended. Press any key to close this window.
pause >nul
