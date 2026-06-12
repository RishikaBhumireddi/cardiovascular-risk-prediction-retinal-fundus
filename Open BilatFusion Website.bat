@echo off
setlocal

cd /d "%~dp0"
set "APP_URL=http://127.0.0.1:5000"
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

powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $response = Invoke-WebRequest -Uri '%APP_URL%' -UseBasicParsing -TimeoutSec 2; if ($response.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if errorlevel 1 (
    start "BilatFusion Server" cmd /k "cd /d ""%~dp0"" && ""%PYTHON_EXE%"" %PYTHON_ARGS% frontend\app.py"
    timeout /t 6 /nobreak >nul
)

start "" "%APP_URL%"
