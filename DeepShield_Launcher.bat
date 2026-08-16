@echo off
setlocal EnableExtensions

rem Launches the existing DeepShield Flask application from this project folder.
set "PROJECT_DIR=%~dp0"
set "PYTHON_EXE=%PROJECT_DIR%.venv\Scripts\python.exe"
set "HEALTH_URL=http://127.0.0.1:5000/health"
set "HOME_URL=http://127.0.0.1:5000/"
set "LOG_DIR=%PROJECT_DIR%logs"

if not exist "%PYTHON_EXE%" (
    echo.
    echo DeepShield could not start because its virtual environment was not found.
    echo Expected Python interpreter: %PYTHON_EXE%
    echo Create the environment and install dependencies before launching again.
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%run.py" (
    echo.
    echo DeepShield could not start because run.py was not found.
    echo Run this launcher from the DeepShield project folder.
    pause
    exit /b 1
)

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

powershell -NoProfile -ExecutionPolicy Bypass -Command "if (-not (Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue)) { Start-Process -FilePath '%PYTHON_EXE%' -ArgumentList '-m','flask','--app','run.py','run','--no-reload' -WorkingDirectory '%PROJECT_DIR%' -WindowStyle Hidden -RedirectStandardOutput '%LOG_DIR%\server-output.log' -RedirectStandardError '%LOG_DIR%\server-error.log' }"

if errorlevel 1 (
    echo.
    echo DeepShield could not start the local application process.
    echo Review logs\server-error.log for details.
    pause
    exit /b 1
)

for /L %%A in (1,1,15) do (
    powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing '%HEALTH_URL%' -TimeoutSec 2).StatusCode -eq 200 } catch { $false }" | findstr /I "True" >nul
    if not errorlevel 1 goto :server_ready
    timeout /t 1 /nobreak >nul
)

echo.
echo DeepShield did not become available at %HOME_URL%
echo Review logs\server-error.log for startup details.
pause
exit /b 1

:server_ready
start "" "%HOME_URL%"
echo DeepShield is running at %HOME_URL%
exit /b 0
