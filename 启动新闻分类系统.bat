@echo off
setlocal
chcp 65001 >nul
title NewsClassifier
cd /d "%~dp0"

echo ========================================
echo     NewsClassifier
echo ========================================
echo.

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    echo [ERROR] Python 3.10+ was not found.
    echo Install Python, then run: pip install -r requirements.txt
    pause
    exit /b 1
)

rem Check that required modules exist without importing them.
"%PY%" -c "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in ('flask','torch','sklearn','numpy','jieba')) else 1)" 2>nul
if errorlevel 1 (
    echo [INFO] Installing missing dependencies from requirements.txt ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. Check your network and retry.
        pause
        exit /b 1
    )
)

rem Pick a free port starting at 8080.
for /f %%p in ('"%PY%" -X utf8 web\free_port.py 8080') do set "PORT=%%p"
if not defined PORT set "PORT=8080"
set NC_ENABLE_INFERENCE=1

echo Starting the local web service ...
echo Demo URL: http://127.0.0.1:%PORT%/demo.html
echo Keep this window open while using the demo.
echo.

if /i "%~1"=="--no-browser" goto run_server
start "" powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $r=Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:%PORT%/' -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:%PORT%/demo.html'; break } } catch {}; Start-Sleep -Seconds 1 }"

:run_server
"%PY%" -X utf8 web\app.py --port %PORT%

echo.
echo Web service stopped.
pause
