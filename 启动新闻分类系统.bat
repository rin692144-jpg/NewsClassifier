@echo off
chcp 65001 >nul
title NewsClassifier
cd /d "%~dp0"

echo ========================================
echo     NewsClassifier 新闻分类系统
echo ========================================
echo.

rem 优先使用项目虚拟环境；不存在时回落到系统 Python（本项目实际以系统 Python 运行）
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    echo [错误] 未找到任何可用的 Python。
    echo 请安装 Python 3.10+ 后执行：pip install -r requirements.txt
    pause
    exit /b 1
)
rem 快速检查依赖是否齐全（只查模块是否存在，不真正 import）
"%PY%" -c "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in ('flask','torch','sklearn','numpy','jieba')) else 1)" 2>nul
if errorlevel 1 (
    echo [提示] 检测到依赖不完整，正在安装 requirements.txt ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络后重试。
        pause
        exit /b 1
    )
)

rem 自动选择一个空闲端口（从 8080 起），避免与其它占用 8080 的程序冲突
for /f %%p in ('"%PY%" -X utf8 web\free_port.py 8080') do set "PORT=%%p"
if not defined PORT set "PORT=8080"

set NC_ENABLE_INFERENCE=1

echo 正在启动本地网页服务...
echo 浏览器地址：http://127.0.0.1:%PORT%/demo.html
echo 使用期间请勿关闭此窗口。
echo.

start "" powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $r=Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:%PORT%/' -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:%PORT%/demo.html'; break } } catch {}; Start-Sleep -Seconds 1 }"

"%PY%" -X utf8 web/app.py --port %PORT%

echo.
echo 网页服务已停止。
pause
