@echo off
setlocal
chcp 936 >nul
set "PYTHONIOENCODING=gbk"
set "PYTHONUTF8=0"
cd /d "%~dp0"
title Nova 通话版 · 启动

echo ============================================
echo    Nova 通话版 · 一键启动
echo ============================================
echo.

if not exist "run.py" (
  echo [错误] 当前目录找不到 run.py，请确认本脚本与 run.py / app.py / index.html 在同一文件夹。
  pause
  exit /b 1
)

echo [1/2] 正在定位可用的 Python（优先选择已装好依赖的解释器）...
set "PY="
set "P314=%LOCALAPPDATA%\Programs\Python\Python314\python.exe"

rem 1) 首选：项目已知解释器 Python 3.14（已装 fastapi / uvicorn / 语音依赖）
if not defined PY if exist "%P314%" (
  "%P314%" -c "import fastapi, uvicorn" >nul 2>nul
  if not errorlevel 1 set PY="%P314%"
)

rem 2) 其次：py 启动器指向的解释器（带依赖时）
if not defined PY (
  py -c "import fastapi, uvicorn" >nul 2>nul
  if not errorlevel 1 set PY=py
)

rem 3) 再次：PATH 上的 python（带依赖时）
if not defined PY (
  python -c "import fastapi, uvicorn" >nul 2>nul
  if not errorlevel 1 set PY=python
)

rem 4) 兜底：只要是个能跑的 Python 就用（run.py 会自行安装核心依赖）
if not defined PY if exist "%P314%" set PY="%P314%"
if not defined PY (
  python -c "import sys" >nul 2>nul
  if not errorlevel 1 set PY=python
)
if not defined PY (
  py -c "import sys" >nul 2>nul
  if not errorlevel 1 set PY=py
)

if not defined PY (
  echo   [失败] 没有找到真正可用的 Python（可能被应用商店占位程序占用）。
  echo   请在 设置-应用-高级应用设置-应用执行别名 中关闭 python.exe / python3.exe，
  echo   或安装 Python 3.10+ 并勾选 Add Python to PATH。
  pause
  exit /b 1
)

echo   已选中解释器: %PY%
%PY% --version
echo.

echo [2/2] 启动服务（默认 http://127.0.0.1:8000，就绪后自动打开浏览器）...
echo       提示：通话需要麦克风权限；首次会加载语音模型，请稍候。
echo.
%PY% run.py

echo.
echo [Nova] 服务已停止。
pause
