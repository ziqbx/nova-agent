@echo off
setlocal
chcp 936 >nul
cd /d "%~dp0"
title Nova - 预下载语音模型

echo ============================================
echo    Nova 语音识别模型 - 预下载
echo ============================================
echo.
echo 将从国内镜像 hf-mirror.com 下载 whisper 语音模型
echo 首次下载约 460MB，需要几分钟，请保持网络畅通...
echo 下载完成后，语音输入即可直接使用（不必再等待）。
echo.

rem ---- 定位真正可用的 Python（跳过"应用商店假 python"）----
set "PY="
python -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=python"
if not defined PY (
  py -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PY=py"
)
if not defined PY (
  if exist "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PY=%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
  )
)
if not defined PY (
  echo [错误] 没有找到可用的 Python，请先安装 Python 3.10+ 并勾选 Add Python to PATH。
  echo.
  pause
  exit /b 1
)
echo   使用解释器: %PY%
echo.

rem ---- 先确保依赖已装（没装则自动装）----
"%PY%" -c "import faster_whisper" >nul 2>nul
if errorlevel 1 (
  echo [提示] 未检测到 faster-whisper，正在安装（约 200MB+）...
  "%PY%" -m pip install faster-whisper
  if errorlevel 1 (
    echo [错误] 依赖安装失败，请改用官方源重试：
    echo   %PY% -m pip install faster-whisper -i https://pypi.org/simple
    echo.
    pause
    exit /b 1
  )
)

rem ---- 下载并加载模型（asr.py 已内置镜像与符号链接修复）----
set HF_ENDPOINT=https://hf-mirror.com
"%PY%" -c "import asr,sys; r=asr.get_asr().warmup(); print(r); sys.exit(0 if r['ok'] else 1)"
if errorlevel 1 (
  echo.
  echo [错误] 模型下载或加载失败，请检查网络后重试。
  echo 若反复失败，可尝试修改 .env 中的 HF_ENDPOINT。
  echo.
  pause
  exit /b 1
)
echo.
echo [完成] 语音模型已就绪，现在可以正常使用麦克风语音输入了。
echo.
pause
