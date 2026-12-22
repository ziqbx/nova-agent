@echo off
setlocal
chcp 936 >nul
cd /d "%~dp0"
title Nova - 安装语音识别

echo ============================================
echo   Nova - 安装语音识别依赖
echo ============================================
echo.

if not exist "requirements-voice.txt" (
  echo [错误] 当前文件夹里找不到 requirements-voice.txt。
  echo 请把本文件和 requirements-voice.txt 放在同一个文件夹里。
  echo.
  pause
  exit /b 1
)

set "PY="
where python >nul 2>nul
if not errorlevel 1 set "PY=python"
if not defined PY (
  where py >nul 2>nul
  if not errorlevel 1 set "PY=py"
)

if not defined PY (
  echo [错误] 没有找到 Python，请先安装 Python 3.10+。
  echo.
  pause
  exit /b 1
)

echo 正在安装语音识别依赖（体积较大，约 200MB+，请耐心等待）...
echo.
%PY% -m pip install faster-whisper
echo.

if errorlevel 1 (
  echo [提示] 安装失败。请改用官方源重试（清华镜像没有收录 faster-whisper）：
  echo   %PY% -m pip install faster-whisper -i https://pypi.org/simple
) else (
  echo [完成] 语音识别依赖安装完成。
  echo 现在双击 start.bat 启动，即可使用麦克风语音输入。
)
echo.
pause
