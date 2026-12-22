@echo off
setlocal
chcp 936 >nul
cd /d "%~dp0"
title Nova 环境诊断

echo ============================================
echo   Nova 环境诊断报告
echo ============================================
echo.
echo [当前目录] %CD%
echo.

echo ---- 1. 必需文件检查 ----
for %%F in (run.py app.py agent_skeleton.py subjects.py asr.py index.html) do call :chk "%%F"
echo.

echo ---- 2. Python 检查 ----
set "PY="
where python >nul 2>nul
if not errorlevel 1 set "PY=python"
if not defined PY (
  where py >nul 2>nul
  if not errorlevel 1 set "PY=py"
)
if not defined PY (
  echo   [缺失] 没有找到 Python，请先安装 Python 3.10+
  goto :port
)
echo   [OK]   Python 命令 = %PY%
%PY% --version
echo.

echo ---- 3. 核心依赖检查 ----
%PY% -c "import importlib.util as u; print('   [OK]   fastapi' if u.find_spec('fastapi') else '   [缺失] fastapi')"
%PY% -c "import importlib.util as u; print('   [OK]   uvicorn' if u.find_spec('uvicorn') else '   [缺失] uvicorn')"
%PY% -c "import importlib.util as u; print('   [OK]   sse_starlette' if u.find_spec('sse_starlette') else '   [缺失] sse_starlette')"
echo.

:port
echo ---- 4. 端口 8000 检查 ----
netstat -ano | findstr ":8000" | findstr "LISTENING" >nul
if errorlevel 1 (echo   [空闲] 端口 8000 目前没有程序在监听) else (echo   [占用] 端口 8000 已被占用，见下：)
netstat -ano | findstr ":8000"
echo.
echo ============================================
echo   诊断结束。请把以上全部内容截图发回。
echo ============================================
echo.
pause
exit /b 0

:chk
if exist "%~1" (echo   [OK]   %~1) else (echo   [缺失] %~1)
goto :eof
