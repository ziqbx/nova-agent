# -*- coding: utf-8 -*-
"""
Nova 温柔离线版 · 一键启动脚本

作用：
  1) 自动安装「核心依赖」（fastapi / uvicorn / sse-starlette ...，体积小、安装快）
  2) （可选）检测语音识别依赖 faster-whisper，没装也不影响启动，只提示安装方法
  3) 启动后端服务 http://127.0.0.1:8000，并自动打开浏览器

用法：
  python run.py               # 普通启动（核心依赖）
  python run.py --with-voice  # 顺带安装语音识别依赖后再启动
  或双击 start.bat

说明：
  - 优先读取同目录下的 requirements.txt / requirements-voice.txt；
    若这两个文件缺失，则自动改用脚本内置的依赖清单，保证仍能启动。
  - 浏览器会在「服务真正可访问」之后才打开，避免开太早显示「无法访问」。
  - 语音识别必须通过后端访问页面（http://127.0.0.1:8000），
    不要直接双击 index.html —— 那样是 file:// 模式，连不上后端。
"""

import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.getenv("PORT", "8000"))
URL = f"http://127.0.0.1:{PORT}"

# 用于判断核心依赖是否已安装
CORE_MODULES = ("fastapi", "uvicorn", "sse_starlette")
# requirements 文件缺失时的内置兜底清单
CORE_PKGS = ["fastapi", "sse-starlette", "uvicorn", "apscheduler", "openai", "numpy"]
VOICE_PKGS = ["faster-whisper"]


def _has(mod: str) -> bool:
    """判断某个模块是否已安装（不真正导入，避免副作用）。"""
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def _pip_install(args) -> int:
    """调用当前解释器的 pip 安装。"""
    return subprocess.run([sys.executable, "-m", "pip", "install", *args]).returncode


def _install(rel_file: str, fallback_pkgs) -> int:
    """优先用同目录下的 requirements 文件；找不到就用内置包名列表。"""
    req = os.path.join(HERE, rel_file)
    if os.path.isfile(req):
        return _pip_install(["-r", req])
    print(f"      未找到 {rel_file}，改用内置依赖列表安装。")
    return _pip_install(fallback_pkgs)


def _pause(msg: str = "按回车退出...") -> None:
    try:
        input(msg)
    except EOFError:
        pass


def _port_in_use(port: int) -> bool:
    """检测端口是否已被占用。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _open_when_ready(timeout: float = 120.0) -> None:
    """轮询直到服务真正可访问，再打开浏览器（避免开太早显示「无法访问」）。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(URL, timeout=2) as resp:
                if resp.status == 200:
                    print(f"      服务已就绪，正在打开浏览器 {URL}")
                    webbrowser.open(URL)
                    return
        except Exception:
            pass
        time.sleep(0.5)
    print(f"      [提示] 等待服务就绪超时，请手动在浏览器打开 {URL}")
    webbrowser.open(URL)


def main() -> int:
    os.chdir(HERE)
    print("=" * 52)
    print("  Nova 温柔离线版 · 一键启动")
    print("=" * 52)

    # ---------- 0/3 端口占用检查 ----------
    if _port_in_use(PORT):
        print(f"[警告] 端口 {PORT} 已被占用，可能已经有一个 Nova 在运行。")
        print(f"       请先关闭旧的黑色窗口，或直接访问 {URL}")
        print("       若确认要重新启动，请先结束占用该端口的程序。")
        _pause()
        return 1

    # ---------- 1/3 核心依赖 ----------
    missing = [m for m in CORE_MODULES if not _has(m)]
    if missing:
        print(f"[1/3] 首次运行，正在安装核心依赖（{', '.join(missing)}）...")
        print("      体积很小，通常几十秒即可完成，请耐心等待。")
        if _install("requirements.txt", CORE_PKGS) != 0:
            print("\n[错误] 核心依赖安装失败。")
            print("请检查：1) 已安装 Python 3.10+ 并勾选 Add Python to PATH")
            print("        2) 网络可访问 pypi（必要时换国内镜像）")
            print("        3) 可手动执行： python -m pip install fastapi sse-starlette uvicorn")
            _pause()
            return 1
    else:
        print("[1/3] 核心依赖已就绪。")

    # ---------- 2/3 语音依赖（可选，不阻塞） ----------
    want_voice = "--with-voice" in sys.argv
    if _has("faster_whisper"):
        print("[2/3] 语音识别依赖已就绪（麦克风可用）。")
    elif want_voice:
        print("[2/3] 正在安装语音识别依赖（体积较大，请耐心等待）...")
        if _install("requirements-voice.txt", VOICE_PKGS) != 0:
            print("      [提示] 语音依赖安装失败，不影响文字对话，将继续启动。")
        else:
            print("      语音识别依赖安装完成。")
    else:
        print("[2/3] 语音识别依赖未安装 —— 不影响文字对话。")
        print("      想用麦克风语音输入时，双击「安装语音识别.bat」。")

    # ---------- 3/3 启动服务 ----------
    print(f"\n[3/3] 启动后端 {URL} ...")
    print("      正在等待服务就绪，就绪后会自动打开浏览器。")
    print("      服务运行中，按 Ctrl+C 停止。\n")
    threading.Thread(target=_open_when_ready, daemon=True).start()
    try:
        subprocess.run([
            sys.executable, "-m", "uvicorn", "app:app",
            "--host", "127.0.0.1", "--port", str(PORT),
        ])
    except KeyboardInterrupt:
        print("\n已停止。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
