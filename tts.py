"""
Nova 通话模式 · 后端语音合成（TTS）模块（可选增强）

定位
----
默认情况下，前端使用【浏览器内置语音合成】（Web Speech API）——零依赖、可离线、
Windows 自带中文音色。本模块只在装了 edge-tts 时，提供更自然的中文音色（联网）。
未安装 edge-tts 时 status().ready = False，前端自动回退浏览器合成，通话功能不受影响。

安装（可选，约 1MB，无需额外模型）
----------------------------------
    python -m pip install edge-tts

设计要点
--------
- 与 asr.py 同构：单例 + 线程锁 + 懒探测，构造时不联网、不加载模型。
- synth() 为同步接口（内部 asyncio.run），方便 FastAPI 用 asyncio.to_thread 调用。
- 返回 (audio_bytes, mime)，当前引擎固定为 audio/mpeg。
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Optional, Tuple

log = logging.getLogger("tts")

# 默认音色：微软晓晓（女声，自然度高）。可换成 zh-CN-YunxiNeural（男声）等
DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"


class BackendTTS:
    """后端语音合成引擎：当前实现基于 edge-tts（可选）。"""

    def __init__(self, voice: str = DEFAULT_VOICE):
        self.voice = voice
        self.engine: Optional[str] = None
        self._edge = None
        self._probe()

    # ---- 探测（不联网、不抛错） ----
    def _probe(self):
        try:
            import edge_tts  # type: ignore
            self._edge = edge_tts
            self.engine = "edge-tts"
            log.info("后端 TTS 就绪：edge-tts，默认音色 %s", self.voice)
        except Exception:
            self._edge = None
            self.engine = None
            log.info("后端 TTS 不可用（未装 edge-tts），前端将使用浏览器内置语音合成")

    @property
    def ready(self) -> bool:
        return self._edge is not None

    def status(self) -> dict:
        ready = self.ready
        return {
            "ready": ready,
            "engine": self.engine,
            "voice": self.voice,
            "reason": None if ready else (
                "未安装 edge-tts（可选增强）。安装：python -m pip install edge-tts；"
                "未安装时前端自动使用浏览器内置语音合成，通话功能不受影响。"
            ),
        }

    # ---- 合成 ----
    def synth(self, text: str, voice: Optional[str] = None) -> Tuple[bytes, str]:
        """同步合成，返回 (音频字节, mime 类型)。"""
        text = (text or "").strip()
        if not text:
            raise ValueError("空文本")
        if not self.ready:
            raise RuntimeError("后端 TTS 未就绪（未安装 edge-tts）")
        return asyncio.run(self._synth_async(text, voice or self.voice))

    async def _synth_async(self, text: str, voice: str) -> Tuple[bytes, str]:
        buf = bytearray()
        communicate = self._edge.Communicate(text, voice)
        async for chunk in communicate.stream():
            # edge-tts 的流式返回：{"type": "audio"|"WordBoundary", "data": bytes}
            if isinstance(chunk, dict) and chunk.get("type") == "audio":
                buf.extend(chunk.get("data") or b"")
        if not buf:
            raise RuntimeError("合成结果为空")
        return bytes(buf), "audio/mpeg"


# ---- 单例 ----
_engine_lock = threading.Lock()
_engine: Optional[BackendTTS] = None


def get_tts() -> BackendTTS:
    """获取后端 TTS 单例（懒探测，线程安全）。"""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = BackendTTS()
    return _engine
