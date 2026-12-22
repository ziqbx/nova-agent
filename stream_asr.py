"""
Nova · 流式语音识别（sherpa-onnx 在线识别）

与 `asr.py`（faster-whisper，整段识别）并列的一条「低延时」通道：
  - 边说边出字（partial），端点处文本几乎已就绪 → 端点→文本接近 0 延时；
  - 模型为中文流式 zipformer（int8，约 31MB），纯本地、离线；
  - 通过 `app.py` 的 WebSocket `/ws/asr` 暴露给前端。

若未安装 sherpa-onnx 或模型缺失，本模块 `ready=False`，前端会自动回退到
`asr.py` 的整段识别通道（HTTP /api/asr），通话功能不受影响。

用法（服务端）：
    from stream_asr import get_stream_asr
    eng = get_stream_asr()
    sess = eng.create_session()
    partial = sess.accept(pcm_int16_bytes)   # 反复喂音频，返回当前假设
    text    = sess.finalize()                # 喂完最后一段，返回最终文本
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger("stream_asr")

SAMPLE_RATE = 16000
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = BASE_DIR / "models" / "sherpa-streaming-zipformer-zh-14M"

# 模型文件名（int8 版：encoder/joiner 量化，decoder 保持 fp32）
_F_ENCODER_I8 = "encoder-epoch-99-avg-1.int8.onnx"
_F_ENCODER = "encoder-epoch-99-avg-1.onnx"
_F_DECODER = "decoder-epoch-99-avg-1.onnx"
_F_JOINER_I8 = "joiner-epoch-99-avg-1.int8.onnx"
_F_JOINER = "joiner-epoch-99-avg-1.onnx"
_F_TOKENS = "tokens.txt"


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v not in (None, "") else default


class StreamingASR:
    """sherpa-onnx 在线识别封装（懒加载；一个识别器可派生多个会话）。"""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        num_threads: Optional[int] = None,
        provider: Optional[str] = None,
        use_int8: Optional[bool] = None,
    ):
        self.model_dir = Path(model_dir or _env("STREAM_ASR_DIR", str(DEFAULT_MODEL_DIR)))
        try:
            self.num_threads = int(_env("STREAM_ASR_THREADS", "2")) if num_threads is None else num_threads
        except ValueError:
            self.num_threads = 2
        self.provider = provider or _env("STREAM_ASR_PROVIDER", "cpu")
        self.use_int8 = (str(_env("STREAM_ASR_INT8", "1")) != "0") if use_int8 is None else use_int8

        self._rec = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

    # ------------------------------------------------------------------
    # 文件定位与探测
    # ------------------------------------------------------------------
    def _pick(self, int8_name: str, fp32_name: str) -> Path:
        if self.use_int8:
            p = self.model_dir / int8_name
            if p.exists():
                return p
        return self.model_dir / fp32_name

    def _paths(self) -> dict:
        return {
            "encoder": self._pick(_F_ENCODER_I8, _F_ENCODER),
            "decoder": self.model_dir / _F_DECODER,
            "joiner": self._pick(_F_JOINER_I8, _F_JOINER),
            "tokens": self.model_dir / _F_TOKENS,
        }

    def status(self) -> dict:
        """探测是否可用（不加载模型）。"""
        paths = self._paths()
        missing = [p.name for p in paths.values() if not p.exists()]
        if missing:
            return {
                "ready": False,
                "engine": "sherpa-onnx",
                "model": self.model_dir.name,
                "reason": f"模型文件缺失：{', '.join(missing)}；目录 {self.model_dir}",
            }
        try:
            import sherpa_onnx  # noqa: F401
        except Exception as e:  # noqa: BLE001
            return {
                "ready": False,
                "engine": "sherpa-onnx",
                "model": self.model_dir.name,
                "reason": f"未安装 sherpa-onnx（{e}）。运行：python -m pip install sherpa-onnx",
            }
        return {"ready": True, "engine": "sherpa-onnx", "model": self.model_dir.name, "reason": ""}

    @property
    def ready(self) -> bool:
        return self.status()["ready"]

    # ------------------------------------------------------------------
    # 懒加载
    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._rec is not None:
            return
        with self._lock:
            if self._rec is not None:
                return
            if self._load_error:
                raise RuntimeError(self._load_error)
            try:
                import sherpa_onnx
            except Exception as e:  # noqa: BLE001
                self._load_error = f"未安装 sherpa-onnx（{e}）。运行：python -m pip install sherpa-onnx"
                raise RuntimeError(self._load_error) from e
            paths = self._paths()
            missing = [p.name for p in paths.values() if not p.exists()]
            if missing:
                self._load_error = f"模型文件缺失：{', '.join(missing)}（目录 {self.model_dir}）"
                raise RuntimeError(self._load_error)
            try:
                t0 = time.time()
                log.info("正在加载流式 ASR 模型 dir=%s ...", self.model_dir)
                self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=str(paths["tokens"]),
                    encoder=str(paths["encoder"]),
                    decoder=str(paths["decoder"]),
                    joiner=str(paths["joiner"]),
                    num_threads=self.num_threads,
                    sample_rate=SAMPLE_RATE,
                    feature_dim=80,
                    decoding_method="greedy_search",
                    enable_endpoint_detection=False,   # 断句交给前端 VAD 控制
                    provider=self.provider,
                )
                log.info("流式 ASR 模型加载完成，耗时 %.1fs", time.time() - t0)
            except Exception as e:  # noqa: BLE001
                self._load_error = f"流式 ASR 模型加载失败: {e}"
                log.error(self._load_error)
                raise RuntimeError(self._load_error) from e

    def create_session(self) -> "StreamingSession":
        self._ensure_loaded()
        return StreamingSession(self)

    def warmup(self) -> dict:
        """预加载模型并跑一小段空音频，消掉首次解码开销。"""
        try:
            self._ensure_loaded()
            sess = StreamingSession(self)
            sess.accept(b"\x00\x00" * int(SAMPLE_RATE * 0.3))
            sess.finalize()
            return {"ok": True, "engine": "sherpa-onnx", "model": self.model_dir.name, "error": ""}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "engine": "sherpa-onnx", "model": self.model_dir.name,
                    "error": str(e) or self._load_error or "未知错误"}


class StreamingSession:
    """一次会话（一句话）的流式识别状态；一个识别器可派生多个会话。"""

    def __init__(self, asr: StreamingASR):
        self._asr = asr
        self._rec = asr._rec
        self._stream = self._rec.create_stream()
        self._lock = asr._lock
        self.last_text = ""
        self._done = False

    def _samples(self, pcm):
        import numpy as np
        if isinstance(pcm, (bytes, bytearray)):
            if not pcm:
                return None
            return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return np.asarray(pcm, dtype=np.float32)

    def accept(self, pcm) -> str:
        """喂入一段 16k/单声道 int16 PCM，返回当前累计假设文本。"""
        samples = self._samples(pcm)
        if samples is None or samples.size == 0 or self._done:
            return self.last_text
        try:
            self._stream.accept_waveform(SAMPLE_RATE, samples)
            with self._lock:
                while self._rec.is_ready(self._stream):
                    self._rec.decode_stream(self._stream)
                text = self._rec.get_result(self._stream)
            if text:
                self.last_text = _normalize(text)
        except Exception as e:  # noqa: BLE001
            log.debug("流式解码异常（忽略）: %s", e)
        return self.last_text

    def finalize(self) -> str:
        """补一小段静音并收尾，返回最终文本。"""
        if self._done:
            return self.last_text
        self._done = True
        try:
            import numpy as np
            pad = np.zeros(int(SAMPLE_RATE * 0.3), dtype=np.float32)
            self._stream.accept_waveform(SAMPLE_RATE, pad)
            self._stream.input_finished()
            with self._lock:
                while self._rec.is_ready(self._stream):
                    self._rec.decode_stream(self._stream)
                text = self._rec.get_result(self._stream)
            if text:
                self.last_text = _normalize(text)
        except Exception as e:  # noqa: BLE001
            log.debug("流式收尾异常（忽略）: %s", e)
        return self.last_text


def _normalize(text: str) -> str:
    """去首尾空白；中文流式模型会用空格分隔 token，这里温和清理多余空格。"""
    return " ".join(text.split()).strip()


# ----------------------------------------------------------------------
# 单例
# ----------------------------------------------------------------------
_SINGLETON: Optional[StreamingASR] = None
_singleton_lock = threading.Lock()


def get_stream_asr() -> StreamingASR:
    global _SINGLETON
    if _SINGLETON is None:
        with _singleton_lock:
            if _SINGLETON is None:
                _SINGLETON = StreamingASR()
    return _SINGLETON
