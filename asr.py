"""
Heart Heart Heart · 本地离线语音识别（ASR）

设计要点：
- 引擎：faster-whisper（离线、准确率高）；可用 ASR_ENGINE=mock 在无依赖环境下自测链路。
- 音频：前端采集 16kHz / 单声道 / int16 LE PCM，后端直接转 numpy float32，零转码（不依赖 ffmpeg）。
- 懒加载：模型在首次 transcribe() 时才加载，构造 LocalASR() 不阻塞进程启动。
- 线程安全：模型加载与推理均用 threading.Lock 串行保护（faster-whisper 模型非线程安全）。
- 三层准确率增强：① 热词偏置(hotwords.txt) ② VAD 静音切分 ③ 同音纠错表(corrections.json)。

环境变量（均有默认值）：
    ASR_ENGINE=faster-whisper | mock
    ASR_MODEL=small | base | medium | large-v3 ...
    ASR_DEVICE=cpu | cuda
    ASR_COMPUTE=int8 | float16 | float32
    ASR_LANG=zh
    ASR_MIN_SECONDS=0.3
    HF_ENDPOINT=https://hf-mirror.com   # 模型下载源，默认已指向国内镜像
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger("asr")

# ----------------------------------------------------------------------
# 模型下载的两个关键环境变量（必须在 import huggingface_hub 之前设置）
#
# ① HF_ENDPOINT —— 下载源。官方 huggingface.co 在国内基本不可达，
#    会导致"点麦克风后一直卡住/识别失败"。默认指向国内镜像 hf-mirror.com。
#
# ② HF_HUB_DISABLE_SYMLINKS —— Windows 上 huggingface_hub 默认在 snapshots/ 目录
#    创建指向 blobs/ 的符号链接，而普通用户默认没有创建符号链接的权限，
#    结果留下一堆 0 字节的空文件，ctranslate2 读取时报
#    "File model.bin is incomplete: failed to read a value of size 4 at position 0"。
#    置为 1 后改用真实复制，彻底规避该问题。
#
# 两者都用 setdefault：若 .env 或系统环境变量里已显式设置，则尊重用户设置。
# 说明：app.py 会先执行 _load_env() 再 import 本模块，因此 .env 中的设置优先生效。
if not os.getenv("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    log.info("未检测到 HF_ENDPOINT，已自动使用国内镜像 https://hf-mirror.com 下载模型")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

BASE_DIR = Path(__file__).resolve().parent

SAMPLE_RATE = 16000
HOTWORD_PROMPT_LIMIT = 200  # Whisper 的 initial_prompt 上限约 224 token，这里按字符保守截断

DEFAULTS = {
    "engine": "faster-whisper",
    "model": "small",
    "device": "cpu",
    "compute": "int8",
    "lang": "zh",
    "min_seconds": 0.3,
    "beam_size": 5,      # 解码束宽：1=贪心(最快)，5=质量/速度折中；可用 .env 的 ASR_BEAM_SIZE 覆盖
}


def _env(name: str, default: str) -> str:
    """读取环境变量，空字符串也视为未设置。"""
    v = os.getenv(name)
    return v if v not in (None, "") else default


class LocalASR:
    """本地离线语音识别封装。"""

    def __init__(
        self,
        engine: Optional[str] = None,
        model: Optional[str] = None,
        device: Optional[str] = None,
        compute: Optional[str] = None,
        lang: Optional[str] = None,
        base_dir: Optional[Path] = None,
    ):
        self.engine = (engine or _env("ASR_ENGINE", DEFAULTS["engine"])).strip()
        self.model_name = model or _env("ASR_MODEL", DEFAULTS["model"])
        self.device = device or _env("ASR_DEVICE", DEFAULTS["device"])
        self.compute = compute or _env("ASR_COMPUTE", DEFAULTS["compute"])
        self.lang = lang or _env("ASR_LANG", DEFAULTS["lang"])
        try:
            self.min_seconds = float(_env("ASR_MIN_SECONDS", str(DEFAULTS["min_seconds"])))
        except ValueError:
            self.min_seconds = float(DEFAULTS["min_seconds"])
        try:
            self.beam_size = int(_env("ASR_BEAM_SIZE", str(DEFAULTS["beam_size"])))
        except ValueError:
            self.beam_size = int(DEFAULTS["beam_size"])

        self.base_dir = Path(base_dir) if base_dir else BASE_DIR

        self._model = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

        # 配置文件在构造时读入（轻量、不阻塞）
        self._hotwords = self._load_hotwords(None)      # 通用词表
        self._hotword_cache: dict[Optional[str], list[str]] = {None: self._hotwords}
        self._corrections = self._load_corrections()

    # ------------------------------------------------------------------
    # 配置文件
    # ------------------------------------------------------------------
    def _load_hotwords(self, subject: Optional[str] = None) -> list[str]:
        """
        读取词表：一行一个词，# 开头为注释。缺失/损坏时返回空表。
        subject 非空时读 hotwords/<subject>.txt，否则读通用 hotwords.txt。
        """
        path = (self.base_dir / "hotwords" / f"{subject}.txt") if subject else (self.base_dir / "hotwords.txt")
        if not path.exists():
            return []
        words: list[str] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                words.append(s)
        except Exception as e:  # noqa: BLE001
            log.warning("读取 hotwords.txt 失败，已跳过热词层: %s", e)
            return []
        return words

    def _load_corrections(self) -> list[tuple[str, str]]:
        """读取 corrections.json：{错词: 正词}。按 key 长度降序，避免短词先替换破坏长词。"""
        path = self.base_dir / "corrections.json"
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("corrections.json 顶层必须是对象")
            items = [(str(k), str(v)) for k, v in data.items() if str(k)]
            items.sort(key=lambda kv: len(kv[0]), reverse=True)
            return items
        except Exception as e:  # noqa: BLE001
            log.warning("读取 corrections.json 失败，已跳过纠错层: %s", e)
            return []

    def _hotwords_for(self, subject: Optional[str] = None) -> list[str]:
        """
        取某学科的热词表（带缓存）。subject 为空时用通用词表。
        学科词表若不存在，则回退到通用词表，保证任何情况下都有偏置。
        """
        if subject in self._hotword_cache:
            return self._hotword_cache[subject]
        words = self._load_hotwords(subject) if subject else self._hotwords
        if not words:
            words = self._hotwords  # 学科词表缺失 → 回退通用
        self._hotword_cache[subject] = words
        return words

    def _hotwords_prompt(self, subject: Optional[str] = None) -> Optional[str]:
        """把热词拼成一段自然语句作为 initial_prompt，超长则截断。"""
        words = self._hotwords_for(subject)
        if not words:
            return None
        prompt = "以下是可能出现的专业词汇：" + "、".join(words) + "。"
        if len(prompt) > HOTWORD_PROMPT_LIMIT:
            prompt = prompt[:HOTWORD_PROMPT_LIMIT]
            log.info("热词提示词超过 %d 字符，已截断", HOTWORD_PROMPT_LIMIT)
        return prompt

    def _apply_corrections(self, text: str) -> str:
        for wrong, right in self._corrections:
            if wrong in text:
                text = text.replace(wrong, right)
        return text

    # ------------------------------------------------------------------
    # 状态（不得触发模型加载）
    # ------------------------------------------------------------------
    def status(self) -> dict:
        if self.engine == "mock":
            return {"ready": True, "engine": "mock", "model": "mock", "reason": ""}
        if self._load_error:
            return {"ready": False, "engine": self.engine,
                    "model": self.model_name, "reason": self._load_error}
        if self._model is not None:
            return {"ready": True, "engine": self.engine,
                    "model": self.model_name, "reason": ""}
        # 尚未加载：只探测依赖是否可导入，绝不加载模型
        try:
            import faster_whisper  # noqa: F401
        except Exception as e:  # noqa: BLE001
            return {"ready": False, "engine": self.engine, "model": self.model_name,
                    "reason": f"未安装 faster-whisper（{e}）"}
        return {"ready": True, "engine": self.engine,
                "model": self.model_name, "reason": ""}

    # ------------------------------------------------------------------
    # 懒加载
    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self.engine == "mock" or self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                from faster_whisper import WhisperModel
            except Exception as e:  # noqa: BLE001
                self._load_error = (
                    f"未安装 faster-whisper（{e}）。"
                    "请双击「安装语音识别.bat」或运行 python -m pip install -r requirements-voice.txt"
                )
                raise RuntimeError(self._load_error) from e
            try:
                log.info("正在加载 ASR 模型 model=%s device=%s compute=%s ...",
                         self.model_name, self.device, self.compute)
                log.info("提示：首次使用需下载模型（约 100–500MB），从 %s 拉取，可能需要几分钟，请耐心等待…",
                         os.getenv("HF_ENDPOINT", "https://huggingface.co"))
                t0 = time.time()
                self._model = WhisperModel(
                    self.model_name, device=self.device, compute_type=self.compute
                )
                log.info("ASR 模型加载完成，耗时 %.1fs", time.time() - t0)
            except Exception as e:  # noqa: BLE001
                detail = str(e)
                hint = ""
                low = detail.lower()
                if "incomplete" in low or "model.bin" in low:
                    hint = ("（模型文件不完整：Windows 下多为 huggingface_hub 符号链接权限问题。"
                            "程序已自动改用复制模式（HF_HUB_DISABLE_SYMLINKS=1）；若仍失败，"
                            "请删除 %USERPROFILE%\\.cache\\huggingface\\hub 下 models--Systran--* 目录后重试）")
                elif any(k in low for k in ("connect", "timeout", "timed out", "network", "resolve", "ssl", "proxy", "502", "503")):
                    hint = ("（看起来是网络问题：模型需从网上下载。程序已默认使用国内镜像 hf-mirror.com，"
                            "若仍失败请检查网络/代理，或在 .env 中设置 HF_ENDPOINT=https://hf-mirror.com）")
                elif "no such file" in low or "not found" in low or "repo" in low:
                    hint = "（未找到该模型，请检查 .env 中的 ASR_MODEL 是否为 small / base / medium / large-v3 等有效名称）"
                elif "memory" in low:
                    hint = "（内存不足：可把 .env 里的 ASR_MODEL 改为更小的 base 或 tiny）"
                self._load_error = f"模型加载失败: {detail}{hint}"
                log.error("ASR 模型加载失败: %s", self._load_error)
                raise RuntimeError(self._load_error) from e

    def _warm_inference(self) -> None:
        """用一段静音跑一次完整推理，预热解码路径。

        模型「加载」完成后，第一次「推理」通常还要多花 1–3s（图优化/内存分配）；
        提前跑一遍可把这部分耗时从用户的第一句话里挪走。
        """
        if self.engine == "mock" or self._model is None:
            return
        try:
            import numpy as np
            silence = np.zeros(int(SAMPLE_RATE * 0.6), dtype=np.int16).tobytes()
            self.transcribe(silence)
        except Exception as e:  # noqa: BLE001
            log.debug("ASR 推理预热跳过: %s", e)

    def warmup(self) -> dict:
        """预加载模型并预热一次推理（供启动预热、「预下载语音模型.bat」调用）。

        提前把模型下载/加载好，并跑一次空推理，避免用户第一次点麦克风时长时间等待。
        返回 {'ok', 'engine', 'model', 'error'}，不抛异常。
        """
        if self.engine == "mock":
            return {"ok": True, "engine": "mock", "model": "mock", "error": ""}
        try:
            self._ensure_loaded()
            self._warm_inference()
            return {"ok": True, "engine": self.engine, "model": self.model_name, "error": ""}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "engine": self.engine, "model": self.model_name,
                    "error": str(e) or self._load_error or "未知错误"}

    # ------------------------------------------------------------------
    # 识别
    # ------------------------------------------------------------------
    def transcribe(self, pcm_bytes: bytes, subject: Optional[str] = None) -> dict:
        """
        输入 16kHz/单声道/int16 LE PCM 字节流，返回 {"text": str, "elapsed_ms": int}。
        subject 非空时，使用该学科专属热词表做偏置，显著提升专业名词识别率。
        """
        t0 = time.time()

        if not pcm_bytes:
            return {"text": "", "elapsed_ms": 0}

        # mock 引擎：不依赖 numpy / faster-whisper，用于无依赖环境验证链路
        if self.engine == "mock":
            duration = len(pcm_bytes) / 2 / SAMPLE_RATE  # int16 每样本 2 字节
            if duration < self.min_seconds:
                return {"text": "", "elapsed_ms": int((time.time() - t0) * 1000)}
            time.sleep(0.3)
            tag = f"[{subject}] " if subject else ""
            return {"text": f"{tag}你好 Nova，这是离线模拟识别结果",
                    "elapsed_ms": int((time.time() - t0) * 1000)}

        # 时长估算（int16 单声道 → 每样本 2 字节）：先做廉价校验，避免为过短音频加载模型
        duration = len(pcm_bytes) / 2 / SAMPLE_RATE
        if duration < self.min_seconds:
            return {"text": "", "elapsed_ms": int((time.time() - t0) * 1000)}

        # 依赖缺失 / 模型加载失败时在此抛 RuntimeError（由 app.py 转成 503）
        self._ensure_loaded()

        import numpy as np

        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        with self._lock:
            segments, _info = self._model.transcribe(
                audio,
                language=self.lang,
                vad_filter=True,                     # 第 2 层：VAD 静音切分，减少静音段幻觉
                condition_on_previous_text=False,    # 避免长音频错误累积传播
                initial_prompt=self._hotwords_prompt(subject),  # 第 1 层：学科热词偏置
                beam_size=self.beam_size,             # 束宽可调（.env ASR_BEAM_SIZE）：1=贪心最快
            )
            text = "".join(seg.text for seg in segments).strip()

        text = self._apply_corrections(text)          # 第 3 层：同音纠错
        return {"text": text, "elapsed_ms": int((time.time() - t0) * 1000)}


# ----------------------------------------------------------------------
# 单例
# ----------------------------------------------------------------------
_ASR_SINGLETON: Optional[LocalASR] = None
_singleton_lock = threading.Lock()


def get_asr() -> LocalASR:
    """获取全局 ASR 单例（构造不加载模型）。"""
    global _ASR_SINGLETON
    if _ASR_SINGLETON is None:
        with _singleton_lock:
            if _ASR_SINGLETON is None:
                _ASR_SINGLETON = LocalASR()
    return _ASR_SINGLETON
