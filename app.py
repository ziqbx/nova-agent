"""
Heart Heart Heart · FastAPI 面板后端（通话版）

在原 app.py 基础上「植入」了通话模式所需的语音合成能力；除此之外与原版一致，
Agent 核心仍在 agent_skeleton.py，这里只做 HTTP/SSE 通道。

相对原版的增量（仅两处）
------------------------
  1) 新增 GET  /api/tts/status —— 探测后端 TTS 是否可用（不联网、不加载模型）；
  2) 新增 POST /api/tts        —— 文本 → 语音（audio/mpeg）。
     未装 edge-tts 时返回 204，前端据此自动回退【浏览器内置语音合成】，
     通话功能不受任何影响。

通话链路（全部复用原有接口）：连续拾音 → POST /api/asr（本地离线识别）
                                   → POST /chat/stream（流式 LLM）
                                   → 逐句 TTS（浏览器合成 / 后端 edge-tts）
                                   → 说话中可随时插话打断（barge-in）

启动：uvicorn app:app --reload --port 8000   （或直接双击「启动-通话版.bat」）

切换真实 LLM：export OPENAI_API_KEY=sk-xxx （可选 OPENAI_BASE_URL / OPENAI_MODEL）
不设置则使用 StubLLM，可 100% 离线演示。
"""

from __future__ import annotations
import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import Body, FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

# 自动加载 .env（不依赖 python-dotenv，手写一个最小读取）
def _load_env(path: str = ".env"):
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                # 不覆盖 shell 里已显式 export 的值
                os.environ.setdefault(k, v)
    except Exception as e:
        log.warning(f"加载 .env 失败: {e}")

_load_env()

from agent_skeleton import Agent, StubLLM, OpenAILLM, DB, _clean_memory_content
from asr import get_asr
from tts import get_tts          # ← 通话版新增：后端语音合成（可选增强）
from stream_asr import get_stream_asr   # ← 中期档新增：流式识别（sherpa-onnx，可选增强）
try:
    import subjects as subjects_mod
except Exception:  # noqa: BLE001
    subjects_mod = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("app")

# ============================================================
# Agent 单例 + 状态广播
# ============================================================
class Broadcaster:
    """简单的 SSE 广播：每个订阅者一个 asyncio.Queue，跨线程 put 安全"""
    def __init__(self):
        self._subs: set[asyncio.Queue] = set()
        self._lock = threading.Lock()

    def subscribe(self) -> asyncio.Queue:
        q = asyncio.Queue(maxsize=200)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        with self._lock:
            self._subs.discard(q)

    def publish(self, event: dict):
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass


# 优先 OpenAI，有 key 就走真实 LLM，否则 Stub
def _build_llm():
    if os.getenv("OPENAI_API_KEY"):
        log.info("Using OpenAILLM (model=%s)", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        return OpenAILLM(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
    log.info("Using StubLLM (offline mode)")
    return StubLLM()


bc = Broadcaster()


# 主动消息接入广播（定时提醒触发后会被推到 SSE）
def _proactive(msg: str):
    bc.publish({"kind": "proactive", "msg": msg, "ts": time.time()})


# 注意：proactive_callback 必须在构造时注入，否则工具闭包捕获不到它
agent = Agent(llm=_build_llm(), enable_scheduler=True, proactive_callback=_proactive)

# 语音识别单例（构造不加载模型，首次识别时才懒加载）
asr_engine = get_asr()
# 语音合成单例（可选后端引擎，构造不联网）  ← 通话版新增
tts_engine = get_tts()
# 流式识别单例（sherpa-onnx，可选增强；构造不加载模型）  ← 中期档新增
stream_engine = get_stream_asr()

# 工具调用广播（用来让侧栏看到实时工具流）
_orig_execute = agent.tools.execute
def _instrumented_execute(name, args):
    r = _orig_execute(name, args)
    bc.publish({"kind": "tool", "tool": name, "args": args, "result": r.get("result"), "status": r.get("status")})
    return r
agent.tools.execute = _instrumented_execute


# ============================================================
# FastAPI app
# ============================================================
app = FastAPI(title="Nova Agent Panel")

# 允许 file:// 直接打开的 index.html（origin 为 null）跨域连后端
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=None,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    allow_credentials=False,
)


@app.on_event("startup")
async def _warmup_asr():
    """启动后在后台预热 ASR：加载模型 + 跑一次空推理。

    目的：把「首次识别」的冷启动耗时（模型加载 + 首次推理，可达数秒）
    从用户的第一句话里挪到服务启动阶段。设 ASR_WARMUP=0 可关闭。
    """
    if os.getenv("ASR_WARMUP", "1") == "0":
        return

    def _run():
        try:
            t0 = time.time()
            r = asr_engine.warmup()
            log.info("ASR 预热完成 ok=%s model=%s (%.1fs)", r.get("ok"), r.get("model"), time.time() - t0)
        except Exception as e:  # noqa: BLE001
            log.warning("ASR 预热失败（不影响使用）: %s", e)
        try:
            t0 = time.time()
            r = stream_engine.warmup()
            log.info("流式 ASR 预热完成 ok=%s model=%s (%.1fs)", r.get("ok"), r.get("model"), time.time() - t0)
        except Exception as e:  # noqa: BLE001
            log.warning("流式 ASR 预热失败（不影响使用）: %s", e)

    threading.Thread(target=_run, daemon=True, name="asr-warmup").start()


INDEX_HTML = Path(__file__).with_name("index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML


# 角色立绘图片（网页头像 + 右下角立绘共用；已还原为带透明通道的 PNG）
@app.get("/taffy.png")
def taffy_image():
    return FileResponse(Path(__file__).with_name("taffy.png"), media_type="image/png")

# 情绪立绘：emotions/ 目录下的各档情绪图片（前端按 mood 档位切换）
app.mount(
    "/emotions",
    StaticFiles(directory=str(Path(__file__).with_name("emotions"))),
    name="emotions",
)


# ---- 状态 ----
@app.get("/api/state")
def state():
    emo = agent.emotion.current()
    return {
        "persona": agent.identity.current(),
        "emotion": emo,
        "mood_text": _mood_text(emo["mood"]),
    }


# ---- 记忆 ----
@app.get("/api/memories")
def memories():
    active = agent.db.all_active()
    rows = agent.db.conn.execute(
        "SELECT id,type,content,slot_key,importance,status,superseded_by FROM memories ORDER BY created_at"
    ).fetchall()
    superseded = [dict(id=r[0], type=r[1], content=r[2], slot_key=r[3],
                       importance=r[4], status=r[5], superseded_by=r[6])
                 for r in rows if r[5] == "superseded"]
    forgotten = [dict(id=r[0], type=r[1], content=r[2], slot_key=r[3],
                      importance=r[4], status=r[5])
                 for r in rows if r[5] == "forgotten"]
    return {"active": active, "superseded": superseded, "forgotten": forgotten}


@app.get("/api/memories/search")
def memories_search(q: str = Query(..., min_length=1)):
    return {"results": agent.memory.recall(q, k=10)}


# ---- 记忆纠错闭环：面板上直接「删 / 改」 ----
@app.delete("/api/memories/{mem_id}")
def delete_memory(mem_id: str):
    """软删一条记忆（status→forgotten），让"记错了"能当场改掉。"""
    n = agent.db.forget_by_id(mem_id)
    if not n:
        return JSONResponse({"error": "not found or already inactive"}, status_code=404)
    return {"ok": True, "id": mem_id, "status": "forgotten"}


@app.patch("/api/memories/{mem_id}")
def update_memory(mem_id: str, payload: dict):
    """编辑一条记忆的 content / importance / status（只改传入字段，content 过同一套归一化）。"""
    content = _clean_memory_content(payload["content"]) if "content" in payload else None
    n = agent.db.update_memory(
        mem_id,
        content=content,
        importance=payload.get("importance"),
        status=payload.get("status"),
    )
    if not n:
        return JSONResponse({"error": "not found or nothing to update"}, status_code=404)
    return {"ok": True, "id": mem_id}


# ---- Trace ----
@app.get("/api/trace/recent")
def trace_recent(limit: int = 20):
    rows = agent.db.conn.execute(
        "SELECT turn_id, started_at, input, output FROM trace ORDER BY turn_id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [{"turn_id": r[0], "at": r[1], "input": r[2], "output": r[3]} for r in rows][::-1]


@app.get("/api/trace/{turn_id}")
def trace_detail(turn_id: int):
    t = agent.db.get_trace(turn_id)
    if not t:
        return JSONResponse({"error": "not found"}, status_code=404)
    for k in ("context_snapshot", "decisions", "tool_results", "state_changes"):
        try:
            t[k] = json.loads(t[k])
        except Exception:
            pass
    return t


# ---- 会话管理：一键开启新会话（清空聊天记录，可选同时重置长期记忆） ----
@app.post("/api/session/new")
async def new_session(payload: Optional[dict] = Body(default=None)):
    """开启一段全新会话。

    - 默认清空对话记录（原文 / 摘要 / Trace），长期记忆保留；
    - body 传 {"reset_memories": true} 时，连长期记忆一并清空；
    - 清空前自动备份到 backups/；人设与情绪始终保留，已设提醒不受影响。
    """
    reset_memories = bool((payload or {}).get("reset_memories", False))
    try:
        info = agent.db.reset_session(clear_memories=reset_memories)
    except Exception as e:  # noqa: BLE001
        log.exception("开启新会话失败")
        return JSONResponse({"error": str(e)}, status_code=500)
    # 通知所有已打开的页面：会话已重置
    bc.publish({"kind": "session", "action": "new",
                "reset_memories": reset_memories, "ts": time.time()})
    log.info("新会话已开启 清空=%s 记忆清空=%s 备份=%s", info["cleared"], reset_memories, info["backup"])
    return {"ok": True, **info}


# ---- 对话流 ----
@app.post("/chat/stream")
async def chat_stream(payload: dict):
    text = (payload.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "empty"}, status_code=400)
    subject = (payload.get("subject") or "").strip() or None

    async def gen() -> AsyncGenerator[dict, None]:
        q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        holder: dict = {}

        def push(kind: str, data: dict):
            """工作线程 → 事件循环：线程安全地推进 SSE 队列"""
            try:
                loop.call_soon_threadsafe(q.put_nowait, (kind, data))
            except RuntimeError:
                pass  # 循环已关闭（客户端断开）

        def run_sync():
            try:
                holder["r"] = agent.turn(
                    text,
                    on_text=lambda piece: push("delta", {"text": piece}),
                    on_tool=lambda ev: push("tool", ev),
                    subject=subject,
                )
            except Exception as e:
                holder["e"] = e
            finally:
                push("__end__", None)

        try:
            yield {"event": "stage", "data": json.dumps({"stage": "recalling"})}
            yield {"event": "stage", "data": json.dumps({"stage": "thinking"})}

            task = asyncio.create_task(asyncio.to_thread(run_sync))
            # 边跑边把文本片 / 工具步骤推给前端（对话框直接看到过程与结果）
            while True:
                kind, data = await q.get()
                if kind == "__end__":
                    break
                yield {"event": kind, "data": json.dumps(data, ensure_ascii=False)}
            await task

            if "e" in holder:
                yield {"event": "error", "data": json.dumps({"msg": str(holder["e"])})}
                return

            r = holder["r"]
            yield {"event": "state", "data": json.dumps({
                "emotion": agent.emotion.current(),
                "state_changes": r.state_changes,
            })}
            yield {"event": "done", "data": json.dumps({
                "turn_id": r.turn_id,
                "output": r.output,
                "tool_results": r.tool_results,
            }, ensure_ascii=False)}
        except Exception as e:
            yield {"event": "error", "data": json.dumps({"msg": str(e)})}

    return EventSourceResponse(gen())


# ---- 侧栏广播流 ----
@app.get("/api/stream")
async def side_stream():
    async def gen():
        q = bc.subscribe()
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield {"event": ev["kind"], "data": json.dumps(ev, ensure_ascii=False)}
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
        finally:
            bc.unsubscribe(q)

    return EventSourceResponse(gen())


# ---- 语音识别（本地离线） ----
@app.get("/api/asr/status")
def asr_status():
    """探测语音识别是否就绪（不触发模型加载）。"""
    return asr_engine.status()


@app.get("/api/subjects")
def subjects_list():
    """返回全部可选学科（供前端选择器使用）。"""
    if subjects_mod is None:
        return {"subjects": []}
    return {"subjects": subjects_mod.all_subjects()}


def _read_subject(request: Request) -> Optional[str]:
    """从请求头 X-Subject 或查询参数 subject 读取学科名（可为空）。"""
    s = request.headers.get("X-Subject") or request.query_params.get("subject")
    if not s:
        return None
    s = s.strip()
    return s or None


@app.post("/api/asr")
async def asr_transcribe(request: Request):
    """接收 16kHz/单声道/int16 LE 裸 PCM，返回识别文本。
    可通过 X-Subject 头（或 ?subject=）指定学科，启用该学科专属热词偏置。"""
    pcm = await request.body()
    if not pcm:
        return JSONResponse({"error": "empty audio"}, status_code=400)
    subject = _read_subject(request)
    try:
        return asr_engine.transcribe(pcm, subject=subject)
    except RuntimeError as e:
        return JSONResponse({"error": f"语音识别引擎未就绪: {e}"}, status_code=503)
    except Exception as e:
        log.exception("ASR 识别失败")
        return JSONResponse({"error": str(e)}, status_code=500)


# ---- 语音合成（通话模式，可选后端引擎）  ← 通话版新增 ----
@app.get("/api/tts/status")
def tts_status():
    """探测后端 TTS 是否可用（不联网、不加载模型）。"""
    return tts_engine.status()


@app.post("/api/tts")
async def tts_synth(payload: dict):
    """文本 → 语音字节（audio/mpeg）。
    未装 edge-tts 时返回 204 No Content，前端据此回退浏览器内置语音合成。"""
    text = (payload.get("text") or "").strip()
    voice = (payload.get("voice") or "").strip() or None
    if not text:
        return JSONResponse({"error": "empty text"}, status_code=400)
    if not tts_engine.ready:
        return Response(status_code=204)
    try:
        audio, mime = await asyncio.to_thread(tts_engine.synth, text, voice)
        return Response(content=audio, media_type=mime)
    except Exception as e:
        log.exception("TTS 合成失败")
        return JSONResponse({"error": str(e)}, status_code=500)


# ---- 流式识别（中期档新增：边说边出字，端点零等待） ----
@app.get("/api/stream_asr/status")
def stream_asr_status():
    """探测流式识别是否就绪（不加载模型）。"""
    return stream_engine.status()


@app.websocket("/ws/asr")
async def ws_asr(ws: WebSocket):
    """流式识别通道。

    协议：
      - 二进制帧：16k / 单声道 / int16 LE PCM（按说话进度持续发送）
      - 文本帧 "reset"    ：开始新一句（重建识别流）
      - 文本帧 "finalize" ：收尾并返回最终文本
      - 文本帧 "ping"     ：心跳
    服务端回包（JSON 文本帧）：
      - {"type":"partial","text":...}  边说边出的中间结果
      - {"type":"final","text":...}    最终结果
      - {"type":"error","msg":...}
    """
    await ws.accept()
    loop = asyncio.get_running_loop()
    try:
        session = await loop.run_in_executor(None, stream_engine.create_session)
    except Exception as e:  # noqa: BLE001
        await ws.send_text(json.dumps({"type": "error", "msg": str(e)}, ensure_ascii=False))
        await ws.close()
        return

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            text = msg.get("text")
            if data is not None:
                partial = await loop.run_in_executor(None, session.accept, data)
                if partial:
                    await ws.send_text(json.dumps({"type": "partial", "text": partial}, ensure_ascii=False))
            elif text is not None:
                cmd = text.strip()
                if cmd == "finalize":
                    final = await loop.run_in_executor(None, session.finalize)
                    await ws.send_text(json.dumps({"type": "final", "text": final}, ensure_ascii=False))
                    session = await loop.run_in_executor(None, stream_engine.create_session)
                elif cmd == "reset":
                    session = await loop.run_in_executor(None, stream_engine.create_session)
                elif cmd == "ping":
                    await ws.send_text('{"type":"pong"}')
    except WebSocketDisconnect:
        pass
    except Exception as e:  # noqa: BLE001
        log.exception("WS ASR 会话出错")
        try:
            await ws.send_text(json.dumps({"type": "error", "msg": str(e)}, ensure_ascii=False))
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


def _mood_text(mood: float) -> str:
    if mood >= 0.8: return "很开心"
    if mood >= 0.5: return "不错"
    if mood >= 0.3: return "一般"
    if mood >= 0.15: return "低落"
    return "很糟"


if __name__ == "__main__":
    import uvicorn
    # 发布为应用时会注入 PORT 环境变量；本地开发默认 8000
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
