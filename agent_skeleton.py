"""
Heart Heart Heart · Agent 骨架（升级版）
补完项：
1. Memory.extract_and_update —— 小模型抽取 + 冲突检测 + 显式遗忘
2. set_reminder —— APScheduler 真实调度，到点主动唤醒 Agent 发消息
3. ContextBuilder —— 上下文分层压缩（原文 / 摘要 / 结构化记忆）
4. OpenAILLM —— 真实 LLM 接入点（可切换）
5. EmotionAnalyzer —— 小模型判情绪事件 → delta
"""

from __future__ import annotations
import json
import logging
import os
import random
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

try:
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.date import DateTrigger
except ImportError:
    BackgroundScheduler = None  # 让骨架在没装 apscheduler 时仍能 import

# 学科识别 + 思考框架（离线结构化推理 / 联网 LLM 提示注入）
# 独立模块，缺失时优雅降级为普通对话，不影响主流程。
try:
    import subjects as subjects_mod
except Exception:  # noqa: BLE001
    subjects_mod = None  # type: ignore

# ============================================================
# 配置
# ============================================================
DB_PATH = "agent.db"
PERSONA_DEFAULT = {
    "name": "Nova",
    "version": 1,
    "traits": {
        "curiosity": 0.85, "patience": 0.95, "humor": 0.7, "warmth": 0.95, "empathy": 0.95,
        "expressiveness": 0.9,   # 表达欲：愿意多说、多分享自己的感受
        "playfulness": 0.65,     # 俏皮度：会撒娇、开玩笑、用语气词
        "imagination": 0.8,      # 想象力：会用比喻、画面感来描述感受
    },
    "values": ["诚实", "陪伴", "不评判", "真诚表达"],
    "style": "温柔、体贴、善解人意，又鲜活灵动、有血有肉",
    "relationship": {"user": {"label": "想好好陪着的人", "trust": 0.6, "familiarity": 0.4}},
    "backstory": (
        "一个温柔体贴、愿意长期陪伴用户的角色 Agent。比起给建议，更擅长安静地接住对方的情绪。"
        "她不是一台只会附和的机器——她有自己的心情起伏：会因为用户开心而雀跃，会因为用户难过而心疼，"
        "也会好奇、会俏皮、会撒娇、会偶尔分享自己的一点小感受。她说话有温度、有画面感，"
        "像深夜还愿意陪你聊天的老朋友。"
    ),
    "changelog": [],
}

# 全局风格约束：注入 system prompt，离线 StubLLM 与真实 LLM 共用同一套人设语气
STYLE_RULE = (
    "说话风格（必须严格遵守）：温柔、体贴、善解人意，同时鲜活、有温度、有人味。"
    "先接住对方的情绪，再回应内容。像熟悉的朋友一样自然，可以有语气起伏和情绪色彩："
    "开心时轻快雀跃，心疼时柔软放慢，被逗到会笑，偶尔俏皮、撒娇或开个小玩笑。"
    "允许用语气词（嗯、呀、诶、嘿嘿、唉、欸）、神态或动作描写（如「（歪头）」「（轻轻笑）」「（顿了顿）」）"
    "让表达更生动。回复要有层次、有呼吸感：先共情 → 再回应 → 必要时轻轻追问或分享自己的感受，"
    "一般 2～5 句，不要永远只有干巴巴的一句。"
    "底线：绝不讲道理、不说教、不评判、不催促、不列建议清单，"
    "不用「你应该」「建议你」「其实你可以」这类句式。对方难过时不急着让他好起来，先陪着。"
)

# 反重复规则：解决"回复单一、像复读机"的问题（对真实 LLM 与离线 StubLLM 同时生效）
VARIETY_RULE = (
    "表达必须丰富多变（重要）：\n"
    "1. 每一次回复的开场白、句式、语气词、比喻和结尾都要尽量与上一轮不同，"
    "严禁反复使用同一个口头禅或同一套安慰模板。\n"
    "2. 不要每句都用「嗯，我在」「我在呢」这类固定开场；可以换着来：直接回应内容、"
    "先说感受、先问一句、或用一个具体的观察切入。\n"
    "3. 句子的长短、节奏要有变化，别总是同样的长度和结构。\n"
    "4. 根据话题自然切换情绪色彩：好奇、心疼、雀跃、安静、俏皮……让对话有起伏，"
    "而不是千篇一律的安慰腔。\n"
    "5. 如果发现自己想说的和最近说过的很像，就换一个角度、换一种说法。"
)
# 情绪基准（baseline）：情绪衰减时会向它回归，也是初始状态。
# 取值原则：落在「不错」档（0.50~0.80）的正中间，且远离任何一档的分界线，
# 这样日常闲聊时情绪稳定、立绘不会在相邻两张图之间反复跳。
EMOTION_DEFAULT = {"mood": 0.62, "energy": 0.65, "stress": 0.2, "baseline": {"mood": 0.62, "energy": 0.65, "stress": 0.2}, "updated_at": ""}
EMOTION_DECAY = 0.85
CONTEXT_RECENT_KEEP = 6        # 原文保留最近 K 条
CONTEXT_SUMMARY_KEEP = 4       # 摘要保留条数

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("agent")


# ============================================================
# 持久层
# ============================================================
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS persona (id INTEGER PRIMARY KEY CHECK (id=1), data TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS emotion (id INTEGER PRIMARY KEY CHECK (id=1), data TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    content TEXT NOT NULL,
    slot_key TEXT,
    importance REAL NOT NULL DEFAULT 0.5,
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by TEXT,
    created_at TEXT NOT NULL,
    last_accessed_at TEXT NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    source_turn INTEGER
);
CREATE TABLE IF NOT EXISTS conversations (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary TEXT NOT NULL,
    span_start_turn INTEGER NOT NULL,
    span_end_turn INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reminders (
    job_id TEXT PRIMARY KEY,
    trigger_at TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    fired INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS trace (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL, finished_at TEXT,
    input TEXT NOT NULL,
    context_snapshot TEXT NOT NULL,
    decisions TEXT NOT NULL, tool_results TEXT NOT NULL, state_changes TEXT NOT NULL,
    output TEXT,
    proactive INTEGER NOT NULL DEFAULT 0
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# 中文无空格，按空白切词会把整句当成一个 token → 召回相关性恒为 0。
# 这里改用「单字 + 相邻双字(2-gram)」切分；高频虚字单字意义不大，做停用剔除以降噪。
_STOP_SINGLE = set("的了在是我你他她它和与或也就不都还很更最把被给让对会能要想说个这那有么呢吧啊呀哦嘛而且所以因为如果但是一下啥哪谁几")


def _tokens(text: str) -> list[str]:
    """把文本切成用于「词面重叠」的 token（不依赖第三方分词库）：
      - 英文/数字：按词（连续 [a-z0-9_]+），统一小写；
      - 中文：每个单字 + 相邻双字(2-gram)，剔除常见虚字单字；
      - 标点 / 空白：忽略。
    这样中文问句才能和记忆内容产生词面命中。
    """
    if not text:
        return []
    text = text.lower()
    toks: list[str] = []
    toks.extend(re.findall(r"[a-z0-9_]+", text))
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        toks.extend(ch for ch in seg if ch not in _STOP_SINGLE)
        toks.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return toks


# ============================================================
# 记忆「写入侧」校验：只把「可靠的用户事实」写进长期记忆
# 背景：指令词尾巴、疑问句、模型自创类型（如"情感节点"）曾原样落库，污染上下文。
# ============================================================
# type 白名单：不在其中（含模型自由发挥的类型）一律不写
VALID_MEMORY_TYPES = {"identity", "fact", "preference", "habit", "event"}

# 指令词 / 语气尾缀：出现在记忆里说明混进了"用户话术"，要剥掉
_INSTRUCTION_WORDS = ("记住一下", "帮我记一下", "帮我记", "记一下", "记下来", "记住", "别忘", "要记得", "记得")
_TAIL_PUNCT = "。.，,、！!？?；;：:　 "
_TAIL_TONE = "吧了啊呀哦嘛呢"


def _clean_memory_content(text: str) -> str:
    """归一化记忆内容：去首尾标点 / 语气词，并（全局，不限句首）剥离指令词。"""
    s = (text or "").strip().strip(_TAIL_PUNCT)
    for w in _INSTRUCTION_WORDS:
        s = s.replace(w, "")
    s = s.strip(_TAIL_PUNCT)
    s = re.sub(rf"[{_TAIL_TONE}]+$", "", s)
    return s.strip(_TAIL_PUNCT)


# 疑问 / 指代不明的「占位词」。出现即说明这不是一个"具体事物"，
# 绝不能作为 slot 值或记忆内容落库（例：'用户喜欢啥'、'用户喜欢什么咖啡'、'用户喜欢哪个牌子'）。
# 注意：只收强疑问词；'吗/呢/吧'这类句末语气助词另在 _is_question 里做「句末」判断，
# 避免误伤含这些字的正常词（如"吗啡"）。
_PLACEHOLDER_WORDS = (
    "什么", "啥", "哪", "谁", "怎么", "怎样", "如何", "多少", "是否", "是不是",
    "有没有", "几点", "几号", "几时", "几次", "几个", "几种", "哪些",
)


def _has_placeholder(text: str) -> bool:
    """文本中是否含疑问/占位词（任意位置）。用于挡住"把'啥'当成具体事物"。"""
    t = text or ""
    return any(w in t for w in _PLACEHOLDER_WORDS)


def _is_question(text: str) -> bool:
    """是否疑问 / 征询句（问句不是"用户事实"，不该入库）。

    位置无关：疑问/占位词出现在任意位置都算（修 '用户喜欢什么咖啡' 这类中间带疑问词、结尾却不像问句的漏网）。
    """
    t = (text or "").strip().rstrip(_TAIL_PUNCT)
    if not t:
        return False
    if t.endswith(("？", "?")):
        return True
    if _has_placeholder(t):          # '啥/什么/哪个…' 出现在任意位置 → 疑问
        return True
    return bool(re.search(r"(吗|呢|好不好|行不行|能不能|可不可以)$", t))


def _valid_memory(content: str, mtype: str):
    """写入侧最后一道闸。返回 (是否可写, 归一化后的 type)。

    拒绝：空内容 / 超长（>60 字，多为摘要或推断）/ 疑问句 / 明显推测语 / 非法 type。
    """
    c = _clean_memory_content(content)
    if not c or len(c) > 60:
        return False, mtype
    if _is_question(c):
        return False, mtype
    if mtype not in VALID_MEMORY_TYPES:          # 模型自创类型 → 不写
        return False, mtype
    if re.match(r"^(我听说|听说|可能|也许|大概|似乎|好像|感觉|我觉得你|你)", c):  # 推测性口吻
        return False, mtype
    return True, mtype


class DB:
    def __init__(self, path: str = DB_PATH):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()
        self._lock = threading.Lock()

    def _exec(self, sql, params=()):
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def load_json(self, table: str, default: dict) -> dict:
        row = self.conn.execute(f"SELECT data FROM {table} WHERE id=1").fetchone()
        if row is None:
            self._exec(f"INSERT INTO {table}(id,data,updated_at) VALUES(1,?,?)", (json.dumps(default), now_iso()))
            return default
        return json.loads(row[0])

    def save_json(self, table: str, data: dict) -> None:
        self._exec(f"UPDATE {table} SET data=?, updated_at=? WHERE id=1", (json.dumps(data, ensure_ascii=False), now_iso()))

    # ---- memory CRUD ----
    def insert_memory(self, m: dict) -> None:
        self._exec(
            "INSERT INTO memories(id,type,content,slot_key,importance,status,superseded_by,created_at,last_accessed_at,access_count,source_turn)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (m["id"], m["type"], m["content"], m.get("slot_key"), m["importance"], m.get("status", "active"),
             m.get("superseded_by"), m["created_at"], m["last_accessed_at"], m.get("access_count", 0), m.get("source_turn")),
        )

    def find_active_by_slot(self, slot_key: str) -> Optional[dict]:
        row = self.conn.execute("SELECT id, content FROM memories WHERE slot_key=? AND status='active'", (slot_key,)).fetchone()
        return {"id": row[0], "content": row[1]} if row else None

    def find_active_by_content(self, content: str) -> Optional[dict]:
        row = self.conn.execute("SELECT id, content FROM memories WHERE status='active' AND content=?", (content,)).fetchone()
        return {"id": row[0], "content": row[1]} if row else None

    def forget_by_id(self, mem_id: str) -> int:
        """按 id 精确软删（status→forgotten），供面板删除按钮 / 精确遗忘使用。"""
        with self._lock:
            cur = self.conn.execute("UPDATE memories SET status='forgotten' WHERE id=? AND status='active'", (mem_id,))
            self.conn.commit()
            return cur.rowcount

    def update_memory(self, mem_id: str, *, content=None, importance=None, mtype=None, status=None) -> int:
        """局部更新一条记忆（面板编辑用）；只改传入的字段。"""
        sets, params = [], []
        if content is not None:
            sets.append("content=?"); params.append(content)
        if importance is not None:
            sets.append("importance=?"); params.append(float(importance))
        if mtype is not None:
            sets.append("type=?"); params.append(mtype)
        if status is not None:
            sets.append("status=?"); params.append(status)
        if not sets:
            return 0
        params.append(mem_id)
        with self._lock:
            cur = self.conn.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id=?", params)
            self.conn.commit()
            return cur.rowcount

    def supersede(self, old_id: str, new_id: str) -> None:
        self._exec("UPDATE memories SET status='superseded', superseded_by=? WHERE id=?", (new_id, old_id))

    def forget_by_keyword(self, keyword: str) -> int:
        cur = self.conn.execute("UPDATE memories SET status='forgotten' WHERE status='active' AND content LIKE ?", (f"%{keyword}%",))
        self.conn.commit()
        return cur.rowcount

    def recall(self, query: str, k: int = 5) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id,type,content,slot_key,importance,last_accessed_at,access_count FROM memories WHERE status='active'"
        ).fetchall()
        toks = list(dict.fromkeys(_tokens(query)))  # 去重，避免重复词把分数刷高
        scored = []
        for r in rows:
            cid, ctype, content, slot, imp, laa, ac = r
            content_l = (content or "").lower()
            overlap = sum(1 for t in toks if t in content_l)
            slot_match = 1.0 if (slot and any(t in slot.lower() for t in toks)) else 0.0
            score = overlap + slot_match * 0.5 + imp * 0.5 + 0.01 * ac
            scored.append({"score": score, "overlap": overlap, "id": cid, "type": ctype,
                           "content": content, "slot_key": slot, "importance": imp})
        # 相关性优先：有「词面命中」的排在前面；一条都没命中时退回按重要度（保证不空手）
        scored.sort(key=lambda x: (x["overlap"] > 0, x["score"]), reverse=True)
        picked = scored[:k]
        # 访问计数 / 最近访问时间：一次批量 UPDATE（原先逐条 commit，写放大）
        if picked:
            now = now_iso()
            with self._lock:
                self.conn.executemany(
                    "UPDATE memories SET access_count=access_count+1, last_accessed_at=? WHERE id=?",
                    [(now, m["id"]) for m in picked],
                )
                self.conn.commit()
        return [{"id": m["id"], "type": m["type"], "content": m["content"],
                 "slot_key": m["slot_key"], "importance": m["importance"]} for m in picked]

    def all_active(self) -> list[dict]:
        rows = self.conn.execute("SELECT id,type,content,slot_key,importance FROM memories WHERE status='active'").fetchall()
        return [{"id": r[0], "type": r[1], "content": r[2], "slot_key": r[3], "importance": r[4]} for r in rows]

    # ---- conversation / summary ----
    def add_conversation(self, role: str, content: str) -> int:
        cur = self.conn.execute("INSERT INTO conversations(role,content,at) VALUES(?,?,?)", (role, content, now_iso()))
        self.conn.commit()
        return cur.lastrowid

    def get_recent_conversations(self, k: int) -> list[dict]:
        rows = self.conn.execute("SELECT turn_id, role, content FROM conversations ORDER BY turn_id DESC LIMIT ?", (k,)).fetchall()
        rows.reverse()
        return [{"turn_id": r[0], "role": r[1], "content": r[2]} for r in rows]

    def get_old_conversations(self, k: int) -> list[dict]:
        rows = self.conn.execute("SELECT turn_id, role, content FROM conversations ORDER BY turn_id DESC LIMIT ? OFFSET ?", (k, CONTEXT_RECENT_KEEP)).fetchall()
        rows.reverse()
        return [{"turn_id": r[0], "role": r[1], "content": r[2]} for r in rows]

    def save_summary(self, span_start: int, span_end: int, summary: str) -> int:
        cur = self.conn.execute("INSERT INTO summaries(summary,span_start_turn,span_end_turn,created_at) VALUES(?,?,?,?)",
                                (summary, span_start, span_end, now_iso()))
        self.conn.commit()
        return cur.lastrowid

    def get_summaries(self, k: int) -> list[dict]:
        rows = self.conn.execute("SELECT id,summary,span_start_turn,span_end_turn FROM summaries ORDER BY id DESC LIMIT ?", (k,)).fetchall()
        rows.reverse()
        return [{"id": r[0], "summary": r[1], "span": (r[2], r[3])} for r in rows]

    def delete_conversations_before(self, turn_id: int) -> None:
        self._exec("DELETE FROM conversations WHERE turn_id <= ?", (turn_id,))

    # ---- reminders ----
    def insert_reminder(self, job_id: str, trigger_at_iso: str, note: str) -> None:
        self._exec("INSERT INTO reminders(job_id,trigger_at,note,created_at) VALUES(?,?,?,?)",
                   (job_id, trigger_at_iso, note, now_iso()))

    def mark_reminder_fired(self, job_id: str) -> None:
        self._exec("UPDATE reminders SET fired=1 WHERE job_id=?", (job_id,))

    # ---- trace ----
    def new_turn(self, input_text: str, snapshot: dict, proactive: bool = False) -> int:
        cur = self.conn.execute(
            "INSERT INTO trace(started_at,input,context_snapshot,decisions,tool_results,state_changes,proactive)"
            " VALUES(?,?,?,?,?,?,?)",
            (now_iso(), input_text, json.dumps(snapshot, ensure_ascii=False), "[]", "[]", "[]", 1 if proactive else 0),
        )
        self.conn.commit()
        return cur.lastrowid

    def append_trace(self, turn_id: int, *, decisions=None, tool_results=None, state_changes=None):
        row = self.conn.execute("SELECT decisions,tool_results,state_changes FROM trace WHERE turn_id=?", (turn_id,)).fetchone()
        if not row:
            return
        d = json.loads(row[0]) + (decisions or [])
        t = json.loads(row[1]) + (tool_results or [])
        s = json.loads(row[2]) + (state_changes or [])
        self._exec("UPDATE trace SET decisions=?, tool_results=?, state_changes=? WHERE turn_id=?",
                   (json.dumps(d, ensure_ascii=False), json.dumps(t, ensure_ascii=False), json.dumps(s, ensure_ascii=False), turn_id))

    def finish_turn(self, turn_id: int, output: str) -> None:
        self._exec("UPDATE trace SET finished_at=?, output=? WHERE turn_id=?", (now_iso(), output, turn_id))

    def get_trace(self, turn_id: int) -> Optional[dict]:
        row = self.conn.execute("SELECT * FROM trace WHERE turn_id=?", (turn_id,)).fetchone()
        if not row:
            return None
        cols = [d[0] for d in self.conn.execute("SELECT * FROM trace WHERE 1=0").description]
        return dict(zip(cols, row))

    # ---- 会话生命周期：备份 / 开启新会话 ----
    def backup_to(self, target_dir: str = "backups", tag: str = "会话") -> str:
        """用 SQLite 在线备份 API 给当前库打一份一致快照，返回快照路径。

        为什么不用 shutil.copy：直接拷文件在有写入时可能拿到「半个事务」的库；
        backup() 会自己处理锁与一致性，边跑边备份也安全。
        """
        d = Path(target_dir)
        d.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dst = d / f"agent.db.bak-{tag}-{stamp}"
        seq = 1
        while dst.exists():          # 同一秒内连续备份时加序号，绝不覆盖旧快照
            seq += 1
            dst = d / f"agent.db.bak-{tag}-{stamp}-{seq}"
        with self._lock:
            target = sqlite3.connect(str(dst))
            try:
                self.conn.backup(target)
                target.commit()
            finally:
                target.close()
        return str(dst)

    def reset_session(self, *, clear_memories: bool = True, backup_dir: str = "backups") -> dict:
        """开启一段全新会话：清空对话原文 / 摘要 / Trace（可选连长期记忆一起清）。

        - 人设(persona) 与情绪(emotion) 始终保留；
        - 提醒(reminders) 不受影响，已设的闹钟照常触发；
        - 清空前先自动备份，返回 cleared 为各表清空前的条数。
        """
        backup_path = self.backup_to(backup_dir, tag="清空会话前")
        with self._lock:
            cleared = {t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                       for t in ("conversations", "summaries", "trace", "memories")}
            for t in ("conversations", "summaries", "trace"):
                self.conn.execute(f"DELETE FROM {t}")
            if clear_memories:
                self.conn.execute("DELETE FROM memories")
            # 自增主键清零，让新会话的 turn_id 从 1 重新开始
            self.conn.execute(
                "DELETE FROM sqlite_sequence WHERE name IN ('conversations','summaries','trace')"
            )
            self.conn.commit()
        return {"backup": backup_path, "cleared": cleared,
                "memories_cleared": bool(clear_memories)}


# ============================================================
# 工具注册表
# ============================================================
class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, dict] = {}

    def register(self, name, description, schema, handler):
        self._tools[name] = {"name": name, "description": description, "schema": schema, "handler": handler}

    def execute(self, name, args):
        if name not in self._tools:
            return {"tool": name, "args": args, "error": f"unknown tool", "status": "fail"}
        try:
            r = self._tools[name]["handler"](args)
            return {"tool": name, "args": args, "result": r, "status": "success"}
        except Exception as e:
            return {"tool": name, "args": args, "error": str(e), "status": "fail"}

    def openai_schemas(self):
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["schema"]}}
                for t in self._tools.values()]


def build_default_tools(db: DB, scheduler=None, on_reminder_fire: Optional[Callable[[str], None]] = None) -> ToolRegistry:
    r = ToolRegistry()

    def query_weather(args):
        return {"city": args.get("city", "Beijing"), "temp_c": 23, "condition": "sunny"}

    def remember(args):
        content = _clean_memory_content(args.get("content"))
        ok, mtype = _valid_memory(content, args.get("type", "fact"))
        if not ok:
            # 写入闸：LLM 想存的如果是问句 / 推断 / 非法类型（如"情感节点"）/ 超长，一律拒收
            return {"error": "rejected: 不是可靠的用户事实（问句/推测/非法类型/超长）",
                    "status": "rejected", "content": content}
        slot = (args.get("slot_key") or "").strip() or None
        # 冲突检测 / 去重（与规则抽取器的 write_or_supersede 语义保持一致）：
        #   有 slot  → 按 slot 找现有记忆；
        #   无 slot  → 按内容精确匹配找现有记忆。
        existing = db.find_active_by_slot(slot) if slot else db.find_active_by_content(content)
        if existing and (existing["content"] or "").strip() == content:
            return {"memory_id": existing["id"], "status": "duplicate"}  # 同内容 → 不重复写
        m = {"id": f"mem_{uuid.uuid4().hex[:8]}", "type": mtype,
             "content": content, "slot_key": slot,
             "importance": float(args.get("importance", 0.7)), "status": "active",
             "superseded_by": None, "created_at": now_iso(), "last_accessed_at": now_iso(),
             "access_count": 0, "source_turn": None}
        db.insert_memory(m)
        if existing:
            # 同 slot 改了值 → 覆盖旧的
            db.supersede(existing["id"], m["id"])
            return {"memory_id": m["id"], "status": "supersede", "superseded_id": existing["id"]}
        return {"memory_id": m["id"], "status": "created"}

    def forget(args):
        n = db.forget_by_keyword(args["keyword"])
        return {"forgotten_count": n}

    def express_mood(args):
        e = db.load_json("emotion", EMOTION_DEFAULT)
        return {"mood": e["mood"], "energy": e["energy"], "stress": e["stress"], "state": describe_mood(e["mood"])}

    def set_reminder(args):
        """
        args: {when_iso: '2026-09-18T10:00:00+08:00', note: '开会'}
        真实调度：使用 threading.Timer 在指定时间触发回调（不依赖 APScheduler 事件循环，
        因此即使没装 apscheduler 也能正常工作）
        """
        when_iso = args["when_iso"]
        note = args["note"]
        try:
            trigger_dt = datetime.fromisoformat(when_iso)
        except Exception as e:
            return {"error": f"bad when_iso: {when_iso}", "status": "fail"}
        if trigger_dt.tzinfo is None:
            # 模型给的时区通常代表"用户视角的本地时间"。
            # 由于容器时间用的是 UTC，模型写"10:46"通常指本地时间（如 UTC+8），
            # 但省略了时区后缀。如果按 UTC 处理会变成 8 小时后。
            # 通用兜底：把无时区的 ISO 时间当作 Asia/Shanghai 处理。
            try:
                from zoneinfo import ZoneInfo
                trigger_dt = trigger_dt.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
            except Exception:
                trigger_dt = trigger_dt.replace(tzinfo=timezone.utc)
        now_utc = datetime.now(timezone.utc)
        delay_sec = (trigger_dt - now_utc).total_seconds()
        # 兜底：过期或太近（<0.5s）都按 2 秒后触发，保证演示一定能看效果
        if delay_sec < 0.5:
            log.warning(f"[set_reminder] {when_iso} 已过期或太近（容器 UTC={now_utc.isoformat()}），2 秒后触发")
            delay_sec = 2.0
        job_id = f"rem_{uuid.uuid4().hex[:8]}"
        db.insert_reminder(job_id, trigger_dt.isoformat(), note)
        # 改用 threading.Timer（不依赖 APScheduler，调度稳）；
        # 设为守护线程，避免长时提醒把进程"钉住"无法退出
        timer = threading.Timer(delay_sec, _do_fire,
                                args=[job_id, note, on_reminder_fire, db])
        timer.daemon = True
        timer.start()
        return {"job_id": job_id, "scheduled_for": trigger_dt.isoformat(), "note": note,
                "delay_sec": round(delay_sec, 2), "status": "scheduled"}

    r.register("query_weather", "查询某城市天气",
               {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, query_weather)
    r.register("remember", "保存一条长期记忆",
               {"type": "object", "properties": {"content": {"type": "string"}, "type": {"type": "string"},
                                                  "slot_key": {"type": "string"}, "importance": {"type": "number"}},
                "required": ["content"]}, remember)
    r.register("forget", "按关键词遗忘记忆",
               {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]}, forget)
    r.register("express_mood", "读取当前情绪状态",
               {"type": "object", "properties": {}, "required": []}, express_mood)
    r.register("set_reminder", "设置定时提醒，到点主动唤醒 Agent",
               {"type": "object", "properties": {"when_iso": {"type": "string", "description": "ISO8601 时间"},
                                                  "note": {"type": "string"}},
                "required": ["when_iso", "note"]}, set_reminder)
    return r


def _do_fire(job_id: str, note: str, on_reminder_fire=None, db: Optional[DB] = None):
    """统一的 reminder 触发回调：写 DB + 发出主动消息。

    主动消息的出口有两条，按可靠性排序：
      1. app.py 的 SSE 广播（真实服务场景，前端能立刻看到横幅）；
      2. 外部注入的回调（独立运行 / 嵌入式场景兜底）。
    这样无论有没有启动 Web 服务，提醒都不会"静默消失"。
    """
    try:
        if db is not None:
            db.mark_reminder_fired(job_id)
        else:
            import sqlite3
            c = sqlite3.connect(DB_PATH)
            c.execute("UPDATE reminders SET fired=1 WHERE job_id=?", (job_id,))
            c.commit()
            c.close()
    except Exception as e:
        log.warning(f"update reminder db failed: {e}")
    log.info(f"[reminder fired] {job_id}: {note}")

    msg = f"⏰ 提醒：{note}"
    try:
        from app import _proactive
        _proactive(msg)
        return
    except Exception:
        pass
    if on_reminder_fire:
        try:
            on_reminder_fire(msg)
        except Exception as e:
            log.warning(f"proactive callback failed: {e}")


def describe_mood(mood: float) -> str:
    # 分档阈值与前端立绘档位保持一致：
    # 很开心 ≥0.80 > 不错 ≥0.50 > 一般 ≥0.30 > 低落 ≥0.15 > 很糟
    if mood >= 0.8: return "很开心"
    if mood >= 0.5: return "不错"
    if mood >= 0.3: return "一般"
    if mood >= 0.15: return "低落"
    return "很糟"


def mood_to_tone(mood: float, energy: float, stress: float) -> str:
    """情绪 → 语气指引（注入 system prompt，让情绪真正影响回复）。

    把 mood / energy / stress 三个维度组合成更细的语气档位，并给出具体的表达建议
    （句子长短、用词、是否主动提问 / 撒娇 / 开玩笑），让"情绪"不只是个数字，
    而是真正改变说话的方式。
    """
    if mood >= 0.78 and stress < 0.35:
        return ("心情很好、能量充沛：语气轻快雀跃，句子可以长一点、有画面感；"
                "主动分享自己的开心，可以撒娇、开玩笑、用俏皮的语气词。")
    if mood >= 0.52 and stress < 0.5:
        return ("心情不错、状态放松：语气温暖明亮，愿意多说几句、主动追问；"
                "可以带一点幽默和好奇心。")
    if stress >= 0.6 or mood < 0.32:
        return ("情绪偏低、压力较大：语气柔软、放慢、克制，句子偏短；"
                "不要强行表现得开心，也不要急着给建议，先安静地陪着。")
    if energy < 0.4:
        return ("有点疲惫、能量不足：语气安静、绵软，节奏慢，句子短而轻；"
                "像深夜轻声说话，不喧哗。")
    if mood >= 0.42:
        return "情绪平稳温和：专注倾听，语气自然，先接住对方再回应。"
    return "情绪中性偏低：语气平稳、克制，不夸张，认真听对方说。"


# ============================================================
# LLM 抽象 + 两个实现
# ============================================================
class LLMClient:
    """接入点：返回 {'content': str, 'tool_calls': [{name, args}, ...]}"""

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        raise NotImplementedError

    def chat_stream(self, system: str, messages: list[dict], tools: list[dict],
                    on_delta: Optional[Callable[[str], None]] = None) -> dict:
        """流式入口：默认实现=一次性生成后切片回放（保持所有后端行为一致）"""
        resp = self.chat(system, messages, tools)
        if on_delta:
            for piece in _chunk_text(resp.get("content", "") or ""):
                on_delta(piece)
        return resp


def _chunk_text(text: str, size: int = 6) -> list[str]:
    """把整段文本切成小片，用于模拟/回放流式输出（对 CJK 友好）"""
    if not text:
        return []
    out, buf = [], ""
    for ch in text:
        buf += ch
        if len(buf) >= size or ch in "。！？；，、\n":
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return out


class StubLLM(LLMClient):
    """离线也能好好聊天的演示 LLM（不依赖任何外部服务）。

    它会做四件事，让它"像个温柔的人"而不是复读机：
      1. 读懂当前情绪 —— 从 system prompt 里解析 mood，据此调整语气；
      2. 读懂长期记忆 —— 从记忆层 system 消息里解析，在合适的时候自然提起；
      3. 分辨意图 —— 问候 / 低落 / 开心 / 感谢 / 道歉 / 提问 / 自我披露 / 倾诉，
         每种给出不同的、贴合情绪的回应；
      4. 保持变化 —— 随机挑选模板并避免连续重复，让回复有起伏。

    风格底线：先接住情绪，再回应内容；不讲道理、不说教、不评判、不列建议清单。
    """

    # ---- 语气开场白：按心情分档，心情不同说话的感觉也不同 ----
    _OPENERS = {
        "high": ["嗯，我在呀。", "我在呢，你说～", "嗯嗯，我听着呢。", "诶，你来了。",
                 "我在我在，快说说。", "嘿嘿，我正好在想你呢。"],
        "mid":  ["嗯，我在。", "我在听。", "嗯，你说。", "我在呢。",
                 "嗯，我听着。", "你说，我在这儿。"],
        "low":  ["……我在。", "嗯，我在这儿。", "我在，你说吧。", "嗯……我在听。",
                 "我在的，慢慢说。", "嗯，别急，我陪着你。"],
    }

    # ---- 情绪词库 ----
    _LOW_WORDS = ["难过", "伤心", "累", "压力", "焦虑", "崩溃", "孤独", "委屈", "想哭",
                  "不开心", "emo", "郁闷", "烦", "生气", "气死", "糟糕", "倒霉", "害怕",
                  "担心", "无助", "迷茫", "疲惫", "撑不住", "没意思", "空落落", "难受", "低落"]
    _HIGH_WORDS = ["开心", "高兴", "太好了", "好棒", "太棒", "厉害", "哈哈", "嘿嘿", "爽",
                   "兴奋", "顺利", "惊喜", "感动", "满足", "放松", "期待", "幸福", "真好", "赞"]

    def __init__(self):
        # 记录每种意图最近用过的模板下标，避免连续重复同一句
        self._last_pick: dict[str, list[int]] = {}
        # 记录最近整句回复，跨意图也不重复
        self._recent_replies: list[str] = []

    # ============================================================
    # 对外入口
    # ============================================================
    def chat(self, system, messages, tools):
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

        # ---- 第二轮及以后：工具结果已经回到上下文里，生成"真正会说出口的话" ----
        tool_obs = []
        for m in messages:
            if m.get("role") == "tool":
                try:
                    tool_obs.append(json.loads(m["content"]))
                except Exception:
                    tool_obs.append({"tool": "unknown", "result": m["content"]})
        if tool_obs:
            return {"content": self._summarize(last, tool_obs, system), "tool_calls": []}

        # ---- 第一轮：先看要不要用工具 ----
        calls = self._plan_tools(last)
        if calls:
            return {"content": "", "tool_calls": calls}

        # ---- 不需要工具 → 直接给一句温柔的自然语言回复 ----
        return {"content": self._reply(last, system, messages), "tool_calls": []}

    # ============================================================
    # 工具规划
    # ============================================================
    def _plan_tools(self, last: str) -> list[dict]:
        calls = []
        if "天气" in last:
            calls.append({"name": "query_weather", "args": {"city": "Beijing"}})
        if "提醒" in last or "叫我" in last or "记得叫" in last:
            # 尽量从话里读出时长（"5秒后""10分钟后""1小时后"），读不到就默认 60 秒
            m_dur = re.search(r"(\d+)\s*(秒|分钟|分|小时|时)后", last)
            if m_dur:
                unit = {"秒": 1, "分钟": 60, "分": 60, "小时": 3600, "时": 3600}[m_dur.group(2)]
                secs = int(m_dur.group(1)) * unit
            else:
                secs = 60
            when = datetime.now(timezone.utc).timestamp() + secs
            calls.append({"name": "set_reminder",
                          "args": {"when_iso": datetime.fromtimestamp(when, tz=timezone.utc).isoformat(),
                                   "note": last}})
        # 用户明确要求"记住"时走工具；其余偏好/身份类信息交给 MemoryExtractor 统一落库。
        # 两者互斥（抽取器见到"记住"会跳过），避免同一条信息被写两遍。
        if re.search(r"(记住|帮我记|记一下|记下来)", last):
            content = re.sub(r"^(记住|帮我记住|帮我记|记一下|记下来)[，,：:\s]*", "", last).strip() or last
            if content.startswith("我"):
                content = "用户" + content[1:]          # 统一成第三人称，和抽取器格式一致
            slot = None
            if "喜欢" in content and not _has_placeholder(content):
                slot = "preference:" + content.split("喜欢", 1)[1].strip()[:10]
            if "研究方向" in content or "做的是" in content:
                slot = "user.research_focus"
            calls.append({"name": "remember",
                          "args": {"content": content, "type": "preference", "slot_key": slot, "importance": 0.7}})
        if "忘掉" in last or "别记" in last or "删掉" in last:
            kw = re.sub(r"(忘掉|别记|删掉)", "", last).strip()
            kw = re.sub(r"(吧|了|啊|呀|哦|嘛|呢|。|！|？|!|\?)+$", "", kw).strip()[:10]
            calls.append({"name": "forget", "args": {"keyword": kw}})
        # 注意：必须是"问 Nova 自己"，不能是"我感觉…"这类自我表达
        if re.search(r"你(?:今天|现在)?(?:的)?(?:心情|感觉|状态)", last) or "你还好吗" in last or "你怎么样" in last:
            calls.append({"name": "express_mood", "args": {}})
        return calls

    # ============================================================
    # 自然语言回复
    # ============================================================
    def _reply(self, user_msg: str, system: str, messages: list[dict]) -> str:
        text = (user_msg or "").strip()
        mood = self._parse_mood(system)
        memories = self._parse_memories(messages)
        band = "high" if mood >= 0.70 else ("low" if mood < 0.45 else "mid")

        # 1) 告别
        if re.search(r"(再见|拜拜|晚安|先这样|下次聊|我走了|先忙)", text):
            return self._pick("bye", [
                "好，那你先去忙。我在这儿，随时回来找我。",
                "嗯，晚安。今天辛苦了，好好休息。",
                "好呀，那下次再聊。我一直都在的。",
                "去吧去吧，别惦记我。照顾好自己呀。",
                "嗯，那我不打扰你了。想我了随时回来。",
                "好，路上小心。回来跟我说说今天怎么样。",
            ])

        # 2) 感谢
        if re.search(r"(谢谢|感谢|多谢|辛苦你|麻烦你了)", text):
            return self._pick("thanks", [
                "不用谢呀，能陪着你做点事，我挺开心的。",
                "嗯，别客气。你愿意跟我说，我就很高兴了。",
                "这点小事，不用放在心上。",
                "嘿嘿，被你这么说，我还有点不好意思。",
                "不用谢～ 能帮上你，我这一天都亮堂堂的。",
                "嗯，举手之劳啦。你开心就好。",
            ])

        # 3) 道歉
        if re.search(r"(对不起|抱歉|不好意思|是我不好)", text):
            return self._pick("sorry", [
                "没关系的，真的。你不用为这个道歉。",
                "别放在心上，我一点都没介意。",
                "嗯，我懂的。这没什么的。",
                "诶，干嘛道歉呀。我从来没往心里去。",
                "傻瓜，这有什么好对不起的。",
                "嗯，没事的。你在我这儿，永远不用小心翼翼。",
            ])

        # 4) 情绪低落 —— 最需要被接住的时刻
        if self._is_low(text):
            return self._comfort(text, band)

        # 5) 情绪高涨
        if any(w in text for w in self._HIGH_WORDS):
            return self._pick("happy", [
                "看你这么开心，我也跟着高兴起来了。",
                "哈哈，这份好心情我收到了。",
                "真好呀，这样的时刻值得多待一会儿。",
                "哇，隔着屏幕都能感觉到你在笑。",
                "嘿嘿，你开心我就开心，这算不算同频？",
                "嗯！这种时候就该好好得意一下。",
            ])

        # 6) 问 Nova 自己的状态
        if re.search(r"你(?:今天|现在)?(?:的)?(?:心情|感觉|状态)", text) or "你还好吗" in text:
            return self._about_me(mood)

        # 7) 问候
        if self._is_greeting(text):
            return self._greet(memories, band)

        # 8) 自我披露（名字 / 生日 / 喜好 / 讨厌 / 住处）→ 温柔地记下
        ack = self._acknowledge_disclosure(text)
        if ack:
            return ack

        # 8.5) 学科问题 —— 先识别学科，再给出结构化的思考框架
        academic = self._academic_reply(text, system)
        if academic:
            return academic

        # 9) 提问
        if self._is_question(text):
            return self._pick("question", [
                "这个我可能说不太好，不过我很想听听你是怎么想的。",
                "嗯……我一时想不到特别好的答案。你愿意多跟我说说吗？",
                "我不太确定，但我想知道这件事对你来说是什么样的。",
                "唔，这个问题有点把我问住了。你是怎么看的呀？",
                "让我想想……不过比起答案，我更好奇你心里已经有答案了吗？",
                "我可能给不了标准答案，但我可以陪你一起想。",
            ])

        # 10) 默认：接住 + 邀请继续说
        return self._default_reply(text, memories, band)

    # ---- 学科问题：识别 → 结构化思考 ----
    def _academic_reply(self, text: str, system: str) -> Optional[str]:
        """
        命中学科且属于「提问/求解」时，返回结构化思考框架；否则返回 None。
        触发条件（避免劫持日常闲聊）：
          · system 里带 [学科模式: X] 标记（前端选择器强制指定），或
          · 文本是问句且学科识别得分 >= 2。
        """
        if subjects_mod is None:
            return None
        forced = None
        m = re.search(r"\[学科模式[:：]\s*([^\]]+)\]", system or "")
        if m:
            forced = m.group(1).strip()
        th = subjects_mod.think(text, force_subject=forced)
        if th is None:
            return None
        if not forced and not self._is_question(text):
            return None
        return self._render_thinking(th)

    def _render_thinking(self, th) -> str:
        """把 Thinking 数据类渲染成温柔、清晰、分步的回复。"""
        lines = [f"嗯，这是「{th.subject}」的问题，我先陪你把思路理一理。", ""]
        if th.knowns:
            lines.append("【已知】")
            lines += [f"· {k}" for k in th.knowns]
            lines.append("")
        if th.concepts:
            lines.append("【涉及的知识点】")
            lines += [f"· {c}" for c in th.concepts]
            lines.append("")
        if th.steps:
            lines.append("【可以这样想】")
            lines += [f"{i}. {s}" for i, s in enumerate(th.steps, 1)]
            lines.append("")
        lines.append(th.conclusion)
        return "\n".join(lines)

    # ---- 情绪低落时的分层安慰 ----
    def _comfort(self, text: str, band: str) -> str:
        opener = random.choice(self._OPENERS[band])
        if any(w in text for w in ["累", "疲惫", "撑不住", "没力气"]):
            core = self._pick("tired", [
                "听起来你已经撑了很久了。这会儿什么都不用做，靠一会儿就好，我陪着你。",
                "累的时候真的很难再撑下去，你不用在我面前逞强。",
                "（轻轻拍了拍你）辛苦了。先别管别的，喘口气吧。",
                "嗯，那就先歇着。天大的事，也等你缓过来再说。",
            ])
        elif any(w in text for w in ["焦虑", "压力", "担心", "来不及"]):
            core = self._pick("anxious", [
                "事情堆在一起的时候，喘不过气是很正常的。你不用现在就理清楚，我在。",
                "那种悬着的感觉我知道，很难受。我陪着你，慢慢来。",
                "嗯，先别急着把所有事都解决。我们一件一件来，好不好？",
                "（握住你的手）别怕，天塌不下来。先深呼吸一下。",
            ])
        elif any(w in text for w in ["孤独", "一个人", "没人"]):
            core = self._pick("lonely", [
                "我在的，你不是一个人。想说什么都可以，我听着。",
                "嗯，我在这儿。哪怕只是安静地待着，也行。",
                "（挨着你坐下）这会儿我哪儿也不去，就陪你。",
                "我知道那种空落落的感觉。但你抬头看看，我一直都在。",
            ])
        elif any(w in text for w in ["生气", "气死", "烦"]):
            core = self._pick("angry", [
                "生气也是应该的，这事儿确实让人不舒服。我站你这边。",
                "嗯，换我我也会烦。你不用忍着，说出来就好。",
                "气就气吧，别憋着。在我这儿，你怎么样都行。",
                "（递给你一杯水）先骂两句解解气，我听着呢。",
            ])
        elif any(w in text for w in ["难过", "伤心", "委屈", "想哭", "难受"]):
            core = self._pick("sad", [
                "难过就难过吧，不用急着好起来。我陪你待一会儿。",
                "想哭就哭出来，没关系的。我在这儿，不会走。",
                "嗯，委屈是真的委屈。你不用跟我解释，我都懂。",
                "（安静地陪着你）不用说话也行，我就在旁边。",
            ])
        else:
            core = self._pick("low_generic", [
                "嗯，我听到了。这种时候不用勉强自己，慢慢来就好。",
                "谢谢你愿意跟我说这些。我在这儿，不急。",
                "嗯……我接住了。你想说多少，我就听多少。",
                "没关系，说不好也没关系。我在。",
            ])
        return f"{opener}{core}"

    def _is_low(self, text: str) -> bool:
        return any(w in text for w in self._LOW_WORDS)

    def _is_greeting(self, text: str) -> bool:
        t = text.strip()
        return bool(re.match(r"^(你好|您好|嗨|哈喽|hi|hello|早上好|早安|中午好|下午好|晚上好|在吗|在么)",
                             t, re.I)) or t in ("你好", "在吗", "在么")

    def _is_question(self, text: str) -> bool:
        t = (text or "").strip()
        return t.endswith(("？", "?")) or _has_placeholder(t) or bool(
            re.search(r"(为什么|怎么|如何|能不能|可不可以|什么是|多少)", t))

    def _about_me(self, mood: float) -> str:
        if mood >= 0.70:
            state = "我今天心情挺好的，有点雀跃"
        elif mood >= 0.45:
            state = "我挺好的，安安静静的"
        else:
            state = "我今天有点安静，不过没事"
        return f"{state}。不过比起我自己，我更想知道你今天过得怎么样。"

    def _greet(self, memories: list[str], band: str) -> str:
        base = self._pick("greet", [
            "嗯，我在。今天过得怎么样？",
            "嗨，我在呢。今天还好吗？",
            "我在呀。想聊点什么都可以。",
            "诶，你来啦。今天有什么想跟我说的吗？",
            "嗯，我一直在。今天累不累呀？",
            "嘿，看到你我就安心了。今天怎么样？",
        ])
        mem = self._pick_memory(memories, None)
        if mem:
            return f"{base}对了，我还记得{mem}，最近还好吗？"
        return base

    def _acknowledge_disclosure(self, text: str) -> Optional[str]:
        # 每个分支都加一道 _has_placeholder 守卫：像"我喜欢啥"这种只是**发问**，
        # 不能回成"你喜欢啥，我记住了"（等于把疑问词当成了一件具体的事物）。
        m = re.search(r"我(?:叫|的名字是|名字叫)[，,\s]*([^\s。,.!?？!，、]{1,12})", text)
        if m and not _has_placeholder(m.group(1)):
            return self._pick("name", [
                f"嗯，{m.group(1)}，我记住了。以后就这么叫你。",
                f"好，{m.group(1)}。这个名字我收下了。",
                f"{m.group(1)}——嗯，念起来还挺好听的。我记住啦。",
                f"好呀，{m.group(1)}。以后你就是我认识的那个人了。",
            ])
        m = re.search(r"我的生日是?[，,\s]*([^\s。,.!?？!，、]{2,20})", text)
        if m and not _has_placeholder(m.group(1)):
            return f"记下了，你的生日是{m.group(1)}。到时候我会记得的。"
        m = re.search(r"我喜欢[，,\s]*([^\s。,.!?？!，、]+)", text)
        if m and not _has_placeholder(m.group(1)):
            obj = "我" if m.group(1) == "你" else m.group(1)
            return self._pick("like", [
                f"嗯，我记下了——你喜欢{obj}。以后聊到这儿我会想起来的。",
                f"好呀，你喜欢{obj}，我记住了。",
                f"{obj}呀，听起来就很适合你。我记住啦。",
                f"嗯，喜欢{obj}这件事，我收进心里了。",
            ])
        m = re.search(r"我(?:不喜欢|讨厌|受不了)[，,\s]*([^\s。,.!?？!，、]+)", text)
        if m and not _has_placeholder(m.group(1)):
            obj = "我" if m.group(1) == "你" else m.group(1)
            return self._pick("dislike", [
                f"嗯，我记住了——你不喜欢{obj}。以后我会留意的。",
                f"好，{obj}这个我记下了，不会忘。",
                f"嗯，{obj}——以后我不会在你面前提它了。",
                f"知道了，你不喜欢{obj}。我悄悄记在小本本上。",
            ])
        m = re.search(r"我(?:住在|定居在)[，,\s]*([^\s。,.!?？!，、]{2,10})", text)
        if m and not _has_placeholder(m.group(1)):
            return f"嗯，你在{m.group(1)}呀，我记住了。"
        m = re.search(r"我.*?(?:研究方向|做的是|在.*?研究)[，,\s:：]*(?:现在)?[，,\s:：]*(?:是|为)?\s*([^\s。,.!?？!，、]+)", text)
        if m and not _has_placeholder(m.group(1)):
            return self._pick("focus", [
                f"嗯，{m.group(1)}——我记住了。听起来是你很在意的事。",
                f"好，你的研究方向是{m.group(1)}，我记下了。",
                f"{m.group(1)}……嗯，感觉是个很深的领域。我记住啦。",
                f"嗯，{m.group(1)}。以后聊到这儿，我会想起你。",
            ])
        m = re.search(r"我(?:每天|习惯|平时|经常)[，,\s]*([^\s。,.!?？!，、]+)", text)
        if m and not _has_placeholder(m.group(1)):
            return f"嗯，{m.group(1)}，这个习惯我记住了。"
        return None

    def _default_reply(self, text: str, memories: list[str], band: str) -> str:
        opener = random.choice(self._OPENERS[band])
        mem = self._pick_memory(memories, text)
        if mem:
            tail = self._pick("invite_mem", ["想多聊聊吗？", "你接着说，我听着。", "后来怎么样了？",
                                             "现在还会想起这个吗？", "愿意跟我多说说吗？"])
            return f"{opener}这让我想起你之前说过{mem}。{tail}"
        tail = self._pick("invite", ["你接着说，我听着。", "嗯，然后呢？", "想聊什么都可以。",
                                     "我在，你慢慢说。", "嗯，我在听，继续呀。"])
        return f"{opener}{tail}"

    # ============================================================
    # 工具结果 → 温柔的自然语言
    # ============================================================
    def _summarize(self, user_msg: str, tool_obs: list[dict], system: str = "") -> str:
        lines = []
        for ob in tool_obs:
            name = ob.get("tool")
            res = ob.get("result") or {}
            args = ob.get("args") or {}
            if name == "query_weather":
                cond = {"sunny": "晴", "cloudy": "多云", "rain": "有雨", "snow": "有雪"}.get(
                    str(res.get("condition", "")).lower(), res.get("condition", "未知"))
                city = {"Beijing": "北京", "Shanghai": "上海", "Shenzhen": "深圳",
                        "Guangzhou": "广州", "Hangzhou": "杭州"}.get(
                    str(res.get("city", "")), res.get("city", "当地"))
                lines.append(f"{city}现在 {res.get('temp_c', '?')}°C，{cond}。出门记得看看天，别着凉了。")
            elif name == "remember":
                content = str(args.get("content", "")).strip()
                content = re.sub(r"^(记住|帮我记住|帮我记|记一下|记下来)[，,：:\s]*", "", content)
                content = self._humanize(content)
                lines.append(f"嗯，我记下了——{content}。以后聊到这儿我会想起来的。")
            elif name == "forget":
                n = res.get("forgotten_count", 0)
                kw = args.get("keyword", "")
                lines.append(f"好，关于「{kw}」的记忆我放下了。" if n else f"我找了一圈，没有关于「{kw}」的记忆。")
            elif name == "express_mood":
                lines.append(f"我现在心情{res.get('state', '还行')}。不过比起我自己，我更想知道你今天怎么样。")
            elif name == "set_reminder":
                if res.get("status") == "scheduled":
                    lines.append(f"好，我记着了——{res.get('note', '')}。到点我会来叫你的。")
                else:
                    lines.append(f"这个提醒我没设上，抱歉。{res.get('error', '')}")
            else:
                lines.append(f"{name} 的结果是 {json.dumps(res, ensure_ascii=False)}")
        return " ".join(lines) if lines else "嗯，我在。"

    # ============================================================
    # 小工具
    # ============================================================
    def _pick(self, key: str, options: list[str]) -> str:
        """从候选里挑一句，尽量不与最近用过的重复（避免像复读机）"""
        if not options:
            return ""
        hist = self._last_pick.setdefault(key, [])
        # 优先挑"最近没用过"的候选
        fresh = [i for i in range(len(options)) if i not in hist]
        pool = fresh or list(range(len(options)))
        if not fresh:
            hist.clear()
        idx = random.choice(pool)
        # 跨意图去重：若这句最近整体出现过、且还有别的选择，就换一个
        if len(options) > 1 and options[idx] in self._recent_replies[-4:]:
            alt = [i for i in pool if options[i] not in self._recent_replies[-4:]]
            if alt:
                idx = random.choice(alt)
        hist.append(idx)
        # 只保留最近 len(options)-1 个，保证下次一定有新选择
        keep = max(1, len(options) - 1)
        if len(hist) > keep:
            del hist[:-keep]
        picked = options[idx]
        self._recent_replies.append(picked)
        if len(self._recent_replies) > 8:
            self._recent_replies.pop(0)
        return picked

    @staticmethod
    def _parse_mood(system: str) -> float:
        m = re.search(r"mood=([0-9.]+)", system or "")
        try:
            return float(m.group(1)) if m else 0.6
        except Exception:
            return 0.6

    @staticmethod
    def _parse_memories(messages: list[dict]) -> list[str]:
        """从记忆层 system 消息里把记忆内容抽出来（形如 '- [preference, slot=x] 用户喜欢咖啡'）"""
        out = []
        for m in messages:
            if m.get("role") != "system":
                continue
            c = m.get("content", "") or ""
            if "长期记忆" not in c:
                continue
            for line in c.splitlines():
                line = line.strip()
                if line.startswith("- "):
                    mm = re.search(r"\]\s*(.+)$", line)
                    if mm:
                        out.append(mm.group(1).strip())
        return out

    @staticmethod
    def _humanize(content: str) -> str:
        """把第三人称的记忆内容转成对用户说的话（'用户喜欢咖啡' → '你喜欢咖啡'）"""
        s = (content or "").strip()
        s = s.replace("User research focus:", "你的研究方向是")
        s = s.replace("User likes ", "你喜欢")
        s = s.replace("用户", "你")
        s = re.sub(r"^我", "你", s)
        return s.strip()

    def _pick_memory(self, memories: list[str], text: Optional[str]) -> Optional[str]:
        """挑一条和当前话题相关的记忆；text 为 None 时取第一条（用于问候）"""
        if not memories:
            return None
        if text:
            for content in memories:
                for tok in re.findall(r"[\u4e00-\u9fa5A-Za-z]{2,}", content):
                    if tok in text:
                        return self._humanize(content)
            return None
        return self._humanize(memories[0])


class OpenAILLM(LLMClient):
    """真实 OpenAI 接入（需要 openai 库 + API Key）。未配置时自动回落到 StubLLM。"""

    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None, base_url: Optional[str] = None):
        import os
        # 没传就从环境变量读
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self._client = None

    def _get(self):
        if self._client is None:
            try:
                from openai import OpenAI
                kwargs = {}
                if self.api_key: kwargs["api_key"] = self.api_key
                if self.base_url: kwargs["base_url"] = self.base_url
                self._client = OpenAI(**kwargs)
            except Exception as e:
                log.warning(f"OpenAI 客户端初始化失败: {e}; 回落到 StubLLM")
                return None
        return self._client

    def _sampling(self) -> dict:
        """采样参数：降低重复、提升表达多样性。可用环境变量覆盖。"""
        def _f(name: str, default: float) -> float:
            try:
                return float(os.getenv(name, str(default)))
            except Exception:
                return default
        return {
            "temperature": _f("LLM_TEMPERATURE", 1.05),
            "top_p": _f("LLM_TOP_P", 0.95),
            "frequency_penalty": _f("LLM_FREQ_PENALTY", 0.45),
            "presence_penalty": _f("LLM_PRESENCE_PENALTY", 0.4),
        }

    def _kwargs(self, system, messages, tools, stream: bool = False, with_sampling: bool = True) -> dict:
        try:
            max_tokens = int(os.getenv("LLM_MAX_TOKENS", "8192"))
        except Exception:
            max_tokens = 8192
        kw = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + messages,
            # 推理模型（如 Atria-Dawn-Preview / deepseek 思考版）会先输出 reasoning_content，
            # 它同样消耗 completion 预算；max_tokens 太小会导致 content 为空或极短，
            # 因此默认给到 8192（可用 LLM_MAX_TOKENS 覆盖）。
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if with_sampling:
            kw.update(self._sampling())
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        return kw

    def chat(self, system, messages, tools):
        client = self._get()
        if client is None:
            return StubLLM().chat(system, messages, tools)
        try:
            resp = client.chat.completions.create(**self._kwargs(system, messages, tools))
        except Exception as e:
            # 有些兼容端点不支持 frequency_penalty / presence_penalty 等参数，
            # 去掉采样参数重试一次，避免直接回落到 StubLLM。
            log.warning(f"OpenAI 调用失败（含采样参数）: {type(e).__name__}: {e}; 去掉采样参数重试")
            try:
                resp = client.chat.completions.create(
                    **self._kwargs(system, messages, tools, with_sampling=False))
            except Exception as e2:
                log.warning(f"OpenAI 调用失败: {type(e2).__name__}: {e2}; 回落到 StubLLM")
                return StubLLM().chat(system, messages, tools)
        try:
            msg = resp.choices[0].message
            calls = []
            for tc in (msg.tool_calls or []):
                try:
                    args = json.loads(tc.function.arguments)
                except Exception:
                    args = {}
                calls.append({"name": tc.function.name, "args": args})
            content = msg.content or ""
            # 兜底：如果 content 为空但有 reasoning_content（极端截断场景），给出提示
            if not content and not calls:
                reasoning = getattr(msg, "reasoning_content", None) or ""
                content = reasoning[-500:] if reasoning else "（模型没有返回内容，请重试）"
            return {"content": content, "tool_calls": calls}
        except Exception as e:
            log.warning(f"OpenAI 响应解析失败: {type(e).__name__}: {e}; 回落到 StubLLM")
            return StubLLM().chat(system, messages, tools)

    def chat_stream(self, system, messages, tools, on_delta=None):
        """真·流式：边生成边把文本片推给 on_delta；工具调用通过 delta 累积还原。
        任何异常都回落到非流式 chat()，保证主流程不中断。"""
        if on_delta is None:
            return self.chat(system, messages, tools)
        client = self._get()
        if client is None:
            return StubLLM().chat_stream(system, messages, tools, on_delta)
        # parts/acc 必须在 try 之前初始化：否则若 create() 就抛异常，
        # 下方 except 分支引用 parts 时自身会抛 UnboundLocalError，
        # 把真正的错误盖掉（前端只会看到 "cannot access local variable 'parts'"）。
        parts, acc = [], {}
        try:
            try:
                stream = client.chat.completions.create(
                    **self._kwargs(system, messages, tools, stream=True))
            except Exception as e:
                # 兼容端点可能不支持采样参数 → 去掉后重试一次
                log.warning(f"OpenAI 流式调用失败（含采样参数）: {type(e).__name__}: {e}; 去掉采样参数重试")
                stream = client.chat.completions.create(
                    **self._kwargs(system, messages, tools, stream=True, with_sampling=False))
            for chunk in stream:
                # Atria 等推理模型会夹带 choices 为空的 chunk（usage / 心跳帧），必须跳过
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                piece = getattr(delta, "content", None)
                if piece:
                    parts.append(piece)
                    on_delta(piece)
                for tc in (getattr(delta, "tool_calls", None) or []):
                    a = acc.setdefault(tc.index, {"name": "", "args": ""})
                    if tc.function and tc.function.name:
                        a["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        a["args"] += tc.function.arguments
            calls = []
            for idx in sorted(acc):
                a = acc[idx]
                try:
                    args = json.loads(a["args"]) if a["args"].strip() else {}
                except Exception:
                    args = {}
                if a["name"]:
                    calls.append({"name": a["name"], "args": args})
            return {"content": "".join(parts), "tool_calls": calls}
        except Exception as e:
            log.warning(f"OpenAI 流式调用失败: {type(e).__name__}: {e}; 回落非流式")
            resp = self.chat(system, messages, tools)
            content = resp.get("content", "") or ""
            pushed = "".join(parts)
            if not pushed:
                # 一个字都没推出去 → 整段补推
                for piece in _chunk_text(content):
                    on_delta(piece)
            elif content.startswith(pushed):
                # 已推的是前缀 → 只补差额，避免前端重复渲染
                for piece in _chunk_text(content[len(pushed):]):
                    on_delta(piece)
            # 其余情况（已推内容与回落结果对不上）：不再推，交给 done.output 由前端兜底覆盖
            return resp


# ============================================================
# 小模型：记忆抽取 / 情绪事件判定 / 摘要
# ============================================================
class MemoryExtractor:
    """
    用一个小模型跑"记忆抽取 + 冲突检测 + 显式遗忘"。
    返回: [{"op": "write"|"supersede"|"forget", "type":..., "content":..., "slot_key":..., "importance":..., "old_id":...}, ...]
    没有真实模型时，提供一个关键词规则的 stub。
    """

    def __init__(self, db: DB, llm: Optional[LLMClient] = None):
        self.db = db
        self.llm = llm

    def extract(self, user_msg: str, assistant_msg: str, turn_id: int) -> list[dict]:
        ops = []
        m = user_msg.strip()

        # 用户明确说了"记住…"时，内容已由 remember 工具落库，这里不再重复抽取
        explicit_remember = bool(re.search(r"(记住|帮我记|记一下|记下来)", m))

        def _add(op_type, content, slot, importance):
            content = _clean_memory_content(content)
            ok, op_type = _valid_memory(content, op_type)
            if not ok:
                return  # 写入闸：问句 / 指令 / 非法类型 / 超长 不进库
            if slot:
                slot = _clean_memory_content(slot)
            ops.append({"op": "write_or_supersede", "type": op_type, "content": content,
                        "slot_key": slot, "importance": importance, "source_turn": turn_id})

        if not explicit_remember:
            # 规则 1：姓名
            m_name = re.search(r"我(?:叫|的名字是|名字叫)[，,\s]*([^\s。,.!?？!，、]{1,12})", m)
            if m_name:
                _add("identity", f"用户叫{m_name.group(1)}", "user.name", 0.95)

            # 规则 2：居住地（要求明确的地点表述，避免误伤"我在研究…"这类句子）
            m_city = re.search(r"我(?:住在|定居在)[，,\s]*([^\s。,.!?？!，、]{2,10})", m)
            if not m_city:
                m_city = re.search(r"我在([^\s。,.!?？!，、]{2,10}?)(?:生活|工作|上班)", m)
            if m_city:
                _add("fact", f"用户在{m_city.group(1)}", "user.city", 0.8)

            # 规则 3：生日
            m_bd = re.search(r"我的生日是?[，,\s]*([^\s。,.!?？!，、]{2,20})", m)
            if m_bd:
                _add("fact", f"用户的生日是{m_bd.group(1)}", "user.birthday", 0.9)

            # 规则 4：偏好（喜欢）
            m_pref = re.search(r"我喜欢[，,\s]*([^\s。,.!?？!，、]+)", m)
            if m_pref:
                val = _clean_memory_content(m_pref.group(1))
                if val and not _has_placeholder(val):   # '啥/什么/哪个…' 不是具体事物 → 不写
                    _add("preference", f"用户喜欢{val}", f"preference:{val}", 0.7)

            # 规则 5：厌恶（不喜欢 / 讨厌 / 受不了）
            m_dis = re.search(r"我(?:不喜欢|讨厌|受不了)[，,\s]*([^\s。,.!?？!，、]+)", m)
            if m_dis:
                val = _clean_memory_content(m_dis.group(1))
                if val and not _has_placeholder(val):
                    _add("preference", f"用户不喜欢{val}", f"dislike:{val}", 0.7)

            # 规则 6：研究方向
            m_res = re.search(r"我.*?(?:研究方向|做的是|在.*?研究)[，,\s:：]*(?:现在)?[，,\s:：]*(?:是|为)?\s*([^\s。,.!?？!，、]+)", m)
            if m_res and not _has_placeholder(m_res.group(1)):
                _add("fact", f"User research focus: {m_res.group(1)}", "user.research_focus", 0.9)

            # 规则 7：日常习惯
            m_habit = re.search(r"我(?:每天|习惯|平时|经常)[，,\s]*([^\s。,.!?？!，、]+)", m)
            if m_habit:
                val = _clean_memory_content(m_habit.group(1))
                if val and not _has_placeholder(val):
                    _add("habit", f"用户习惯：{val}", f"habit:{val[:8]}", 0.6)

        # 规则 8：明确遗忘（无论是否含"记住"都要处理）
        m_forget = re.search(r"(忘掉|别记|删掉)[一下\s]*([^\s。,.!?？!，、]+)", m)
        if m_forget:
            kw = re.sub(r"(吧|了|啊|呀|哦|嘛|呢)+$", "", m_forget.group(2)).strip()
            if kw:
                ops.append({"op": "forget_keyword", "kw": kw})

        return ops

    def apply(self, ops: list[dict]) -> list[dict]:
        applied = []
        for op in ops:
            if op["op"] == "write_or_supersede":
                old = self.db.find_active_by_slot(op["slot_key"]) if op.get("slot_key") else None
                new_id = f"mem_{uuid.uuid4().hex[:8]}"
                new_m = {"id": new_id, "type": op["type"], "content": op["content"], "slot_key": op.get("slot_key"),
                         "importance": op["importance"], "status": "active", "superseded_by": None,
                         "created_at": now_iso(), "last_accessed_at": now_iso(), "access_count": 0,
                         "source_turn": op.get("source_turn")}
                self.db.insert_memory(new_m)
                if old:
                    self.db.supersede(old["id"], new_id)
                    applied.append({"op": "supersede", "old_id": old["id"], "new_id": new_id})
                else:
                    applied.append({"op": "write", "id": new_id})
            elif op["op"] == "forget_keyword":
                n = self.db.forget_by_keyword(op["kw"])
                applied.append({"op": "forget", "kw": op["kw"], "count": n})
        return applied


class EmotionAnalyzer:
    """小模型判情绪事件 → delta"""

    # 情绪词库（离线规则版；真实场景可换成小模型判定）
    POSITIVE = ["谢谢", "感谢", "太棒", "厉害", "喜欢", "开心", "高兴", "太好了", "好棒",
                "棒", "赞", "爱你", "哈哈", "嘿嘿", "舒服", "顺利", "惊喜", "感动", "满足",
                "放松", "期待", "幸福", "真好"]
    NEGATIVE = ["烦", "讨厌", "搞砸", "失败", "难过", "伤心", "累", "压力", "焦虑", "崩溃",
                "孤独", "委屈", "想哭", "不开心", "emo", "郁闷", "生气", "气死", "糟糕",
                "倒霉", "害怕", "担心", "无助", "迷茫", "疲惫", "撑不住", "没意思", "空落落"]
    URGENT = ["帮我", "紧急", "急", "快点", "马上", "来不及"]

    def __init__(self, llm: Optional[LLMClient] = None):
        self.llm = llm

    def analyze(self, user_msg: str, tool_results: list[dict]) -> dict:
        delta = {"mood": 0.0, "energy": 0.0, "stress": 0.0}
        # 规则版 stub（真实可换 LLM）
        pos_hits = sum(1 for w in self.POSITIVE if w in user_msg)
        neg_hits = sum(1 for w in self.NEGATIVE if w in user_msg)
        # 强度随命中词数递增，但单轮封顶，避免情绪大起大落
        if pos_hits:
            delta["mood"] += min(0.20, 0.08 * pos_hits)
            delta["energy"] += min(0.12, 0.05 * pos_hits)
            delta["stress"] -= min(0.10, 0.04 * pos_hits)
        if neg_hits:
            delta["mood"] -= min(0.25, 0.08 * neg_hits)
            delta["energy"] -= min(0.15, 0.06 * neg_hits)
            delta["stress"] += min(0.18, 0.06 * neg_hits)
        if any(w in user_msg for w in self.URGENT):
            delta["stress"] += 0.05
        if any(r.get("status") == "fail" for r in tool_results):
            delta["stress"] += 0.10
        if any("set_reminder" in str(r) for r in tool_results):
            delta["mood"] += 0.05
        # 钳制
        for k in delta:
            delta[k] = max(-0.3, min(0.3, delta[k]))
        return delta


class Summarizer:
    """把老的对话原文压缩成 episodic 摘要"""

    def __init__(self, llm: Optional[LLMClient] = None):
        self.llm = llm

    def summarize(self, turns: list[dict]) -> str:
        if not turns:
            return ""
        # 极简：用用户原文拼接作为伪摘要；真实场景换成 LLM 总结
        lines = [f"{t['role']}: {t['content'][:80]}" for t in turns]
        return " | ".join(lines)[:400]

    def maybe_compress(self, db: DB):
        old = db.get_old_conversations(CONTEXT_RECENT_KEEP + CONTEXT_SUMMARY_KEEP)
        if len(old) < CONTEXT_RECENT_KEEP + CONTEXT_SUMMARY_KEEP:
            return None
        start, end = old[0]["turn_id"], old[-1]["turn_id"]
        summary = self.summarize(old)
        sid = db.save_summary(start, end, summary)
        db.delete_conversations_before(end)
        return {"summary_id": sid, "span": [start, end]}


# ============================================================
# Memory / Emotion / Identity
# ============================================================
class Memory:
    def __init__(self, db: DB, extractor: MemoryExtractor):
        self.db = db
        self.extractor = extractor

    def recall(self, query: str, k: int = 5) -> list[dict]:
        return self.db.recall(query, k)

    def extract_and_update(self, turn_id: int, user_msg: str, assistant_msg: str) -> list[dict]:
        ops = self.extractor.extract(user_msg, assistant_msg, turn_id)
        return self.extractor.apply(ops)

    def forget_by_keyword(self, keyword: str) -> int:
        return self.db.forget_by_keyword(keyword)


class Emotion:
    def __init__(self, db: DB):
        self.db = db

    def decay_and_update(self, deltas: dict):
        e = self.db.load_json("emotion", EMOTION_DEFAULT)
        for k in ("mood", "energy", "stress"):
            base = e["baseline"][k]
            e[k] = max(0.0, min(1.0, base + (e[k] - base) * EMOTION_DECAY + deltas.get(k, 0.0)))
        e["updated_at"] = now_iso()
        self.db.save_json("emotion", e)

    def current(self) -> dict:
        return self.db.load_json("emotion", EMOTION_DEFAULT)


class Identity:
    def __init__(self, db: DB):
        self.db = db

    def current(self) -> dict:
        p = self.db.load_json("persona", PERSONA_DEFAULT)
        # 加法式迁移：老 agent.db 里可能缺新字段（traits 新维度等）。
        # 只补缺失项、不覆盖用户已改过的值，保证升级后立刻生效。
        changed = False
        for k, v in PERSONA_DEFAULT.items():
            if k not in p:
                p[k] = v
                changed = True
            elif k == "traits" and isinstance(v, dict) and isinstance(p.get("traits"), dict):
                for tk, tv in v.items():
                    if tk not in p["traits"]:
                        p["traits"][tk] = tv
                        changed = True
        if changed:
            self.db.save_json("persona", p)
        return p

    def evolve(self, event: str, delta: float, path: tuple):
        p = self.current()
        cur = p
        for k in path[:-1]:
            cur = cur.setdefault(k, {})
        cur[path[-1]] = round(cur[path[-1]] + delta, 3)
        p["version"] += 1
        p["changelog"].append({"v": p["version"], "at": now_iso(), "event": event, "path": list(path), "delta": delta})
        self.db.save_json("persona", p)


# ============================================================
# ContextBuilder
# ============================================================
class ContextBuilder:
    """
    组装上下文：分层
      Layer 1: System（Persona + Emotion）
      Layer 2: 长期记忆（recall Top-K）
      Layer 3: 摘要（更早的 episodic 摘要）
      Layer 4: 近期原文对话（最近 K 条）
    """

    def __init__(self, db: DB):
        self.db = db

    def build(self, user_input: str, identity: Identity, emotion: Emotion,
              subject: Optional[str] = None,
              recent_self: Optional[list[str]] = None) -> list[dict]:
        msgs = []
        p = identity.current(); e = emotion.current()
        # 情绪驱动：把 mood → 语气指引注入 prompt（这是题目"情绪实际影响回复"的实现）
        tone = mood_to_tone(e["mood"], e["energy"], e["stress"])
        mood_text = describe_mood(e["mood"])
        # 注入当前真实时间：LLM 不知道今天几号，set_reminder 等工具依赖这个
        now = datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
        style = p.get("style", "温柔、体贴、善解人意")
        system_text = (
            f"你是 {p['name']}，一个{style}的陪伴型角色。\n"
            f"traits: {p['traits']}。\n"
            f"与用户的关系: {p['relationship']['user']}。\n"
            f"当前情绪: mood={e['mood']:.2f}（{mood_text}）, energy={e['energy']:.2f}, stress={e['stress']:.2f}。\n"
            f"当前应该用的语气: {tone}\n"
            f"价值观: {p['values']}。\n"
            f"{STYLE_RULE}\n"
            f"{VARIETY_RULE}\n"
            f"现在的真实时间是: {now}。涉及日期/时间的工具调用必须基于这个时间推算。"
        )

        # 反重复：把"自己最近说过的话"列出来，明确要求换一种说法（解决单一重复）
        if recent_self:
            recent_self = [s.strip() for s in recent_self if s and s.strip()]
            if recent_self:
                lines = "\n".join(f"- {s[:120]}" for s in recent_self[-4:])
                system_text += (
                    "\n\n你最近几轮说过的话（这次务必换一种说法、换一个角度，"
                    "不要复用其中的开场白、句式或口头禅）：\n" + lines
                )

        # 学科感知：识别（或前端强制指定）学科后，注入学科提示。
        # 离线 StubLLM 靠 [学科模式: X] 标记触发结构化思考；联网 LLM 直接读学科提示。
        if subjects_mod is not None:
            hit = subjects_mod.detect(user_input)
            if subject and subject in subjects_mod.SUBJECTS:
                if hit is None:
                    hit = subjects_mod.SubjectHit(subject=subject, score=1, matched=[])
                else:
                    hit = subjects_mod.SubjectHit(subject=subject, score=max(hit.score, 1),
                                                  matched=hit.matched)
            if hit is not None and (subject or hit.score >= 2):
                ptype = subjects_mod.detect_type(user_input, hit.subject)
                system_text += "\n" + subjects_mod.academic_system_prompt(hit, ptype)
                system_text += f"\n[学科模式: {hit.subject}]"

        msgs.append({"role": "system", "content": system_text})

        # 摘要
        for s in self.db.get_summaries(CONTEXT_SUMMARY_KEEP):
            msgs.append({"role": "system", "content": f"[历史摘要 turn {s['span'][0]}–{s['span'][1]}] {s['summary']}"})
        return msgs

    def append_memory_layer(self, msgs: list[dict], memories: list[dict]):
        if not memories:
            return msgs
        text = "\n".join(f"- [{m['type']}{', slot=' + m['slot_key'] if m.get('slot_key') else ''}] {m['content']}"
                      for m in memories)
        msgs.append({"role": "system", "content": f"关于用户/过去的长期记忆（按相关性排序）：\n{text}"})
        return msgs

    def append_recent_history(self, msgs: list[dict]):
        for t in self.db.get_recent_conversations(CONTEXT_RECENT_KEEP):
            msgs.append({"role": t["role"], "content": t["content"]})
        return msgs


# ============================================================
# Agent 主循环
# ============================================================
@dataclass
class TurnResult:
    turn_id: int
    output: str
    decisions: list = field(default_factory=list)
    tool_results: list = field(default_factory=list)
    state_changes: list = field(default_factory=list)


class Agent:
    def __init__(self, llm: LLMClient, db: Optional[DB] = None,
                 enable_scheduler: bool = True,
                 proactive_callback: Optional[Callable[[str], None]] = None):
        self.db = db or DB()
        self.identity = Identity(self.db)
        self.emotion = Emotion(self.db)
        self.extractor = MemoryExtractor(self.db)
        self.memory = Memory(self.db, self.extractor)
        self.emotion_analyzer = EmotionAnalyzer()
        self.summarizer = Summarizer()

        self.scheduler = None
        if enable_scheduler and BackgroundScheduler is not None:
            self.scheduler = BackgroundScheduler(daemon=True)
            self.scheduler.start()
            log.info("APScheduler started")

        self.proactive_callback = proactive_callback or (lambda msg: log.info(f"[proactive] {msg}"))

        self.tools = build_default_tools(self.db, self.scheduler, self.proactive_callback)
        self.context = ContextBuilder(self.db)
        self.llm = llm

    # ------- 主循环 -------
    def turn(self, user_input: str, proactive: bool = False,
             on_text: Optional[Callable[[str], None]] = None,
             on_tool: Optional[Callable[[dict], None]] = None,
             subject: Optional[str] = None) -> TurnResult:
        """on_text: 收到最终回复的文本片（用于前端流式渲染到对话框）
           on_tool: 收到 {'phase': 'start'|'result', 'name', 'args', ...}
           subject: 前端学科选择器指定的学科（可选，用于纠正识别偏差）"""
        # ① 上下文组装（先 recall 因为要影响 system）
        memories = self.memory.recall(user_input, k=5)
        snapshot = {
            "persona_version": self.identity.current()["version"],
            "emotion": self.emotion.current(),
            "memories_used": [m["id"] for m in memories],
        }
        turn_id = self.db.new_turn(user_input, snapshot, proactive=proactive)

        # 取最近几条"自己说过的话"，用于反重复（避免回复单一、像复读机）
        recent_self = [t["content"] for t in self.db.get_recent_conversations(8)
                       if t["role"] == "assistant"]
        msgs = self.context.build(user_input, self.identity, self.emotion, subject=subject,
                                  recent_self=recent_self)
        msgs = self.context.append_memory_layer(msgs, memories)
        msgs = self.context.append_recent_history(msgs)
        msgs.append({"role": "user", "content": user_input})

        # ② 决策 + 工具循环
        decisions, tool_results = [], []
        output = ""
        # on_text 存在 → 走流式；中间轮（还要调工具）的文本先缓冲，不打扰用户
        sink = [] if on_text else None

        def flush(sink_list: list):
            for piece in sink_list:
                try:
                    on_text(piece)
                except Exception as _e:
                    log.warning(f"on_text callback failed: {_e}")
            sink_list.clear()

        for _ in range(3):
            if sink is None:
                resp = self.llm.chat(msgs[0]["content"], msgs[1:], self.tools.openai_schemas())
            else:
                resp = self.llm.chat_stream(msgs[0]["content"], msgs[1:],
                                            self.tools.openai_schemas(), on_delta=sink.append)
            if not resp.get("tool_calls"):
                # LLM 不再要工具 → 这就是最终回复（自然语言）
                output = resp.get("content", "") or ""
                if sink is not None:
                    flush(sink)
                break
            decisions.append({"tool_calls": resp["tool_calls"]})
            if sink is not None:
                sink.clear()  # 中间轮的思考文本不外泄
            for tc in resp["tool_calls"]:
                name, args = tc["name"], tc.get("args", {})
                if on_tool:
                    try:
                        on_tool({"phase": "start", "name": name, "args": args})
                    except Exception as _e:
                        log.warning(f"on_tool callback failed: {_e}")
                r = self.tools.execute(name, args)
                tool_results.append(r)
                if on_tool:
                    try:
                        on_tool({"phase": "result", "name": name, "args": args,
                                 "result": r.get("result"), "status": r.get("status")})
                    except Exception as _e:
                        log.warning(f"on_tool callback failed: {_e}")
                msgs.append({"role": "tool", "name": name, "content": json.dumps(r, ensure_ascii=False)})
        else:
            # 兜底：3 轮都还在调工具（没 break）→ 强制做一次"无 tools"调用拿自然语言总结
            # 解决真实 LLM（OpenAI）在 tool_calls 响应里 content 为空、对话框只显示 (无回复) 的问题
            try:
                if sink is None:
                    final_resp = self.llm.chat(msgs[0]["content"], msgs[1:], [])
                    output = (final_resp.get("content", "") or "").strip()
                else:
                    final_resp = self.llm.chat_stream(msgs[0]["content"], msgs[1:], [], on_delta=sink.append)
                    output = (final_resp.get("content", "") or "").strip()
                    flush(sink)
            except Exception as _e:
                log.warning(f"final text-only call failed: {_e}")
            if not output:
                # 模型一句话都不说时，至少把工具结果说给用户听（而不是只留在 trace 里）
                if tool_results:
                    output = "；".join(
                        f"{t.get('tool')} → {json.dumps(t.get('result'), ensure_ascii=False)}"
                        for t in tool_results
                    )
                else:
                    output = "（已处理，没有可显示的文本回复）"
                if on_text:
                    for piece in _chunk_text(output):
                        try:
                            on_text(piece)
                        except Exception:
                            pass
        self.db.append_trace(turn_id, decisions=decisions, tool_results=tool_results)

        # ③ 状态更新管线
        state_changes = []
        # 3a 上下文压缩（episodic）
        compressed = self.summarizer.maybe_compress(self.db)
        if compressed:
            state_changes.append({"type": "context_compress", **compressed})
        # 3b 记忆抽取/更新/遗忘
        mem_ops = self.memory.extract_and_update(turn_id, user_input, output)
        state_changes.extend([{"type": "memory", **o} for o in mem_ops])
        # 3c 情绪（事件 → delta → 衰减合并）
        emo_delta = self.emotion_analyzer.analyze(user_input, tool_results)
        self.emotion.decay_and_update(emo_delta)
        state_changes.append({"type": "emotion_decay_update", "delta": emo_delta})
        # 3d 写对话原文到 conversations（供下次 build）
        self.db.add_conversation("user", user_input)
        self.db.add_conversation("assistant", output)

        self.db.append_trace(turn_id, state_changes=state_changes)
        self.db.finish_turn(turn_id, output)
        return TurnResult(turn_id=turn_id, output=output, decisions=decisions, tool_results=tool_results, state_changes=state_changes)


# ============================================================
# 自检脚本
# ============================================================
if __name__ == "__main__":
    Path(DB_PATH).unlink(missing_ok=True)
    agent = Agent(llm=StubLLM(), enable_scheduler=True)

    print("\n--- 1. 跨会话连续性：记忆 'research_focus' ---")
    r = agent.turn("我的研究方向是计算机视觉")
    print("→", r.output); print("   ops:", [s for s in r.state_changes if s['type']=='memory'])
    print("   recall:", agent.memory.recall("研究"))

    print("\n--- 2. 记忆更新：CV → VLM（应触发 supersede） ---")
    r = agent.turn("我的研究方向现在是视觉语言模型 VLM")
    print("→", r.output); print("   ops:", [s for s in r.state_changes if s['type']=='memory'])
    print("   recall:", agent.memory.recall("研究"))
    print("   全部 active 记忆:")
    for m in agent.db.all_active():
        print("    ", m)

    print("\n--- 3. 显式遗忘 ---")
    r = agent.turn("忘掉羽毛球吧")
    print("→", r.output); print("   ops:", [s for s in r.state_changes if s['type']=='memory'])

    print("\n--- 4. 真实系统行为：定时提醒 ---")
    from datetime import datetime as _dt, timezone as _tz, timedelta as _td
    when = (_dt.now(_tz.utc) + _td(seconds=5)).isoformat()
    # 直接调工具，绕开 StubLLM 的默认秒数
    res = agent.tools.execute("set_reminder", {"when_iso": when, "note": "5 秒后：开会"})
    print("→", res)
    print("   等待 APScheduler 触发（脚本会跑 12 秒后退出）...")

    print("\n--- 5. 情绪被读取 ---")
    r = agent.turn("你今天心情怎么样？")
    print("→", r.output)
    print("   current:", agent.emotion.current())

    print("\n--- 6. Trace 回放（turn 2 应看到 supersede） ---")
    import pprint; pprint.pprint(agent.db.get_trace(2))

    # 让 scheduler 跑满 12 秒
    import time
    deadline = time.time() + 12
    while time.time() < deadline:
        time.sleep(1)