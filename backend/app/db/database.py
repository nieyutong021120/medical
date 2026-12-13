"""SQLite 持久化层：用户账号（JWT 认证）+ 对话历史（按用户 id 隔离）+ 线程事件流 + 审批与健康档案。

标准库 sqlite3，WAL 模式，每请求独立连接（线程安全，配合 FastAPI sync 端点线程池）。
DB 文件 backend/data/medical_assistant.db。七表：
conversations.client_id 列现存用户 id；
消息核心字段进列，kind 相关的异构字段（points/note/sources/...）进 payload_json，
fresh（打字机瞬时态）不落盘。删除会话级联删除其消息。
threads/events（P0 新增）：Agent 任务执行层——线程状态机 + 不可变事件流。
messages 继续做用户可见文本的展示层；threads/events 记录执行过程（状态、工具轨迹、审计）。
threads.conv_id 仅关联不设外键：删除会话不删线程，执行记录作为审计留存。
approvals/records（Batch C 新增）：审批协议（动作类操作先审批后执行）+ 健康档案条目。
records 版本/冲突（Batch 2）：status（active/superseded/negated）+ version + supersedes_id，
写入同事务按冲突计划失效旧条目；查询/注入只取 active，失效条目仅在事件流与表中留痕。
"""

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "medical_assistant.db"

# 进列的核心字段；其余（除 fresh）序列化进 payload_json
_CORE = {"id", "role", "text", "ts", "kind", "feedback"}

_INSERT_MSG = (
    "INSERT INTO messages (id, conversation_id, role, text, ts, kind, feedback, payload_json) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    salt          TEXT NOT NULL,
    created_at    INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    client_id   TEXT NOT NULL,
    title       TEXT NOT NULL,
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    text            TEXT NOT NULL,
    ts              INTEGER NOT NULL,
    kind            TEXT,
    feedback        TEXT,
    payload_json    TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, ts);
CREATE INDEX IF NOT EXISTS idx_conv_client ON conversations(client_id, updated_at);
CREATE TABLE IF NOT EXISTS threads (
    id               TEXT PRIMARY KEY,
    user_id          TEXT NOT NULL,
    conv_id          TEXT,
    type             TEXT NOT NULL DEFAULT 'qa',
    status           TEXT NOT NULL DEFAULT 'idle',
    snapshot_json    TEXT,
    pending_event_id TEXT,
    created_at       INTEGER NOT NULL,
    updated_at       INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id           TEXT PRIMARY KEY,
    thread_id    TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    run_id       TEXT NOT NULL,
    turn         INTEGER NOT NULL,
    seq          INTEGER NOT NULL,
    kind         TEXT NOT NULL,
    text         TEXT,
    payload_json TEXT,
    ts           INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_thread_seq ON events(thread_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(thread_id, run_id, seq);
CREATE INDEX IF NOT EXISTS idx_threads_user ON threads(user_id, updated_at);
CREATE TABLE IF NOT EXISTS approvals (
    id           TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL,
    thread_id    TEXT NOT NULL,
    turn         INTEGER NOT NULL,
    action_type  TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    summary      TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',
    created_at   INTEGER NOT NULL,
    expires_at   INTEGER NOT NULL,
    decided_at   INTEGER
);
CREATE INDEX IF NOT EXISTS idx_approvals_user ON approvals(user_id, status);
CREATE TABLE IF NOT EXISTS records (
    id               TEXT PRIMARY KEY,
    user_id          TEXT NOT NULL,
    item             TEXT NOT NULL,
    value            TEXT NOT NULL,
    source_thread_id TEXT,
    source_turn      INTEGER,
    created_at       INTEGER NOT NULL,
    status           TEXT NOT NULL DEFAULT 'active',
    supersedes_id    TEXT,
    version          INTEGER NOT NULL DEFAULT 1,
    updated_at       INTEGER
);
CREATE INDEX IF NOT EXISTS idx_records_user ON records(user_id, item);
-- 用药提醒记录（Batch D，与 records 同构；仅"记录提醒"，定时调度为后续批次）
CREATE TABLE IF NOT EXISTS medication_reminders (
    id               TEXT PRIMARY KEY,
    user_id          TEXT NOT NULL,
    item             TEXT NOT NULL,
    value            TEXT NOT NULL,
    source_thread_id TEXT,
    source_turn      INTEGER,
    created_at       INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_med_reminders_user ON medication_reminders(user_id, item);
"""


def _now_ms() -> int:
    """当前时间戳（毫秒），用于 created_at / updated_at。"""
    return int(time.time() * 1000)


@contextmanager
def _connect():
    """创建独立数据库连接：正常提交、异常回滚，退出时关闭。"""
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_records(conn):
    """records 版本/冲突列迁移（Batch 2）：列存在即跳过（幂等）；存量行由 DEFAULT 置 active/version=1，
    updated_at 回填 created_at。"""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(records)").fetchall()}
    if "status" not in cols:
        conn.execute("ALTER TABLE records ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
    if "supersedes_id" not in cols:
        conn.execute("ALTER TABLE records ADD COLUMN supersedes_id TEXT")
    if "version" not in cols:
        conn.execute("ALTER TABLE records ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
    if "updated_at" not in cols:
        conn.execute("ALTER TABLE records ADD COLUMN updated_at INTEGER")
        conn.execute("UPDATE records SET updated_at = created_at WHERE updated_at IS NULL")


def init_db():
    """建库建表（WAL 模式）+ 列迁移，幂等，可重复调用。"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(_SCHEMA)
        _migrate_records(conn)


# ---------- 用户账号（JWT 认证） ----------

def _hash_password(password: str, salt_hex: str) -> str:
    """PBKDF2-SHA256 加盐哈希密码（10 万次迭代）。"""
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 100_000
    ).hex()


def create_user(username: str, password: str):
    """注册新用户（随机盐 + 哈希存储），用户名已存在返回 None。"""
    user_id = str(uuid.uuid4())
    salt = secrets.token_hex(16)
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO users (id, username, password_hash, salt, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, username, _hash_password(password, salt), salt, _now_ms()),
            )
    except sqlite3.IntegrityError:
        return None
    return {"id": user_id, "username": username}


def get_user_by_name(username: str):
    """按用户名查用户（含密码哈希/盐，仅供登录校验）。"""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, salt FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: str):
    """按 id 查用户公开信息（id / username），不存在返回 None。"""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, username FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        return dict(row) if row else None


def verify_password(user: dict, password: str) -> bool:
    """校验密码是否正确（常数时间比较，防时序攻击）。"""
    expected = _hash_password(password, user["salt"])
    return hmac.compare_digest(expected, user["password_hash"])


# ---------- 对话与消息 ----------

def _msg_to_row(conv_id: str, msg: dict):
    """消息 dict → messages 表插入元组，异构字段序列化进 payload_json。"""
    payload = {k: v for k, v in msg.items() if k not in _CORE and k != "fresh"}
    return (
        msg["id"], conv_id, msg["role"], msg.get("text", ""),
        int(msg.get("ts", 0)), msg.get("kind"), msg.get("feedback"),
        json.dumps(payload, ensure_ascii=False),
    )


def _row_to_msg(row: sqlite3.Row) -> dict:
    """messages 表行 → 消息 dict（还原 payload_json 中的字段）。"""
    msg = {
        "id": row["id"], "role": row["role"], "text": row["text"],
        "ts": row["ts"], "kind": row["kind"], "feedback": row["feedback"],
    }
    msg.update(json.loads(row["payload_json"] or "{}"))
    return msg


def _conv_dict(c: sqlite3.Row, msgs) -> dict:
    """会话行 + 消息行 → 前端所需的会话 dict。"""
    return {
        "id": c["id"], "title": c["title"],
        "createdAt": c["created_at"], "updatedAt": c["updated_at"],
        "messages": [_row_to_msg(m) for m in msgs],
    }


def list_conversations(client_id: str):
    """列出用户全部会话（含消息，按创建时间倒序）。"""
    with _connect() as conn:
        convs = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE client_id = ? ORDER BY created_at DESC", (client_id,)
        ).fetchall()
        result = []
        for c in convs:
            msgs = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY ts, rowid",
                (c["id"],)
            ).fetchall()
            result.append(_conv_dict(c, msgs))
        return result


def get_conversation(client_id: str, conv_id: str):
    """取用户单个会话（含消息），不存在或不属于该用户返回 None。"""
    with _connect() as conn:
        c = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE id = ? AND client_id = ?", (conv_id, client_id)
        ).fetchone()
        if not c:
            return None
        msgs = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY ts, rowid", (conv_id,)
        ).fetchall()
        return _conv_dict(c, msgs)


def create_conversation(client_id: str, conv_id: str, title: str, created_at=None, messages=None):
    """新建会话（可同时写入撤销删除恢复的消息），返回完整会话。"""
    now = int(created_at) if created_at else _now_ms()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO conversations (id, client_id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (conv_id, client_id, title, now, now),
        )
        for m in (messages or []):
            conn.execute(_INSERT_MSG, _msg_to_row(conv_id, m))
    return get_conversation(client_id, conv_id)


def update_conversation(client_id: str, conv_id: str, title: str) -> bool:
    """修改会话标题并刷新 updated_at，返回是否命中。"""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND client_id = ?",
            (title, _now_ms(), conv_id, client_id),
        )
        return cur.rowcount > 0


def delete_conversation(client_id: str, conv_id: str) -> bool:
    """删除会话（级联删除其消息），返回是否命中。"""
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM conversations WHERE id = ? AND client_id = ?", (conv_id, client_id)
        )
        return cur.rowcount > 0


def append_message(client_id: str, conv_id: str, msg: dict) -> bool:
    """向会话追加消息并刷新 updated_at，会话不属于该用户返回 False。"""
    with _connect() as conn:
        owns = conn.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?", (conv_id, client_id)
        ).fetchone()
        if not owns:
            return False
        conn.execute(_INSERT_MSG, _msg_to_row(conv_id, msg))
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?", (_now_ms(), conv_id)
        )
        return True


def update_message_feedback(client_id: str, msg_id: str, feedback) -> bool:
    """更新消息反馈（限本人会话内的消息），返回是否命中。"""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE messages SET feedback = ? WHERE id = ? AND conversation_id IN "
            "(SELECT id FROM conversations WHERE client_id = ?)",
            (feedback, msg_id, client_id),
        )
        return cur.rowcount > 0


# ---------- 线程与事件（Agent 任务执行层） ----------

def _thread_to_dict(row: sqlite3.Row) -> dict:
    """threads 行 → 线程 dict（snapshot_json 还原为 dict）。"""
    return {
        "id": row["id"], "user_id": row["user_id"], "conv_id": row["conv_id"],
        "type": row["type"], "status": row["status"],
        "pending_event_id": row["pending_event_id"],
        "snapshot": json.loads(row["snapshot_json"]) if row["snapshot_json"] else {},
        "created_at": row["created_at"], "updated_at": row["updated_at"],
    }


def _event_to_dict(row: sqlite3.Row) -> dict:
    """events 行 → 事件 dict（payload_json 还原为 dict）。"""
    return {
        "id": row["id"], "thread_id": row["thread_id"], "run_id": row["run_id"],
        "turn": row["turn"], "seq": row["seq"], "kind": row["kind"],
        "text": row["text"], "payload": json.loads(row["payload_json"] or "{}"),
        "ts": row["ts"],
    }


def get_thread_by_conv(user_id: str, conv_id: str):
    """按会话 id 找线程（一对话一线程），不存在返回 None。"""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM threads WHERE user_id = ? AND conv_id = ?",
            (user_id, conv_id),
        ).fetchone()
        return _thread_to_dict(row) if row else None


def create_thread(user_id: str, conv_id=None, type_="qa"):
    """新建线程（初始 idle），返回完整线程 dict。"""
    tid = str(uuid.uuid4())
    now = _now_ms()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO threads (id, user_id, conv_id, type, status, snapshot_json, "
            "pending_event_id, created_at, updated_at) VALUES (?, ?, ?, ?, 'idle', NULL, NULL, ?, ?)",
            (tid, user_id, conv_id, type_, now, now),
        )
    return get_thread(user_id, tid)


def get_thread(user_id: str, thread_id: str):
    """取用户单个线程（含快照），不存在或不属于该用户返回 None。"""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM threads WHERE id = ? AND user_id = ?", (thread_id, user_id)
        ).fetchone()
        return _thread_to_dict(row) if row else None


def update_thread_status(user_id: str, thread_id: str, status: str, snapshot=None) -> bool:
    """迁移线程状态；snapshot=None 时清空快照（非等待态不带快照），返回是否命中。"""
    snap_json = json.dumps(snapshot, ensure_ascii=False) if snapshot is not None else None
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE threads SET status = ?, snapshot_json = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ?",
            (status, snap_json, _now_ms(), thread_id, user_id),
        )
        return cur.rowcount > 0


def append_event(thread_id: str, event: dict) -> dict:
    """追加不可变事件（seq 线程内自增，同事务刷新线程 updated_at），返回带 id/seq/ts 的事件。"""
    with _connect() as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE thread_id = ?", (thread_id,)
        ).fetchone()
        seq = row[0]
        eid, ts = str(uuid.uuid4()), _now_ms()
        payload = json.dumps(event.get("payload") or {}, ensure_ascii=False)
        conn.execute(
            "INSERT INTO events (id, thread_id, run_id, turn, seq, kind, text, payload_json, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (eid, thread_id, event["run_id"], event["turn"], seq,
             event["kind"], event.get("text"), payload, ts),
        )
        conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (ts, thread_id))
        return {
            "id": eid, "thread_id": thread_id, "run_id": event["run_id"],
            "turn": event["turn"], "seq": seq, "kind": event["kind"],
            "text": event.get("text"), "payload": event.get("payload") or {}, "ts": ts,
        }


def count_events(thread_id: str, kind: str = None) -> int:
    """统计线程事件数（kind 给定时只数该类，如 user_message 数 = 已完成轮次）。"""
    with _connect() as conn:
        if kind:
            row = conn.execute(
                "SELECT COUNT(*) FROM events WHERE thread_id = ? AND kind = ?",
                (thread_id, kind),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) FROM events WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return row[0]


def list_events(thread_id: str, after_seq: int = 0, run_id: str = None) -> list:
    """按 seq 升序列出事件；after_seq 为断点重放游标，run_id 过滤某次执行。"""
    sql = "SELECT * FROM events WHERE thread_id = ? AND seq > ?"
    args = [thread_id, after_seq]
    if run_id:
        sql += " AND run_id = ?"
        args.append(run_id)
    sql += " ORDER BY seq"
    with _connect() as conn:
        rows = conn.execute(sql, args).fetchall()
        return [_event_to_dict(r) for r in rows]


# ---------- 审批与健康档案（Batch C） ----------

def _approval_to_dict(row: sqlite3.Row) -> dict:
    """approvals 行 → 审批 dict（payload_json 还原 items 与冲突预览 conflicts）。"""
    payload = json.loads(row["payload_json"] or "{}")
    return {
        "id": row["id"], "user_id": row["user_id"], "thread_id": row["thread_id"],
        "turn": row["turn"], "action_type": row["action_type"],
        "items": payload.get("items", []), "summary": row["summary"],
        "status": row["status"], "created_at": row["created_at"],
        "expires_at": row["expires_at"], "decided_at": row["decided_at"],
        "conflicts": payload.get("conflicts", []),
    }


def create_approval(user_id: str, thread_id: str, turn: int, action_type: str,
                    items: list, summary: str, ttl_ms: int, extra_payload: dict = None) -> dict:
    """创建待审批项（items 序列化进 payload_json，extra_payload 追加如冲突预览），返回完整审批 dict。"""
    aid = str(uuid.uuid4())
    now = _now_ms()
    payload = {"items": items}
    if extra_payload:
        payload.update(extra_payload)
    with _connect() as conn:
        conn.execute(
            "INSERT INTO approvals (id, user_id, thread_id, turn, action_type, payload_json, "
            "summary, status, created_at, expires_at, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, "
            "'pending', ?, ?, NULL)",
            (aid, user_id, thread_id, turn, action_type,
             json.dumps(payload, ensure_ascii=False), summary, now, now + ttl_ms),
        )
    with _connect() as conn:
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (aid,)).fetchone()
    return _approval_to_dict(row)


def get_approval(user_id: str, approval_id: str):
    """取用户单个审批（含 items），不存在或不属于该用户返回 None。"""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM approvals WHERE id = ? AND user_id = ?", (approval_id, user_id)
        ).fetchone()
        return _approval_to_dict(row) if row else None


def list_pending_approvals(user_id: str) -> list:
    """列出用户待处理审批（惰性过期：读取时先把超时的置 expired）。"""
    now = _now_ms()
    with _connect() as conn:
        conn.execute(
            "UPDATE approvals SET status = 'expired', decided_at = ? "
            "WHERE user_id = ? AND status = 'pending' AND expires_at < ?",
            (now, user_id, now),
        )
        rows = conn.execute(
            "SELECT * FROM approvals WHERE user_id = ? AND status = 'pending' "
            "ORDER BY created_at DESC", (user_id,)
        ).fetchall()
        return [_approval_to_dict(r) for r in rows]


# 审批 action_type → approve 同事务写入的目标表（表名仅取自该白名单映射，非用户输入）
_ACTION_TABLES = {"record_write": "records", "medication_reminder": "medication_reminders"}


def decide_approval(user_id: str, approval_id: str, decision: str, conflict_fn=None):
    """审批决策（事务）：approve 按 action_type 同事务写入目标表（同用户同 item+value 去重，仅限 active 行）。
    records 写入带版本/冲突处理：conflict_fn(existing_rows, item, value) 返回
    {terminate: {旧id: superseded|negated}, supersedes_id, version}，旧条目同事务置失效、
    新条目按计划写 version 与 supersedes_id（medication_reminders 无此列，走原逻辑）。
    返回 (状态, 审批, 本次新写入的条目)。状态: ok / conflict（已处理）/ expired / not_found。"""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM approvals WHERE id = ? AND user_id = ?", (approval_id, user_id)
        ).fetchone()
        if not row:
            return "not_found", None, []
        if row["status"] != "pending":
            status = "expired" if row["status"] == "expired" else "conflict"
            return status, _approval_to_dict(row), []
        now = _now_ms()
        if row["expires_at"] < now:
            conn.execute(
                "UPDATE approvals SET status = 'expired', decided_at = ? WHERE id = ?",
                (now, approval_id),
            )
            fresh = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
            return "expired", _approval_to_dict(fresh), []
        new_status = "approved" if decision == "approve" else "rejected"
        conn.execute(
            "UPDATE approvals SET status = ?, decided_at = ? WHERE id = ?",
            (new_status, now, approval_id),
        )
        records = []
        table = _ACTION_TABLES.get(row["action_type"])
        if decision == "approve" and table:
            items = json.loads(row["payload_json"] or "{}").get("items", [])
            for e in items:
                if table == "records":
                    dup = conn.execute(
                        "SELECT 1 FROM records WHERE user_id = ? AND item = ? AND value = ? "
                        "AND status = 'active'",
                        (user_id, e["item"], e["value"]),
                    ).fetchone()
                    if dup:
                        continue
                    plan = {"terminate": {}, "supersedes_id": None, "version": 1}
                    if conflict_fn:
                        existing = conn.execute(
                            "SELECT id, item, value, version FROM records "
                            "WHERE user_id = ? AND item = ? AND status = 'active'",
                            (user_id, e["item"]),
                        ).fetchall()
                        plan = (conflict_fn([dict(r) for r in existing],
                                            e["item"], e["value"]) or plan)
                    for rid, st in (plan.get("terminate") or {}).items():
                        conn.execute(
                            "UPDATE records SET status = ?, updated_at = ? "
                            "WHERE id = ? AND user_id = ?",
                            (st, now, rid, user_id),
                        )
                    rid = str(uuid.uuid4())
                    conn.execute(
                        "INSERT INTO records (id, user_id, item, value, source_thread_id, "
                        "source_turn, created_at, status, supersedes_id, version, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)",
                        (rid, user_id, e["item"], e["value"], row["thread_id"], row["turn"],
                         now, plan.get("supersedes_id"), plan.get("version", 1), now),
                    )
                    records.append({
                        "id": rid, "item": e["item"], "value": e["value"],
                        "source_thread_id": row["thread_id"], "source_turn": row["turn"],
                        "created_at": now, "status": "active",
                        "version": plan.get("version", 1),
                        "supersedes_id": plan.get("supersedes_id"),
                    })
                else:
                    dup = conn.execute(
                        f"SELECT 1 FROM {table} WHERE user_id = ? AND item = ? AND value = ?",
                        (user_id, e["item"], e["value"]),
                    ).fetchone()
                    if dup:
                        continue
                    rid = str(uuid.uuid4())
                    conn.execute(
                        f"INSERT INTO {table} (id, user_id, item, value, source_thread_id, "
                        "source_turn, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (rid, user_id, e["item"], e["value"], row["thread_id"], row["turn"], now),
                    )
                    records.append({
                        "id": rid, "item": e["item"], "value": e["value"],
                        "source_thread_id": row["thread_id"], "source_turn": row["turn"],
                        "created_at": now,
                    })
        fresh = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        return "ok", _approval_to_dict(fresh), records


def query_records(user_id: str, keyword: str = None, limit: int = 20) -> list:
    """按关键词模糊查询用户档案条目（仅 active；item/value 任一命中；keyword 为空返回全部）。"""
    sql = ("SELECT id, item, value, source_thread_id, source_turn, created_at, version "
           "FROM records WHERE user_id = ? AND status = 'active'")
    args = [user_id]
    if keyword:
        sql += " AND (item LIKE ? OR value LIKE ?)"
        args += [f"%{keyword}%", f"%{keyword}%"]
    sql += " ORDER BY created_at, rowid LIMIT ?"
    args.append(limit)
    with _connect() as conn:
        rows = conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]


def query_medication_reminders(user_id: str, keyword: str = None, limit: int = 20) -> list:
    """按关键词模糊查询用户用药提醒（item/value 任一命中；keyword 为空返回全部）。"""
    sql = ("SELECT id, item, value, source_thread_id, source_turn, created_at "
           "FROM medication_reminders WHERE user_id = ?")
    args = [user_id]
    if keyword:
        sql += " AND (item LIKE ? OR value LIKE ?)"
        args += [f"%{keyword}%", f"%{keyword}%"]
    sql += " ORDER BY created_at, rowid LIMIT ?"
    args.append(limit)
    with _connect() as conn:
        rows = conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]