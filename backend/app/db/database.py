"""持久化层（Batch 3：SQLAlchemy 数据访问层，SQLite 开发 / PostgreSQL 生产共用）。

- 引擎：DATABASE_URL 环境变量指定（PG 部署设 postgresql+psycopg://…），未设置时默认
  SQLite（backend/data/medical_assistant.db）；SQLite 开 WAL，PG 走内置连接池
  （DATABASE_POOL_SIZE / DATABASE_POOL_OVERFLOW 可调，pool_pre_ping 保活）。
- 全部 SQL 用命名参数（:name），两种方言通用；读-改-写以事务为单位（_connect 提交/回滚）。
- configure(url) 显式指定引擎（测试指向临时 SQLite 库 / 迁移脚本指向目标 PG）。
- 此处直接读环境变量而非 core.config.settings：config 导入即校验 JWT_SECRET，
  会让无 backend/.env 的测试环境启动失败。

表结构（八表）：
users / conversations / messages / threads / events / approvals / records / medication_reminders。
conversations.client_id 列现存用户 id；消息核心字段进列，kind 相关的异构字段
（points/note/sources/...）进 payload_json，fresh（打字机瞬时态）不落盘。删除会话级联删除其消息。
threads/events：Agent 任务执行层——线程状态机 + 不可变事件流（seq 由单语句
COALESCE(MAX(seq),0)+1 原子分配）。messages 继续做用户可见文本的展示层；
threads.conv_id 仅关联不设外键：删除会话不删线程，执行记录作为审计留存。
approvals/records：审批协议（动作类操作先审批后执行）+ 健康档案条目。
records 版本/冲突（Batch 2）：status（active/superseded/negated）+ version + supersedes_id，
写入同事务按冲突计划失效旧条目；查询/注入只取 active，失效条目仅在事件流与表中留痕。
"""

import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import (BigInteger, Column, ForeignKey, Index, Integer, MetaData,
                        String, Table, Text, create_engine, event, inspect, text)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "medical_assistant.db"

# 进列的核心字段；其余（除 fresh）序列化进 payload_json
_CORE = {"id", "role", "text", "ts", "kind", "feedback"}

_INSERT_MSG = text(
    "INSERT INTO messages (id, conversation_id, role, text, ts, kind, feedback, payload_json) "
    "VALUES (:id, :conversation_id, :role, :text, :ts, :kind, :feedback, :payload_json)")

# ------------------------------------------------------------------ #
# 引擎与连接
# ------------------------------------------------------------------ #
_URL_OVERRIDE = None
_engine = None
_engine_url = None


def configure(url: str) -> None:
    """显式指定引擎 URL（测试指向临时 SQLite 库 / 迁移脚本指向目标库）。"""
    global _URL_OVERRIDE, _engine, _engine_url
    _URL_OVERRIDE = url
    _engine = None
    _engine_url = None


def _db_url() -> str:
    if _URL_OVERRIDE:
        return _URL_OVERRIDE
    return os.environ.get("DATABASE_URL", "").strip() or f"sqlite:///{DB_PATH.as_posix()}"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def _get_engine() -> Engine:
    global _engine, _engine_url
    url = _db_url()
    if _engine is None or url != _engine_url:
        if _engine is not None:
            _engine.dispose()
        kwargs = {"pool_pre_ping": True}
        if url.startswith("postgresql"):
            kwargs.update(pool_size=_env_int("DATABASE_POOL_SIZE", 10),
                          max_overflow=_env_int("DATABASE_POOL_OVERFLOW", 20))
        else:
            kwargs["connect_args"] = {"timeout": 5.0}
        _engine = create_engine(url, **kwargs)
        _engine_url = url
    return _engine


@event.listens_for(Engine, "connect")
def _sqlite_connect(dbapi_conn, _record):
    """SQLite 连接级 PRAGMA（外键约束 + 忙等待）；PG 连接不受影响。"""
    if dbapi_conn.__class__.__module__ == "sqlite3":
        dbapi_conn.execute("PRAGMA foreign_keys = ON")
        dbapi_conn.execute("PRAGMA busy_timeout = 5000")


@contextmanager
def _connect():
    """独立事务连接：正常提交、异常回滚，退出时归还连接池。"""
    conn = _get_engine().connect()
    try:
        with conn.begin():
            yield conn
    finally:
        conn.close()


# ------------------------------------------------------------------ #
# 表结构与建库
# ------------------------------------------------------------------ #
metadata = MetaData()

users_t = Table("users", metadata,
                Column("id", String, primary_key=True),
                Column("username", String, nullable=False, unique=True),
                Column("password_hash", String, nullable=False),
                Column("salt", String, nullable=False),
                Column("created_at", BigInteger, nullable=False))

conversations_t = Table("conversations", metadata,
                        Column("id", String, primary_key=True),
                        Column("client_id", String, nullable=False),
                        Column("title", String, nullable=False),
                        Column("created_at", BigInteger, nullable=False),
                        Column("updated_at", BigInteger, nullable=False))

messages_t = Table("messages", metadata,
                   Column("id", String, primary_key=True),
                   Column("conversation_id", String,
                          ForeignKey("conversations.id", ondelete="CASCADE"),
                          nullable=False),
                   Column("role", String, nullable=False),
                   Column("text", String, nullable=False),
                   Column("ts", BigInteger, nullable=False),
                   Column("kind", String),
                   Column("feedback", String),
                   Column("payload_json", Text))

threads_t = Table("threads", metadata,
                  Column("id", String, primary_key=True),
                  Column("user_id", String, nullable=False),
                  Column("conv_id", String),
                  Column("type", String, nullable=False, server_default="qa"),
                  Column("status", String, nullable=False, server_default="idle"),
                  Column("snapshot_json", Text),
                  Column("pending_event_id", String),
                  Column("created_at", BigInteger, nullable=False),
                  Column("updated_at", BigInteger, nullable=False))

events_t = Table("events", metadata,
                 Column("id", String, primary_key=True),
                 Column("thread_id", String,
                        ForeignKey("threads.id", ondelete="CASCADE"), nullable=False),
                 Column("run_id", String, nullable=False),
                 Column("turn", Integer, nullable=False),
                 Column("seq", Integer, nullable=False),
                 Column("kind", String, nullable=False),
                 Column("text", Text),
                 Column("payload_json", Text),
                 Column("ts", BigInteger, nullable=False))

approvals_t = Table("approvals", metadata,
                    Column("id", String, primary_key=True),
                    Column("user_id", String, nullable=False),
                    Column("thread_id", String, nullable=False),
                    Column("turn", Integer, nullable=False),
                    Column("action_type", String, nullable=False),
                    Column("payload_json", Text, nullable=False),
                    Column("summary", String, nullable=False),
                    Column("status", String, nullable=False, server_default="pending"),
                    Column("created_at", BigInteger, nullable=False),
                    Column("expires_at", BigInteger, nullable=False),
                    Column("decided_at", BigInteger))

records_t = Table("records", metadata,
                  Column("id", String, primary_key=True),
                  Column("user_id", String, nullable=False),
                  Column("item", String, nullable=False),
                  Column("value", String, nullable=False),
                  Column("source_thread_id", String),
                  Column("source_turn", Integer),
                  Column("created_at", BigInteger, nullable=False),
                  Column("status", String, nullable=False, server_default="active"),
                  Column("supersedes_id", String),
                  Column("version", Integer, nullable=False, server_default="1"),
                  Column("updated_at", BigInteger))

# 用药提醒记录（Batch D，与 records 同构但无版本/冲突列；仅"记录提醒"，定时调度为后续批次）
medication_reminders_t = Table("medication_reminders", metadata,
                               Column("id", String, primary_key=True),
                               Column("user_id", String, nullable=False),
                               Column("item", String, nullable=False),
                               Column("value", String, nullable=False),
                               Column("source_thread_id", String),
                               Column("source_turn", Integer),
                               Column("created_at", BigInteger, nullable=False))

Index("idx_messages_conv", messages_t.c.conversation_id, messages_t.c.ts)
Index("idx_conv_client", conversations_t.c.client_id, conversations_t.c.updated_at)
Index("idx_events_thread_seq", events_t.c.thread_id, events_t.c.seq, unique=True)
Index("idx_events_run", events_t.c.thread_id, events_t.c.run_id, events_t.c.seq)
Index("idx_threads_user", threads_t.c.user_id, threads_t.c.updated_at)
Index("idx_approvals_user", approvals_t.c.user_id, approvals_t.c.status)
Index("idx_records_user", records_t.c.user_id, records_t.c.item)
Index("idx_med_reminders_user", medication_reminders_t.c.user_id, medication_reminders_t.c.item)


def _migrate_records(conn):
    """records 版本/冲突列迁移（Batch 2）：列存在即跳过（幂等）；存量行由 DEFAULT 置 active/version=1，
    updated_at 回填 created_at。"""
    cols = {c["name"] for c in inspect(conn).get_columns("records")}
    if "status" not in cols:
        conn.execute(text("ALTER TABLE records ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"))
    if "supersedes_id" not in cols:
        conn.execute(text("ALTER TABLE records ADD COLUMN supersedes_id TEXT"))
    if "version" not in cols:
        conn.execute(text("ALTER TABLE records ADD COLUMN version INTEGER NOT NULL DEFAULT 1"))
    if "updated_at" not in cols:
        conn.execute(text("ALTER TABLE records ADD COLUMN updated_at BIGINT"))
        conn.execute(text("UPDATE records SET updated_at = created_at WHERE updated_at IS NULL"))


def init_db():
    """建库建表 + 列迁移，幂等，可重复调用（SQLite 另开 WAL）。"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine = _get_engine()
    with engine.begin() as conn:
        metadata.create_all(conn)
        _migrate_records(conn)
        if engine.dialect.name == "sqlite":
            conn.exec_driver_sql("PRAGMA journal_mode = WAL")


def _now_ms() -> int:
    """当前时间戳（毫秒），用于 created_at / updated_at。"""
    return int(time.time() * 1000)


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
            conn.execute(text(
                "INSERT INTO users (id, username, password_hash, salt, created_at) "
                "VALUES (:id, :username, :password_hash, :salt, :created_at)"),
                {"id": user_id, "username": username,
                 "password_hash": _hash_password(password, salt), "salt": salt,
                 "created_at": _now_ms()})
    except IntegrityError:
        return None
    return {"id": user_id, "username": username}


def get_user_by_name(username: str):
    """按用户名查用户（含密码哈希/盐，仅供登录校验）。"""
    with _connect() as conn:
        row = conn.execute(text(
            "SELECT id, username, password_hash, salt FROM users WHERE username = :username"),
            {"username": username}).mappings().first()
        return dict(row) if row else None


def get_user_by_id(user_id: str):
    """按 id 查用户公开信息（id / username），不存在返回 None。"""
    with _connect() as conn:
        row = conn.execute(text(
            "SELECT id, username FROM users WHERE id = :id"),
            {"id": user_id}).mappings().first()
        return dict(row) if row else None


def verify_password(user: dict, password: str) -> bool:
    """校验密码是否正确（常数时间比较，防时序攻击）。"""
    expected = _hash_password(password, user["salt"])
    return hmac.compare_digest(expected, user["password_hash"])


# ---------- 对话与消息 ----------

def _msg_to_row(conv_id: str, msg: dict) -> dict:
    """消息 dict → messages 表插入参数，异构字段序列化进 payload_json。"""
    payload = {k: v for k, v in msg.items() if k not in _CORE and k != "fresh"}
    return {
        "id": msg["id"], "conversation_id": conv_id, "role": msg["role"],
        "text": msg.get("text", ""), "ts": int(msg.get("ts", 0)),
        "kind": msg.get("kind"), "feedback": msg.get("feedback"),
        "payload_json": json.dumps(payload, ensure_ascii=False),
    }


def _row_to_msg(row) -> dict:
    """messages 表行 → 消息 dict（还原 payload_json 中的字段）。"""
    msg = {
        "id": row["id"], "role": row["role"], "text": row["text"],
        "ts": row["ts"], "kind": row["kind"], "feedback": row["feedback"],
    }
    msg.update(json.loads(row["payload_json"] or "{}"))
    return msg


def _conv_dict(c, msgs) -> dict:
    """会话行 + 消息行 → 前端所需的会话 dict。"""
    return {
        "id": c["id"], "title": c["title"],
        "createdAt": c["created_at"], "updatedAt": c["updated_at"],
        "messages": [_row_to_msg(m) for m in msgs],
    }


def list_conversations(client_id: str):
    """列出用户全部会话（含消息，按创建时间倒序）。"""
    with _connect() as conn:
        convs = conn.execute(text(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE client_id = :client_id ORDER BY created_at DESC"),
            {"client_id": client_id}).mappings().all()
        result = []
        for c in convs:
            msgs = conn.execute(text(
                "SELECT * FROM messages WHERE conversation_id = :cid ORDER BY ts"),
                {"cid": c["id"]}).mappings().all()
            result.append(_conv_dict(c, msgs))
        return result


def get_conversation(client_id: str, conv_id: str):
    """取用户单个会话（含消息），不存在或不属于该用户返回 None。"""
    with _connect() as conn:
        c = conn.execute(text(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE id = :id AND client_id = :client_id"),
            {"id": conv_id, "client_id": client_id}).mappings().first()
        if not c:
            return None
        msgs = conn.execute(text(
            "SELECT * FROM messages WHERE conversation_id = :cid ORDER BY ts"),
            {"cid": conv_id}).mappings().all()
        return _conv_dict(c, msgs)


def create_conversation(client_id: str, conv_id: str, title: str, created_at=None, messages=None):
    """新建会话（可同时写入撤销删除恢复的消息），返回完整会话。"""
    now = int(created_at) if created_at else _now_ms()
    with _connect() as conn:
        conn.execute(text(
            "INSERT INTO conversations (id, client_id, title, created_at, updated_at) "
            "VALUES (:id, :client_id, :title, :created_at, :updated_at)"),
            {"id": conv_id, "client_id": client_id, "title": title,
             "created_at": now, "updated_at": now})
        for m in (messages or []):
            conn.execute(_INSERT_MSG, _msg_to_row(conv_id, m))
    return get_conversation(client_id, conv_id)


def update_conversation(client_id: str, conv_id: str, title: str) -> bool:
    """修改会话标题并刷新 updated_at，返回是否命中。"""
    with _connect() as conn:
        cur = conn.execute(text(
            "UPDATE conversations SET title = :title, updated_at = :now "
            "WHERE id = :id AND client_id = :client_id"),
            {"title": title, "now": _now_ms(), "id": conv_id, "client_id": client_id})
        return cur.rowcount > 0


def delete_conversation(client_id: str, conv_id: str) -> bool:
    """删除会话（级联删除其消息），返回是否命中。"""
    with _connect() as conn:
        cur = conn.execute(text(
            "DELETE FROM conversations WHERE id = :id AND client_id = :client_id"),
            {"id": conv_id, "client_id": client_id})
        return cur.rowcount > 0


def append_message(client_id: str, conv_id: str, msg: dict) -> bool:
    """向会话追加消息并刷新 updated_at，会话不属于该用户返回 False。"""
    with _connect() as conn:
        owns = conn.execute(text(
            "SELECT 1 FROM conversations WHERE id = :id AND client_id = :client_id"),
            {"id": conv_id, "client_id": client_id}).first()
        if not owns:
            return False
        conn.execute(_INSERT_MSG, _msg_to_row(conv_id, msg))
        conn.execute(text("UPDATE conversations SET updated_at = :now WHERE id = :id"),
                     {"now": _now_ms(), "id": conv_id})
        return True


def update_message_feedback(client_id: str, msg_id: str, feedback) -> bool:
    """更新消息反馈（限本人会话内的消息），返回是否命中。"""
    with _connect() as conn:
        cur = conn.execute(text(
            "UPDATE messages SET feedback = :feedback WHERE id = :id AND conversation_id IN "
            "(SELECT id FROM conversations WHERE client_id = :client_id)"),
            {"feedback": feedback, "id": msg_id, "client_id": client_id})
        return cur.rowcount > 0


# ---------- 线程与事件（Agent 任务执行层） ----------

def _thread_to_dict(row) -> dict:
    """threads 行 → 线程 dict（snapshot_json 还原为 dict）。"""
    return {
        "id": row["id"], "user_id": row["user_id"], "conv_id": row["conv_id"],
        "type": row["type"], "status": row["status"],
        "pending_event_id": row["pending_event_id"],
        "snapshot": json.loads(row["snapshot_json"]) if row["snapshot_json"] else {},
        "created_at": row["created_at"], "updated_at": row["updated_at"],
    }


def _event_to_dict(row) -> dict:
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
        row = conn.execute(text(
            "SELECT * FROM threads WHERE user_id = :user_id AND conv_id = :conv_id"),
            {"user_id": user_id, "conv_id": conv_id}).mappings().first()
        return _thread_to_dict(row) if row else None


def create_thread(user_id: str, conv_id=None, type_="qa"):
    """新建线程（初始 idle），返回完整线程 dict。"""
    tid = str(uuid.uuid4())
    now = _now_ms()
    with _connect() as conn:
        conn.execute(text(
            "INSERT INTO threads (id, user_id, conv_id, type, status, snapshot_json, "
            "pending_event_id, created_at, updated_at) "
            "VALUES (:id, :user_id, :conv_id, :type, 'idle', NULL, NULL, :created_at, :updated_at)"),
            {"id": tid, "user_id": user_id, "conv_id": conv_id, "type": type_,
             "created_at": now, "updated_at": now})
    return get_thread(user_id, tid)


def get_thread(user_id: str, thread_id: str):
    """取用户单个线程（含快照），不存在或不属于该用户返回 None。"""
    with _connect() as conn:
        row = conn.execute(text(
            "SELECT * FROM threads WHERE id = :id AND user_id = :user_id"),
            {"id": thread_id, "user_id": user_id}).mappings().first()
        return _thread_to_dict(row) if row else None


def update_thread_status(user_id: str, thread_id: str, status: str, snapshot=None) -> bool:
    """迁移线程状态；snapshot=None 时清空快照（非等待态不带快照），返回是否命中。"""
    snap_json = json.dumps(snapshot, ensure_ascii=False) if snapshot is not None else None
    with _connect() as conn:
        cur = conn.execute(text(
            "UPDATE threads SET status = :status, snapshot_json = :snap, updated_at = :now "
            "WHERE id = :id AND user_id = :user_id"),
            {"status": status, "snap": snap_json, "now": _now_ms(),
             "id": thread_id, "user_id": user_id})
        return cur.rowcount > 0


def append_event(thread_id: str, event: dict) -> dict:
    """追加不可变事件（seq 线程内自增，单语句原子分配；同事务刷新线程 updated_at），
    返回带 id/seq/ts 的事件。"""
    eid, ts = str(uuid.uuid4()), _now_ms()
    payload = json.dumps(event.get("payload") or {}, ensure_ascii=False)
    with _connect() as conn:
        conn.execute(text(
            "INSERT INTO events (id, thread_id, run_id, turn, seq, kind, text, payload_json, ts) "
            "VALUES (:id, :thread_id, :run_id, :turn, "
            "(SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE thread_id = :thread_id_2), "
            ":kind, :text, :payload, :ts)"),
            {"id": eid, "thread_id": thread_id, "run_id": event["run_id"],
             "turn": event["turn"], "kind": event["kind"], "text": event.get("text"),
             "payload": payload, "ts": ts, "thread_id_2": thread_id})
        conn.execute(text("UPDATE threads SET updated_at = :ts WHERE id = :thread_id"),
                     {"ts": ts, "thread_id": thread_id})
        seq = conn.execute(text("SELECT seq FROM events WHERE id = :id"),
                           {"id": eid}).scalar()
    return {
        "id": eid, "thread_id": thread_id, "run_id": event["run_id"],
        "turn": event["turn"], "seq": seq, "kind": event["kind"],
        "text": event.get("text"), "payload": event.get("payload") or {}, "ts": ts,
    }


def count_events(thread_id: str, kind: str = None) -> int:
    """统计线程事件数（kind 给定时只数该类，如 user_message 数 = 已完成轮次）。"""
    with _connect() as conn:
        if kind:
            row = conn.execute(text(
                "SELECT COUNT(*) FROM events WHERE thread_id = :thread_id AND kind = :kind"),
                {"thread_id": thread_id, "kind": kind}).scalar()
        else:
            row = conn.execute(text(
                "SELECT COUNT(*) FROM events WHERE thread_id = :thread_id"),
                {"thread_id": thread_id}).scalar()
        return row


def list_events(thread_id: str, after_seq: int = 0, run_id: str = None) -> list:
    """按 seq 升序列出事件；after_seq 为断点重放游标，run_id 过滤某次执行。"""
    sql = "SELECT * FROM events WHERE thread_id = :thread_id AND seq > :after_seq"
    args = {"thread_id": thread_id, "after_seq": after_seq}
    if run_id:
        sql += " AND run_id = :run_id"
        args["run_id"] = run_id
    sql += " ORDER BY seq"
    with _connect() as conn:
        rows = conn.execute(text(sql), args).mappings().all()
        return [_event_to_dict(r) for r in rows]


# ---------- 审批与健康档案（Batch C） ----------

def _approval_to_dict(row) -> dict:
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
        conn.execute(text(
            "INSERT INTO approvals (id, user_id, thread_id, turn, action_type, payload_json, "
            "summary, status, created_at, expires_at, decided_at) "
            "VALUES (:id, :user_id, :thread_id, :turn, :action_type, :payload_json, "
            ":summary, 'pending', :created_at, :expires_at, NULL)"),
            {"id": aid, "user_id": user_id, "thread_id": thread_id, "turn": turn,
             "action_type": action_type, "payload_json": json.dumps(payload, ensure_ascii=False),
             "summary": summary, "created_at": now, "expires_at": now + ttl_ms})
    with _connect() as conn:
        row = conn.execute(text("SELECT * FROM approvals WHERE id = :id"),
                           {"id": aid}).mappings().first()
    return _approval_to_dict(row)


def get_approval(user_id: str, approval_id: str):
    """取用户单个审批（含 items），不存在或不属于该用户返回 None。"""
    with _connect() as conn:
        row = conn.execute(text(
            "SELECT * FROM approvals WHERE id = :id AND user_id = :user_id"),
            {"id": approval_id, "user_id": user_id}).mappings().first()
        return _approval_to_dict(row) if row else None


def list_pending_approvals(user_id: str) -> list:
    """列出用户待处理审批（惰性过期：读取时先把超时的置 expired）。"""
    now = _now_ms()
    with _connect() as conn:
        conn.execute(text(
            "UPDATE approvals SET status = 'expired', decided_at = :now "
            "WHERE user_id = :user_id AND status = 'pending' AND expires_at <= :expiry"),
            {"now": now, "user_id": user_id, "expiry": now})
        rows = conn.execute(text(
            "SELECT * FROM approvals WHERE user_id = :user_id AND status = 'pending' "
            "ORDER BY created_at DESC"),
            {"user_id": user_id}).mappings().all()
        return [_approval_to_dict(r) for r in rows]


# 审批 action_type → approve 同事务写入的目标表（仅用于分支判定，写入语句显式指定表名，非用户输入）
_ACTION_TABLES = {"record_write": "records", "medication_reminder": "medication_reminders"}


def decide_approval(user_id: str, approval_id: str, decision: str, conflict_fn=None):
    """审批决策（事务）：approve 按 action_type 同事务写入目标表（同用户同 item+value 去重，仅限 active 行）。
    records 写入带版本/冲突处理：conflict_fn(existing_rows, item, value) 返回
    {terminate: {旧id: superseded|negated}, supersedes_id, version}，旧条目同事务置失效、
    新条目按计划写 version 与 supersedes_id（medication_reminders 无此列，走原逻辑）。
    返回 (状态, 审批, 本次新写入的条目)。状态: ok / conflict（已处理）/ expired / not_found。"""
    with _connect() as conn:
        row = conn.execute(text(
            "SELECT * FROM approvals WHERE id = :id AND user_id = :user_id"),
            {"id": approval_id, "user_id": user_id}).mappings().first()
        if not row:
            return "not_found", None, []
        if row["status"] != "pending":
            status = "expired" if row["status"] == "expired" else "conflict"
            return status, _approval_to_dict(row), []
        now = _now_ms()
        # 到点即过期（<= 而非 <）：ttl=0 的审批创建时刻即过期，
        # 用 < 会在创建与决策落在同一毫秒时误判未过期（时序竞态）
        if row["expires_at"] <= now:
            conn.execute(text(
                "UPDATE approvals SET status = 'expired', decided_at = :now WHERE id = :id"),
                {"now": now, "id": approval_id})
            fresh = conn.execute(text("SELECT * FROM approvals WHERE id = :id"),
                                 {"id": approval_id}).mappings().first()
            return "expired", _approval_to_dict(fresh), []
        new_status = "approved" if decision == "approve" else "rejected"
        conn.execute(text(
            "UPDATE approvals SET status = :status, decided_at = :now WHERE id = :id"),
            {"status": new_status, "now": now, "id": approval_id})
        records = []
        table = _ACTION_TABLES.get(row["action_type"])
        if decision == "approve" and table:
            items = json.loads(row["payload_json"] or "{}").get("items", [])
            for e in items:
                if table == "records":
                    dup = conn.execute(text(
                        "SELECT 1 FROM records WHERE user_id = :user_id AND item = :item "
                        "AND value = :value AND status = 'active'"),
                        {"user_id": user_id, "item": e["item"], "value": e["value"]}).first()
                    if dup:
                        continue
                    plan = {"terminate": {}, "supersedes_id": None, "version": 1}
                    if conflict_fn:
                        existing = conn.execute(text(
                            "SELECT id, item, value, version FROM records "
                            "WHERE user_id = :user_id AND item = :item AND status = 'active'"),
                            {"user_id": user_id, "item": e["item"]}).mappings().all()
                        plan = (conflict_fn([dict(r) for r in existing],
                                            e["item"], e["value"]) or plan)
                    for rid, st in (plan.get("terminate") or {}).items():
                        conn.execute(text(
                            "UPDATE records SET status = :st, updated_at = :now "
                            "WHERE id = :rid AND user_id = :user_id"),
                            {"st": st, "now": now, "rid": rid, "user_id": user_id})
                    rid = str(uuid.uuid4())
                    conn.execute(text(
                        "INSERT INTO records (id, user_id, item, value, source_thread_id, "
                        "source_turn, created_at, status, supersedes_id, version, updated_at) "
                        "VALUES (:id, :user_id, :item, :value, :source_thread_id, :source_turn, "
                        ":created_at, 'active', :supersedes_id, :version, :updated_at)"),
                        {"id": rid, "user_id": user_id, "item": e["item"], "value": e["value"],
                         "source_thread_id": row["thread_id"], "source_turn": row["turn"],
                         "created_at": now, "supersedes_id": plan.get("supersedes_id"),
                         "version": plan.get("version", 1), "updated_at": now})
                    records.append({
                        "id": rid, "item": e["item"], "value": e["value"],
                        "source_thread_id": row["thread_id"], "source_turn": row["turn"],
                        "created_at": now, "status": "active",
                        "version": plan.get("version", 1),
                        "supersedes_id": plan.get("supersedes_id"),
                    })
                else:
                    dup = conn.execute(text(
                        "SELECT 1 FROM medication_reminders WHERE user_id = :user_id "
                        "AND item = :item AND value = :value"),
                        {"user_id": user_id, "item": e["item"], "value": e["value"]}).first()
                    if dup:
                        continue
                    rid = str(uuid.uuid4())
                    conn.execute(text(
                        "INSERT INTO medication_reminders (id, user_id, item, value, "
                        "source_thread_id, source_turn, created_at) "
                        "VALUES (:id, :user_id, :item, :value, :source_thread_id, "
                        ":source_turn, :created_at)"),
                        {"id": rid, "user_id": user_id, "item": e["item"], "value": e["value"],
                         "source_thread_id": row["thread_id"], "source_turn": row["turn"],
                         "created_at": now})
                    records.append({
                        "id": rid, "item": e["item"], "value": e["value"],
                        "source_thread_id": row["thread_id"], "source_turn": row["turn"],
                        "created_at": now,
                    })
        fresh = conn.execute(text("SELECT * FROM approvals WHERE id = :id"),
                             {"id": approval_id}).mappings().first()
        return "ok", _approval_to_dict(fresh), records


def query_records(user_id: str, keyword: str = None, limit: int = 20) -> list:
    """按关键词模糊查询用户档案条目（仅 active；item/value 任一命中；keyword 为空返回全部）。"""
    sql = ("SELECT id, item, value, source_thread_id, source_turn, created_at, version "
           "FROM records WHERE user_id = :user_id AND status = 'active'")
    args = {"user_id": user_id}
    if keyword:
        sql += " AND (item LIKE :kw OR value LIKE :kw2)"
        args["kw"] = f"%{keyword}%"
        args["kw2"] = f"%{keyword}%"
    sql += " ORDER BY created_at LIMIT :limit"
    args["limit"] = limit
    with _connect() as conn:
        rows = conn.execute(text(sql), args).mappings().all()
        return [dict(r) for r in rows]


def query_medication_reminders(user_id: str, keyword: str = None, limit: int = 20) -> list:
    """按关键词模糊查询用户用药提醒（item/value 任一命中；keyword 为空返回全部）。"""
    sql = ("SELECT id, item, value, source_thread_id, source_turn, created_at "
           "FROM medication_reminders WHERE user_id = :user_id")
    args = {"user_id": user_id}
    if keyword:
        sql += " AND (item LIKE :kw OR value LIKE :kw2)"
        args["kw"] = f"%{keyword}%"
        args["kw2"] = f"%{keyword}%"
    sql += " ORDER BY created_at LIMIT :limit"
    args["limit"] = limit
    with _connect() as conn:
        rows = conn.execute(text(sql), args).mappings().all()
        return [dict(r) for r in rows]
