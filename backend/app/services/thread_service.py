"""线程（任务执行单元）业务层：打开/轮次生命周期/状态迁移/快照/事件流。SQL 在 db/database.py。

线程与消息的关系：messages 表继续做用户可见文本的展示层（前端落库流程不变），
threads/events 是 Agent 执行过程层——状态机、工具轨迹、断点重放、审计都基于它。
"""

import uuid

from ..db import database as db


def uid() -> str:
    return str(uuid.uuid4())


def get_or_create_thread(user_id: str, conv_id=None, type_="qa") -> dict:
    """按会话找线程（一对话一线程），没有则新建；无会话时线程独立存在。"""
    if conv_id:
        t = db.get_thread_by_conv(user_id, conv_id)
        if t:
            return t
    return db.create_thread(user_id, conv_id, type_)


def get_thread(user_id: str, thread_id: str):
    return db.get_thread(user_id, thread_id)


def prior_clarification(thread: dict):
    """挂起恢复：线程处于等待输入时，取快照里的追问内容供下一轮注入 Agent 决策。"""
    if thread.get("status") != "waiting_input":
        return None
    return (thread.get("snapshot") or {}).get("clarification")


def begin_turn(user_id: str, thread_id: str, run_id: str, question: str) -> int:
    """新一轮开始：状态置 running、清空快照、记录 user_message 事件，返回轮次序号。"""
    turn = db.count_events(thread_id, kind="user_message") + 1
    db.update_thread_status(user_id, thread_id, "running")
    db.append_event(thread_id, {
        "run_id": run_id, "turn": turn, "kind": "user_message", "text": question,
    })
    return turn


def finish_turn(user_id: str, thread_id: str, status: str, snapshot: dict = None) -> bool:
    """轮次终态迁移。waiting_input（追问）/ awaiting_approval（待审批）保留快照，其余状态清空。"""
    return db.update_thread_status(
        user_id, thread_id, status,
        snapshot if status in ("waiting_input", "awaiting_approval") else None,
    )


def record_event(thread_id: str, run_id: str, turn: int, kind: str,
                 text: str = None, payload: dict = None) -> dict:
    """追加事件，返回带线程内序号 seq 的事件（供 SSE id 行与断点重放游标使用）。"""
    return db.append_event(thread_id, {
        "run_id": run_id, "turn": turn, "kind": kind, "text": text, "payload": payload,
    })


def list_events(user_id: str, thread_id: str, after_seq: int = 0, run_id: str = None):
    """列出事件（先校验线程归属，不属于该用户返回 None）。"""
    if not db.get_thread(user_id, thread_id):
        return None
    return db.list_events(thread_id, after_seq, run_id)
