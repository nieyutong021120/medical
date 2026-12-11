"""健康档案 + 用药提醒服务（Batch C / Batch D）：审批协议（P0③）+ 档案条目与用药提醒读写。

审批协议是动作类操作（写档案/记用药提醒）的通用前置：approvals 表 24h 过期、
重复决策幂等（conflict 409）、approve 时按 action_type 同事务写入执行结果
（record_write→records，medication_reminder→medication_reminders）、
approval_requested/approval_decided 事件落线程事件流（审计）。
make_provider 生成 per-request 的档案/用药提醒工具回调（闭包绑定用户/线程/轮次），
经 medical_rag 工具层注入 Agent 决策循环——核心引擎不直接触碰数据库。
"""

from ..db import database as db
from . import thread_service

APPROVAL_TTL_MS = 24 * 3600 * 1000
ITEM_CATEGORIES = ["疾病史", "用药", "过敏史", "手术史", "家族史", "生活习惯", "其他"]
MEDICATION_ITEM_CATEGORIES = ["药品", "用法", "备注"]
MAX_ITEMS = 20
MAX_VALUE_LEN = 500


def _validate_items(entries, categories=ITEM_CATEGORIES) -> list:
    """条目边界校验（LLM 输出为系统边界）：非法即抛错，由工具管道转为错误观察。"""
    if not isinstance(entries, list) or not entries:
        raise ValueError("条目不能为空")
    if len(entries) > MAX_ITEMS:
        raise ValueError(f"条目数超过上限 {MAX_ITEMS}")
    norm = []
    for e in entries:
        if not isinstance(e, dict):
            raise ValueError("每条目必须是 {item, value} 对象")
        item = str(e.get("item", "")).strip()
        value = str(e.get("value", "")).strip()
        if not item or not value:
            raise ValueError("item 和 value 不能为空")
        if item not in categories:
            raise ValueError(f"item 必须是 {categories} 之一（收到\"{item}\"）")
        if len(value) > MAX_VALUE_LEN:
            raise ValueError("条目内容过长")
        norm.append({"item": item, "value": value})
    return norm


def make_provider(user_id: str, thread_id: str, run_id: str, turn: int) -> dict:
    """构造 per-request 档案/用药提醒工具回调（每请求独立闭包，防并发串扰）。"""
    def query_records(keyword: str = ""):
        return db.query_records(user_id, (keyword or "").strip() or None)

    def create_approval(entries: list, summary: str) -> dict:
        items = _validate_items(entries)
        approval = db.create_approval(
            user_id, thread_id, turn, "record_write", items, summary, APPROVAL_TTL_MS)
        thread_service.record_event(thread_id, run_id, turn, "approval_requested",
                                    payload={"approval_id": approval["id"], "items": items})
        return approval

    def create_medication_approval(entries: list, summary: str) -> dict:
        items = _validate_items(entries, categories=MEDICATION_ITEM_CATEGORIES)
        approval = db.create_approval(
            user_id, thread_id, turn, "medication_reminder", items, summary, APPROVAL_TTL_MS)
        thread_service.record_event(thread_id, run_id, turn, "approval_requested",
                                    payload={"approval_id": approval["id"], "items": items})
        return approval

    return {
        "query_records": query_records,
        "create_approval": create_approval,
        "create_medication_approval": create_medication_approval,
    }


def decide(user_id: str, approval_id: str, decision: str):
    """审批决策：写事件、审批通过时由 DB 层同事务落档案；线程若仍挂起等待审批则回 completed。
    返回 (状态, 审批, records)。状态: ok / conflict（已处理）/ expired / not_found。"""
    status, approval, records = db.decide_approval(user_id, approval_id, decision)
    if status != "ok" or approval is None:
        return status, approval, []
    thread = db.get_thread(user_id, approval["thread_id"])
    if thread:
        thread_service.record_event(
            approval["thread_id"], thread_service.uid(), approval["turn"], "approval_decided",
            payload={"approval_id": approval_id, "decision": decision,
                     "n_records": len(records)})
        if thread["status"] == "awaiting_approval":
            thread_service.finish_turn(user_id, approval["thread_id"], "completed")
    return "ok", approval, records


def list_pending(user_id: str) -> list:
    return db.list_pending_approvals(user_id)


def get_user_records(user_id: str) -> list:
    """用户已登记档案条目（记忆体系）：注入决策与生成，供个性化作答与检索词构造。"""
    return db.query_records(user_id, None)
