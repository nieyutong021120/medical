"""健康档案 + 用药提醒服务（Batch C / Batch D）+ 记忆注入过滤压缩（Batch 1）与档案版本冲突（Batch 2）。

审批协议是动作类操作（写档案/记用药提醒）的通用前置：approvals 表 24h 过期、
重复决策幂等（conflict 409）、approve 时按 action_type 同事务写入执行结果
（record_write→records，medication_reminder→medication_reminders）、
approval_requested/approval_decided 事件落线程事件流（审计）。
make_provider 生成 per-request 的档案/用药提醒工具回调（闭包绑定用户/线程/轮次），
经 medical_rag 工具层注入 Agent 决策循环——核心引擎不直接触碰数据库。

Batch 1 记忆注入：build_memory 按 item 类别 / 问题关键词 / 时间过滤档案并摘要压缩，
控制每轮注入决策与生成 prompt 的 token（agent_loop/generation 零改动）。
Batch 2 版本与冲突：records 带状态机（active / superseded / negated）+ 版本链，
写入时确定性冲突判定（否定事实失效旧条目、新陈述覆盖旧条目、无重叠并存），
查询与注入只取 active；审批 payload 附冲突预览（conflicts）供确认卡展示。
"""

from ..db import database as db
from . import thread_service

APPROVAL_TTL_MS = 24 * 3600 * 1000
ITEM_CATEGORIES = ["疾病史", "用药", "过敏史", "手术史", "家族史", "生活习惯", "其他"]
MEDICATION_ITEM_CATEGORIES = ["药品", "用法", "备注"]
MAX_ITEMS = 20
MAX_VALUE_LEN = 500

# ---- 记忆注入参数（Batch 1）：过滤条数上限 / 单条截断 / 注入总预算（字符） ----
MEMORY_MAX_ITEMS = 8
MEMORY_VALUE_SNIPPET = 80
MEMORY_TOTAL_BUDGET = 500

# item 类别 → 问题中的类别关键词（语义优先：问题命中即加权，不依赖与 value 的词面重合）
_CATEGORY_KEYWORDS = {
    "疾病史": ["病", "症", "确诊", "慢性", "既往"],
    "用药": ["药", "服用", "剂量", "处方"],
    "过敏史": ["过敏"],
    "手术史": ["手术", "开刀", "术后"],
    "家族史": ["家族", "遗传", "家人"],
    "生活习惯": ["作息", "饮食", "运动", "睡眠", "抽烟", "喝酒", "习惯"],
    "其他": [],
}

# ---- 冲突判定参数（Batch 2） ----
# 否定前缀按长度降序（先匹配长前缀），如"从来没有高血压"→"高血压"
NEGATION_PREFIXES = ("从来没有", "从未", "没得过", "没有", "否认", "不是", "未患", "无")
SUPERSEDE_OVERLAP = 0.5   # 非否定新写入与旧条目词面重叠达此值 → 旧条目失效（覆盖）
NEGATE_OVERLAP = 0.6      # 否定事实与旧条目词面重叠达此值 → 旧条目失效（更正）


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


# ------------------------------------------------------------------ #
# 文本工具：字符二元组词面重叠（纯标准库，对短医学术语比分词更稳）
# ------------------------------------------------------------------ #
def _bigrams(text: str) -> set:
    """字符二元组集合（如"高血压"→{高血, 血压}）。"""
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _overlap_ratio(a: str, b: str) -> float:
    """词面重叠度：包含关系记 1.0；否则二元组 Jaccard（0~1，越大越相关）。"""
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    ga, gb = _bigrams(a), _bigrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def _strip_negation(value: str) -> str:
    """去掉否定前缀（按长度降序只剥一次）；无前缀时原样返回。"""
    for p in NEGATION_PREFIXES:
        if value.startswith(p):
            return value[len(p):]
    return value


def _is_negation(value: str) -> bool:
    body = _strip_negation(value)
    return bool(body) and body != value


# ------------------------------------------------------------------ #
# 版本与冲突判定（Batch 2，确定性规则，无 LLM 调用）
# ------------------------------------------------------------------ #
def _record_conflicts(existing_rows: list, item: str, value: str) -> dict:
    """同 item 新条目与现有 active 条目的冲突判定：
    - 否定事实（没有/无/否认…开头）：词面重叠达阈值的旧条目置 negated；
    - 非否定新写入：重叠旧条目置 superseded（新条目 version 取旧链最大值+1，链 supersedes_id）；
    - 无重叠：并存（新条目 version 1）。
    返回 {terminate: {旧id: 新状态}, supersedes_id, version}。"""
    plan = {"terminate": {}, "supersedes_id": None, "version": 1}
    if not existing_rows:
        return plan
    if _is_negation(value):
        body = _strip_negation(value)
        for r in existing_rows:
            if _overlap_ratio(body, r["value"]) >= NEGATE_OVERLAP:
                plan["terminate"][r["id"]] = "negated"
        return plan
    hits = [(r, s) for r in existing_rows
            if (s := _overlap_ratio(value, r["value"])) >= SUPERSEDE_OVERLAP]
    if not hits:
        return plan
    for r, _ in hits:
        plan["terminate"][r["id"]] = "superseded"
    best = max(hits, key=lambda x: (x[1], x[0].get("version", 1)))
    plan["supersedes_id"] = best[0]["id"]
    plan["version"] = max(r.get("version", 1) for r, _ in hits) + 1
    return plan


def _preview_conflicts(existing_rows: list, items: list) -> list:
    """审批卡冲突预览：新条目将覆盖/更正哪些现有条目（仅提示；决策时以当时档案为准）。"""
    out = []
    for e in items:
        rows = [r for r in existing_rows if r["item"] == e["item"]]
        plan = _record_conflicts(rows, e["item"], e["value"])
        affected = [{"value": r["value"], "action": plan["terminate"][r["id"]]}
                    for r in rows if r["id"] in plan["terminate"]]
        if affected:
            out.append({"item": e["item"], "value": e["value"], "affected": affected})
    return out


# ------------------------------------------------------------------ #
# 记忆注入（Batch 1）：过滤 + 摘要压缩
# ------------------------------------------------------------------ #
def _memory_score(entry: dict, question: str) -> float:
    """条目相关性打分：类别关键词命中（语义优先）+ value 与问题词面重叠。"""
    score = 0.0
    for kw in _CATEGORY_KEYWORDS.get(entry["item"], []):
        if kw in question:
            score += 2.0
    q_grams = _bigrams(question)
    if q_grams:
        score += 1.5 * len(q_grams & _bigrams(entry["value"]))
    return score


def build_memory(user_id: str, question: str) -> list:
    """构建本轮注入决策/生成 prompt 的记忆摘要：
    ① 按类别关键词（问题命中）与 value 词面重叠打分过滤；
    ② 全部不命中时回退最近条目（如"我平时要注意什么"依赖背景条目）；
    ③ 按 item 分组只留最高分一条；④ value 截断 + 总预算封顶。
    返回 [{item, value}]（与注入格式一致，agent_loop/generation 零改动）。"""
    entries = db.query_records(user_id, None)
    if not entries:
        return []
    scored = [(_memory_score(e, question), e) for e in entries]
    if any(s > 0 for s, _ in scored):
        scored = [p for p in scored if p[0] > 0]
    scored.sort(key=lambda p: (-p[0], -p[1]["created_at"]))
    grouped = {}
    for s, e in scored:
        grouped.setdefault(e["item"], (s, e))
    result, total = [], 0
    for _, e in grouped.values():  # 已按得分排序，同 item 只留最高分一条
        if len(result) >= MEMORY_MAX_ITEMS:
            break
        value = e["value"][:MEMORY_VALUE_SNIPPET]
        if result and total + len(value) > MEMORY_TOTAL_BUDGET:
            break
        result.append({"item": e["item"], "value": value})
        total += len(value)
    return result


# ------------------------------------------------------------------ #
def make_provider(user_id: str, thread_id: str, run_id: str, turn: int) -> dict:
    """构造 per-request 档案/用药提醒工具回调（每请求独立闭包，防并发串扰）。"""
    def query_records(keyword: str = ""):
        return db.query_records(user_id, (keyword or "").strip() or None)

    def create_approval(entries: list, summary: str) -> dict:
        items = _validate_items(entries)
        conflicts = _preview_conflicts(db.query_records(user_id, None), items)
        approval = db.create_approval(
            user_id, thread_id, turn, "record_write", items, summary, APPROVAL_TTL_MS,
            extra_payload={"conflicts": conflicts} if conflicts else None)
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
    """审批决策：写事件、审批通过时由 DB 层同事务落档案（含版本/冲突处理）；线程若仍挂起等待审批则回 completed。
    返回 (状态, 审批, records)。状态: ok / conflict（已处理）/ expired / not_found。"""
    status, approval, records = db.decide_approval(
        user_id, approval_id, decision, conflict_fn=_record_conflicts)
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
