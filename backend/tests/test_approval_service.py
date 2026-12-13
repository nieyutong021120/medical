"""审批协议 + 健康档案/用药提醒服务层确定性测试（Batch C/D，无需 LLM/检索，工作区 python 可跑）。

覆盖：审批创建/同意落库（同事务）/拒绝不落库/重复决策幂等(conflict)/过期(expired)/
跨用户隔离(not_found)/惰性过期列表/档案查询过滤/同 item+value 去重/
provider 事件流（approval_requested/approval_decided）与线程状态迁移（awaiting_approval→completed）/
用药提醒审批（Batch D：action_type 分发落 medication_reminders、类别校验、与档案表隔离）/
记忆注入过滤压缩（Batch 1：类别/关键词/时间过滤、item 分组、截断与预算封顶）/
档案版本与冲突（Batch 2：覆盖失效/否定失效/并存/失效值重建、冲突预览、查询只取 active）。

Batch 3 起走 SQLAlchemy 数据访问层；仅需 sqlalchemy（无需 LLM/检索/数据库服务，SQLite 临时库隔离）。

运行（工作区 shell 即可）：
  /d/anaconda/python.exe -X utf8 backend/tests/test_approval_service.py
"""

import sys
import tempfile
import time
from pathlib import Path

from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.db import database as db          # noqa: E402
from app.services import record_service, thread_service  # noqa: E402


def fresh_db():
    """隔离临时库：configure 指向临时 SQLite 文件后建表。"""
    path = Path(tempfile.mkdtemp(prefix="med_record_test_")) / "test.db"
    db.DB_PATH = path
    db.configure(f"sqlite:///{path.as_posix()}")
    db.init_db()


def new_user(name):
    return db.create_user(name, "pw-" + name)


PASSED = []


def check(name, cond, detail=""):
    assert cond, f"FAIL: {name} {detail}"
    PASSED.append(name)
    print(f"  PASS {name}")


def test_approval_lifecycle():
    print("[1] 审批生命周期：创建→同意落库→重复决策幂等")
    fresh_db()
    u = new_user("alice")
    thread = db.create_thread(u["id"], type_="record")
    appr = db.create_approval(u["id"], thread["id"], 1, "record_write",
                              [{"item": "疾病史", "value": "高血压"},
                               {"item": "用药", "value": "氨氯地平"}],
                              "高血压（疾病史）、氨氯地平（用药）", record_service.APPROVAL_TTL_MS)
    check("创建即 pending", appr["status"] == "pending")
    check("items 还原", appr["items"][1] == {"item": "用药", "value": "氨氯地平"})

    status, decided, recs = record_service.decide(u["id"], appr["id"], "approve")
    check("approve 返回 ok", status == "ok")
    check("审批置 approved 且有决策时间", decided["status"] == "approved" and decided["decided_at"])
    check("同事务落 2 条档案", len(recs) == 2)
    rows = db.query_records(u["id"])
    check("档案查询命中 2 条", len(rows) == 2)
    check("档案来源线程/轮次", rows[0]["source_thread_id"] == thread["id"] and rows[0]["source_turn"] == 1)

    status2, _, _ = record_service.decide(u["id"], appr["id"], "reject")
    check("重复决策 conflict（幂等）", status2 == "conflict")
    check("拒绝不改变档案", len(db.query_records(u["id"])) == 2)


def test_reject_and_expiry():
    print("[2] 拒绝不落库 + 过期（惰性置位）")
    fresh_db()
    u = new_user("bob")
    thread = db.create_thread(u["id"], type_="record")
    a1 = db.create_approval(u["id"], thread["id"], 1, "record_write",
                            [{"item": "过敏史", "value": "青霉素"}], "青霉素（过敏史）",
                            record_service.APPROVAL_TTL_MS)
    status, decided, recs = record_service.decide(u["id"], a1["id"], "reject")
    check("reject 返回 ok", status == "ok")
    check("审批置 rejected", decided["status"] == "rejected")
    check("拒绝不落档案", len(recs) == 0 and db.query_records(u["id"]) == [])

    a2 = db.create_approval(u["id"], thread["id"], 2, "record_write",
                            [{"item": "疾病史", "value": "糖尿病"}], "糖尿病（疾病史）", ttl_ms=0)
    status2, decided2, recs2 = record_service.decide(u["id"], a2["id"], "approve")
    check("过期审批返回 expired", status2 == "expired")
    check("过期审批置 expired", decided2["status"] == "expired")
    check("过期不落档案", len(recs2) == 0)

    a3 = db.create_approval(u["id"], thread["id"], 3, "record_write",
                            [{"item": "疾病史", "value": "哮喘"}], "哮喘（疾病史）",
                            record_service.APPROVAL_TTL_MS)
    pending = record_service.list_pending(u["id"])
    check("待处理列表只含未过期", len(pending) == 1 and pending[0]["id"] == a3["id"])
    a4 = db.create_approval(u["id"], thread["id"], 4, "record_write",
                            [{"item": "疾病史", "value": "X"}], "X", ttl_ms=-1)
    pending2 = record_service.list_pending(u["id"])
    check("惰性过期后列表不变", len(pending2) == 1)
    status3, _, _ = record_service.decide(u["id"], a4["id"], "approve")
    check("惰性过期后决策 expired", status3 == "expired")


def test_isolation_and_query():
    print("[3] 跨用户隔离 + 档案查询过滤")
    fresh_db()
    alice, bob = new_user("alice"), new_user("bob")
    t1 = db.create_thread(alice["id"], type_="record")
    appr = db.create_approval(alice["id"], t1["id"], 1, "record_write",
                              [{"item": "用药", "value": "阿司匹林"},
                               {"item": "过敏史", "value": "青霉素"},
                               {"item": "疾病史", "value": "高血压"}],
                              "s", record_service.APPROVAL_TTL_MS)
    record_service.decide(alice["id"], appr["id"], "approve")

    status, _, _ = record_service.decide(bob["id"], appr["id"], "approve")
    check("他人决策 not_found", status == "not_found")
    check("他人档案为空", db.query_records(bob["id"]) == [])
    check("get_approval 越权为 None", db.get_approval(bob["id"], appr["id"]) is None)

    check("关键词过滤（用药）", [r["value"] for r in db.query_records(alice["id"], "用药")]
          == ["阿司匹林"])
    check("关键词命中 value（阿司匹林）", len(db.query_records(alice["id"], "阿司匹林")) == 1)
    check("无关键词返回全部", len(db.query_records(alice["id"])) == 3)
    check("limit 生效", len(db.query_records(alice["id"], limit=1)) == 1)


def test_dedupe_and_provider_flow():
    print("[4] 同条目去重 + provider 事件流与线程状态迁移")
    fresh_db()
    u = new_user("carol")
    thread = db.create_thread(u["id"], type_="record")
    provider = record_service.make_provider(u["id"], thread["id"], "run-1", 1)

    entries = [{"item": "疾病史", "value": "高血压"}, {"item": "用药", "value": "氨氯地平"}]
    appr = provider["create_approval"](entries, "高血压（疾病史）、氨氯地平（用药）")
    check("provider 建审批", appr["status"] == "pending")
    check("provider 查询空档案", provider["query_records"]("用药") == [])

    ev1 = db.list_events(thread["id"])
    check("approval_requested 事件已落", any(e["kind"] == "approval_requested" for e in ev1))

    thread_service.finish_turn(u["id"], thread["id"], "awaiting_approval",
                               snapshot={"approval_id": appr["id"]})
    status, _, recs = record_service.decide(u["id"], appr["id"], "approve")
    check("决策 ok 且落 2 条", status == "ok" and len(recs) == 2)
    ev2 = db.list_events(thread["id"])
    check("approval_decided 事件已落", any(e["kind"] == "approval_decided" for e in ev2))
    check("线程迁回 completed", db.get_thread(u["id"], thread["id"])["status"] == "completed")

    # 再次提议同内容 → 审批通过但同 item+value 去重，不新增档案
    thread_service.finish_turn(u["id"], thread["id"], "awaiting_approval",
                               snapshot={"approval_id": appr["id"]})
    appr2 = provider["create_approval"](entries, "重复")
    thread_service.finish_turn(u["id"], thread["id"], "awaiting_approval",
                               snapshot={"approval_id": appr2["id"]})
    status2, _, recs2 = record_service.decide(u["id"], appr2["id"], "approve")
    check("重复内容审批 ok", status2 == "ok")
    check("同 item+value 去重不落库", len(recs2) == 0 and len(db.query_records(u["id"])) == 2)


def test_provider_validation():
    print("[5] 条目边界校验（LLM 输出边界）")
    fresh_db()
    u = new_user("dave")
    thread = db.create_thread(u["id"], type_="record")
    provider = record_service.make_provider(u["id"], thread["id"], "run-1", 1)

    def expect_error(name, entries, summary="s"):
        try:
            provider["create_approval"](entries, summary)
            raise AssertionError(f"FAIL: {name} 未抛错")
        except ValueError:
            PASSED.append(name)
            print(f"  PASS {name}")

    expect_error("空条目列表", [])
    expect_error("非列表", {"item": "x"})
    expect_error("条目缺 value", [{"item": "疾病史"}])
    expect_error("非法 item 类别", [{"item": "血压", "value": "150"}])
    expect_error("超长 value", [{"item": "其他", "value": "x" * 501}])
    expect_error("超过条目上限", [{"item": "其他", "value": f"v{i}"}
                                  for i in range(record_service.MAX_ITEMS + 1)])
    check("校验失败不产生审批", db.list_pending_approvals(u["id"]) == [])


def test_medication_reminder_flow():
    print("[6] 用药提醒审批：action_type 分发落表 + 类别校验 + 与档案隔离")
    fresh_db()
    u = new_user("erin")
    thread = db.create_thread(u["id"], type_="unified")
    provider = record_service.make_provider(u["id"], thread["id"], "run-1", 1)

    entries = [{"item": "药品", "value": "氨氯地平"}, {"item": "用法", "value": "一天一次，早上"}]
    appr = provider["create_medication_approval"](entries, "氨氯地平、一天一次，早上")
    check("提醒审批 action_type", appr["action_type"] == "medication_reminder")
    check("提醒审批创建即 pending", appr["status"] == "pending")
    check("审批 items 还原", appr["items"][0] == {"item": "药品", "value": "氨氯地平"})

    status, decided, recs = record_service.decide(u["id"], appr["id"], "approve")
    check("approve 返回 ok", status == "ok")
    check("落 2 条提醒记录", len(recs) == 2)
    check("records 表不受影响", db.query_records(u["id"]) == [])
    rows = db.query_medication_reminders(u["id"])
    check("提醒表命中 2 条", len(rows) == 2)
    check("提醒来源线程/轮次", rows[0]["source_thread_id"] == thread["id"] and rows[0]["source_turn"] == 1)
    check("提醒关键词过滤", [r["value"] for r in db.query_medication_reminders(u["id"], "用法")]
          == ["一天一次，早上"])
    ev = db.list_events(thread["id"])
    check("approval_requested 事件已落", any(e["kind"] == "approval_requested" for e in ev))

    # 拒绝不落提醒表
    appr2 = provider["create_medication_approval"](
        [{"item": "药品", "value": "阿司匹林"}], "阿司匹林")
    record_service.decide(u["id"], appr2["id"], "reject")
    check("拒绝不落提醒表", len(db.query_medication_reminders(u["id"])) == 2)

    # 重复内容去重
    appr3 = provider["create_medication_approval"](entries, "重复")
    status3, _, recs3 = record_service.decide(u["id"], appr3["id"], "approve")
    check("重复提醒内容去重", status3 == "ok" and len(recs3) == 0
          and len(db.query_medication_reminders(u["id"])) == 2)

    # 类别校验：提醒只允许 药品/用法/备注，档案类别（如 疾病史）不合法
    def expect_error(name, entries):
        try:
            provider["create_medication_approval"](entries, "s")
            raise AssertionError(f"FAIL: {name} 未抛错")
        except ValueError:
            PASSED.append(name)
            print(f"  PASS {name}")

    expect_error("提醒非法类别（疾病史）", [{"item": "疾病史", "value": "高血压"}])
    expect_error("提醒非法类别（剂量）", [{"item": "剂量", "value": "5mg"}])
    expect_error("提醒空条目", [])
    check("校验失败不产生审批", db.list_pending_approvals(u["id"]) == [])


def test_build_memory_filtering():
    print("[7] 记忆注入（Batch 1）：类别/关键词/时间过滤 + item 分组 + 截断与预算")
    fresh_db()
    u = new_user("frank")
    thread = db.create_thread(u["id"], type_="record")
    appr = db.create_approval(u["id"], thread["id"], 1, "record_write",
                              [{"item": "疾病史", "value": "高血压"},
                               {"item": "用药", "value": "氨氯地平"},
                               {"item": "过敏史", "value": "青霉素"},
                               {"item": "手术史", "value": "阑尾切除术"}],
                              "s", record_service.APPROVAL_TTL_MS)
    record_service.decide(u["id"], appr["id"], "approve")

    mem = record_service.build_memory(u["id"], "我吃降压药要注意什么")
    check("类别关键词命中用药", [m["item"] for m in mem] == ["用药"])
    check("无关条目被过滤", all(m["item"] != "手术史" for m in mem))

    mem2 = record_service.build_memory(u["id"], "我平时要注意什么")
    check("全不命中回退最近条目", len(mem2) == 4)

    # 同 item 分组：两条用药都命中类别关键词时只留一条
    appr2 = db.create_approval(u["id"], thread["id"], 2, "record_write",
                               [{"item": "用药", "value": "阿司匹林"}], "s",
                               record_service.APPROVAL_TTL_MS)
    record_service.decide(u["id"], appr2["id"], "approve")
    mem3 = record_service.build_memory(u["id"], "我吃什么药")
    check("同 item 只留一条", [m["item"] for m in mem3].count("用药") == 1)

    # 截断与预算：超长 value 截到 snippet，总注入量不超预算
    long_val = "阿" * 200
    appr3 = db.create_approval(u["id"], thread["id"], 3, "record_write",
                               [{"item": "其他", "value": long_val}], "s",
                               record_service.APPROVAL_TTL_MS)
    record_service.decide(u["id"], appr3["id"], "approve")
    mem4 = record_service.build_memory(u["id"], "其他")
    check("value 截断到 snippet",
          all(len(m["value"]) <= record_service.MEMORY_VALUE_SNIPPET for m in mem4))
    check("总注入量不超预算",
          sum(len(m["value"]) for m in mem4) <= record_service.MEMORY_TOTAL_BUDGET)

    check("空档案记忆为空", record_service.build_memory(new_user("fresh")["id"], "任何问题") == [])


def test_record_version_conflict():
    print("[8] 档案版本与冲突（Batch 2）：覆盖/否定/并存/重建 + 冲突预览 + 只取 active")
    fresh_db()
    u = new_user("grace")
    thread = db.create_thread(u["id"], type_="record")
    provider = record_service.make_provider(u["id"], thread["id"], "run-1", 1)

    def approve(entries):
        appr = provider["create_approval"](entries, "s")
        status, _, recs = record_service.decide(u["id"], appr["id"], "approve")
        assert status == "ok", f"approve 失败: {status}"
        return appr, recs

    def rows_by_value(value):
        with db._connect() as conn:
            rows = conn.execute(text(
                "SELECT status, version, supersedes_id FROM records "
                "WHERE user_id = :user_id AND value = :value"),
                {"user_id": u["id"], "value": value}).mappings().all()
        return [dict(r) for r in rows]

    appr1, recs1 = approve([{"item": "疾病史", "value": "高血压"}])
    check("新事实 version=1", recs1[0]["version"] == 1)
    check("建审批无冲突预览", not appr1.get("conflicts"))

    appr2, recs2 = approve([{"item": "疾病史", "value": "高血压3年"}])
    check("覆盖：新条目 version=2 并链 supersedes_id",
          recs2[0]["version"] == 2 and recs2[0]["supersedes_id"] == recs1[0]["id"])
    check("审批卡预览覆盖", appr2.get("conflicts") == [
        {"item": "疾病史", "value": "高血压3年",
         "affected": [{"value": "高血压", "action": "superseded"}]}])
    check("旧条目置 superseded", rows_by_value("高血压")[0]["status"] == "superseded")
    check("查询只见 active", [r["value"] for r in db.query_records(u["id"])] == ["高血压3年"])

    appr3, recs3 = approve([{"item": "疾病史", "value": "没有高血压"}])
    check("审批卡预览更正", appr3.get("conflicts") == [
        {"item": "疾病史", "value": "没有高血压",
         "affected": [{"value": "高血压3年", "action": "negated"}]}])
    check("被否定条目置 negated", rows_by_value("高血压3年")[0]["status"] == "negated")
    check("否定后只剩否定事实",
          [r["value"] for r in db.query_records(u["id"])] == ["没有高血压"])

    approve([{"item": "疾病史", "value": "糖尿病"}])
    check("同 item 无重叠并存", sorted(r["value"] for r in db.query_records(u["id"]))
          == sorted(["没有高血压", "糖尿病"]))

    appr5, recs5 = approve([{"item": "疾病史", "value": "高血压"}])
    check("失效值可重建（active-only 去重不拦）", recs5[0]["version"] == 2
          and recs5[0]["supersedes_id"] == recs3[0]["id"]
          and "高血压" in [r["value"] for r in db.query_records(u["id"])])

    # 用药提醒表无版本/冲突列，行为不变
    appr6 = provider["create_medication_approval"](
        [{"item": "药品", "value": "阿司匹林"}], "阿司匹林")
    check("用药提醒审批无 conflicts 字段", appr6.get("conflicts") == [])


def main():
    test_approval_lifecycle()
    test_reject_and_expiry()
    test_isolation_and_query()
    test_dedupe_and_provider_flow()
    test_provider_validation()
    test_medication_reminder_flow()
    test_build_memory_filtering()
    test_record_version_conflict()
    print(f"\n全部通过: {len(PASSED)} 项")


if __name__ == "__main__":
    main()
