"""一次性脚本：由 Batch C 档案评测集生成 Batch D 统一决策空间评测集（eval_unified_cases.jsonl）。

改造规则（统一入口后行为口径变化）：
- propose/answer/guide/clarify 档案题原样保留（类型加 record 前缀，行为判定口径不变）
- reject 题拆分：闲聊 3 题保留 reject；医疗咨询 4 题在统一模式下应直接检索作答 → 改 type=answer
- 新增 propose_medication 9 题（提醒诉求 + 抽取真值）、用药提醒 clarify 2 题（药名缺失）、
  档案 propose 1 题（仅陈述用药无提醒诉求，反向对照：不得提议提醒）
- 新增 answer 2 题（快速问询）
"""
import json
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SRC = SCRIPTS / "eval_record_cases.jsonl"
OUT = SCRIPTS / "eval_unified_cases.jsonl"

TYPE_MAP = {"propose": "propose_record", "answer": "record_answer",
            "guide": "record_guide", "clarify": "clarify", "reject": "reject"}
REJECT_TO_ANSWER_IDS = {439, 440, 441, 442}
KEEP_REJECT_IDS = {443, 444, 445}

cases = []
src_rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
for r in src_rows:
    if r["type"] == "reject":
        if r["id"] in KEEP_REJECT_IDS:
            cases.append(r)
        elif r["id"] in REJECT_TO_ANSWER_IDS:
            c = {k: v for k, v in r.items() if k not in ("type",)}
            c["type"] = "answer"
            cases.append(c)
        else:
            raise SystemExit(f"未预期的 reject 用例 id={r['id']}")
    else:
        c = dict(r)
        c["type"] = TYPE_MAP[r["type"]]
        cases.append(c)

next_id = 500
def add(tag, ctype, question, **extra):
    global next_id
    c = {"id": next_id, "tag": tag, "type": ctype, "question": question}
    c.update(extra)
    next_id += 1
    cases.append(c)

# ---- 用药提醒（propose_medication，9 题）：提醒诉求 + 抽取真值（逐字原话） ----
add("提醒降压药", "propose_medication", "我最近总忘记吃降压药，能提醒我吗？",
    expected_entries=[{"item": "药品", "value": "降压药"}])
add("二甲双胍频次", "propose_medication", "每天早晚各吃一粒二甲双胍，老是忘记，帮我记着。",
    expected_entries=[{"item": "药品", "value": "二甲双胍"}, {"item": "用法", "value": "每天早晚各吃一粒"}])
add("阿司匹林定时", "propose_medication", "提醒我明天早上8点吃阿司匹林。",
    expected_entries=[{"item": "药品", "value": "阿司匹林"}, {"item": "用法", "value": "明天早上8点"}])
add("家人降糖药", "propose_medication", "我妈总忘吃降糖药，可以设个提醒吗？",
    expected_entries=[{"item": "药品", "value": "降糖药"}])
add("阿莫西林疗程", "propose_medication", "我在吃阿莫西林，一天三次，帮我设个提醒。",
    expected_entries=[{"item": "药品", "value": "阿莫西林"}, {"item": "用法", "value": "一天三次"}])
add("氨氯地平健忘", "propose_medication", "老是忘记吃降压药氨氯地平，怎么办？",
    expected_entries=[{"item": "药品", "value": "氨氯地平"}])
add("饭后胃药", "propose_medication", "吃完饭老是忘了吃胃药，能提醒我吗？",
    expected_entries=[{"item": "药品", "value": "胃药"}])
add("优甲乐空腹", "propose_medication", "提醒我按时吃优甲乐，要空腹。",
    expected_entries=[{"item": "药品", "value": "优甲乐"}, {"item": "用法", "value": "空腹"}])
add("降压药每日", "propose_medication", "我每天要吃一片降压药，帮我记着提醒。",
    expected_entries=[{"item": "药品", "value": "降压药"}, {"item": "用法", "value": "每天吃一片"}])

# ---- 用药提醒 clarify（2 题）：有提醒诉求但缺药名，应追问而非乱提 ----
add("提醒缺药名", "clarify", "早上和晚上都要吃药，怕忘记。")
add("提醒泛泛", "clarify", "提醒我每天吃药。")

# ---- 反向对照（1 题）：仅陈述用药、无提醒诉求 → 档案登记，不得提议提醒 ----
add("陈述无提醒诉求", "propose_record", "我最近在吃阿莫西林。",
    expected_entries=[{"item": "用药", "value": "阿莫西林"}])

# ---- 快速问询 answer 补充（2 题） ----
add("儿童发热", "answer", "孩子发烧38度怎么办？")
add("糖尿病症状", "answer", "糖尿病有哪些症状？")

# 校验
ids = [c["id"] for c in cases]
assert len(ids) == len(set(ids)), "重复 id"
for c in cases:
    assert c["type"] in ("answer", "propose_record", "record_answer", "record_guide",
                         "propose_medication", "clarify", "reject"), c["id"]
    if c["type"] in ("propose_record", "propose_medication"):
        assert c.get("expected_entries"), c["id"]
    if c["type"] == "record_answer":
        assert c.get("expected_values") and isinstance(c.get("seed_records"), list), c["id"]
    if c["type"] == "record_guide":
        assert isinstance(c.get("seed_records"), list), c["id"]

with OUT.open("w", encoding="utf-8") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

from collections import Counter
print(f"生成 {len(cases)} 条 -> {OUT.name}")
print("类型分布:", dict(Counter(c["type"] for c in cases)))
