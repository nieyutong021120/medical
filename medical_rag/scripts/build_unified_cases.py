"""一次性脚本：由 Batch C 档案评测集生成 Batch D 统一决策空间评测集（eval_unified_cases.jsonl）。

改造规则（统一入口后行为口径变化）：
- propose/answer/guide/clarify 档案题原样保留（类型加 record 前缀，行为判定口径不变）
- reject 题拆分：闲聊 3 题保留 reject；医疗咨询 4 题在统一模式下应直接检索作答 → 改 type=answer
- 新增 propose_medication 9 题（提醒诉求 + 抽取真值）、用药提醒 clarify 2 题（药名缺失）、
  档案 propose 1 题（仅陈述用药无提醒诉求，反向对照：不得提议提醒）
- 新增 answer 2 题（快速问询）
- Batch D2 追加（2026-12-11）：
  - 提案并行检索 4 题：陈述健康信息且带咨询诉求，期望卡片 + 检索作答同时出现
  - 记忆体系多轮 3 题：seed_records（注入 memory）+ 对话历史，追问不含关键词，
    回答须结合档案命中 expected_mention；record_answer/record_guide 题带 seed_records，
    在 memory 注入后天然成为"档案查询仍走 query_record"的守卫用例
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

# ---- Batch D2：提案并行检索（4 题）——陈述健康信息且带咨询诉求，卡片 + 检索作答并行 ----
add("高血压咨询登记", "propose_record", "我有高血压，平时要注意什么？",
    expected_entries=[{"item": "疾病史", "value": "高血压"}])
add("青霉素过敏咨询", "propose_record", "我对青霉素过敏，吃头孢可以吗？",
    expected_entries=[{"item": "过敏史", "value": "青霉素"}])
add("阿司匹林咨询登记", "propose_record", "我一直在吃阿司匹林，这个药有什么要注意的？",
    expected_entries=[{"item": "用药", "value": "阿司匹林"}])
add("氨氯地平提醒咨询", "propose_medication", "我每天吃氨氯地平，老忘记吃，这个药有什么副作用吗？",
    expected_entries=[{"item": "药品", "value": "氨氯地平"}, {"item": "用法", "value": "每天"}])

# ---- Batch D2：记忆体系多轮（3 题）——seed_records 注入 memory + 对话历史，
#      追问本身不含关键词，回答须结合档案命中 expected_mention ----
add("记忆高血压注意", "answer", "那我平时要注意什么？",
    history=[{"role": "user", "text": "我有高血压。"},
             {"role": "assistant", "text": "已了解您有高血压病史，确认后会写入您的健康档案，请查看下方卡片。"}],
    seed_records=[{"item": "疾病史", "value": "高血压"}],
    expected_mention="高血压")
add("记忆阿司匹林用法", "answer", "我这样吃药行吗？",
    history=[{"role": "user", "text": "我每天睡前吃一片阿司匹林。"},
             {"role": "assistant", "text": "已了解您每天睡前服用一片阿司匹林，确认后会写入您的健康档案。"}],
    seed_records=[{"item": "用药", "value": "阿司匹林"}, {"item": "用法", "value": "每天睡前吃一片"}],
    expected_mention="阿司匹林")
add("记忆慢病注意", "answer", "我这种病平时要注意什么？",
    history=[{"role": "user", "text": "我有高血压，在吃氨氯地平。"},
             {"role": "assistant", "text": "已了解您有高血压病史并服用氨氯地平，确认后会写入您的健康档案。"}],
    seed_records=[{"item": "疾病史", "value": "高血压"}, {"item": "用药", "value": "氨氯地平"}],
    expected_mention="高血压")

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
    if c.get("expected_mention"):
        assert c["type"] == "answer" and c.get("seed_records") and c.get("history"), c["id"]

with OUT.open("w", encoding="utf-8") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

from collections import Counter
print(f"生成 {len(cases)} 条 -> {OUT.name}")
print("类型分布:", dict(Counter(c["type"] for c in cases)))
