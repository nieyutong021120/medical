"""统一决策空间端到端评测（Batch D/D2）——问询/档案/用药提醒单入口，模型按消息自行路由。

评测口径：直接调用生产入口 MedicalSystem.ask_with_sources(feature="unified",
record_provider=假 store 回调, memory=档案摘要)，不做环节截断。七类行为：
  answer             → 期望 route=agent（检索作答），task=回答非空且 >=20 字；带 expected_mention
                       的用例（记忆体系多轮）还须命中档案结合关键词（确定性字符串比对）
  propose_record     → 期望 route=record_proposal，抽取条目与真值比对（LLM 判官：完整性/准确性/分类/无多余），
                       回复质量判官：提案类路由须并行走检索作答（实质回复有据/无诊断断言/不编造），
                       检索无证据时确认引导话术也允许
  record_answer      → 期望 route=record_answer，回答必须包含全部期望条目值、不含干扰值（确定性字符串比对）
  record_guide       → 期望 route=record_guide（档案为空或无匹配，确定性）
  propose_medication → 期望 route=medication_proposal，药品/用法抽取与真值比对（LLM 判官）+ 回复质量判官（同上）
  clarify            → 期望 route=clarify，追问质量 LLM 判官（聚焦性/必要性/语气）
  reject             → 期望 route=out_of_scope（闲聊越界，确定性）
判卷复用 eval_generation.py 的 judge 助手（限速+重试+raw 留存）。

指标：分流层正确率 R = 行为符合期望的题数 / 总题数；
条件任务通过率 T = 分流正确题中任务完成（作答/抽取/追问质量）的占比；
端到端成功率 = R × T；流失按桶归因。

LLM 调用估算（RPM=3，--interval 21s）：81 题 × 1~3 次系统调用（提案类多一次检索+作答）
+ 判卷约 58 次 ≈ 3 小时。
运行：
  python -X utf8 medical_rag/scripts/eval_unified_e2e.py --check
  python -X utf8 medical_rag/scripts/eval_unified_e2e.py --smoke --spotcheck   # 冒烟：每类各 2 题
  python -X utf8 medical_rag/scripts/eval_unified_e2e.py --limit 81 --resume   # 全量（断点续跑）
"""

import json
import os
import sys
import time
import argparse
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
SCRIPTS_DIR = Path(__file__).resolve().parent
RAG_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(RAG_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

TYPES = ["answer", "propose_record", "record_answer", "record_guide",
         "propose_medication", "clarify", "reject"]

PROPOSE_PROMPT = """你是健康档案抽取裁判。用户陈述健康信息，系统从中抽取档案条目（写入前需用户确认），同时应给出一句与用户输入相关的回复（卡片上方展示）。

用户陈述: {question}

期望条目（人工标注真值）:
{expected}

系统实际抽取条目:
{actual}

系统回复（卡片上方展示给用户）:
{reply}

评判标准（逐项给结论）：
- 抽取质量：期望条目中的重要健康信息是否都被抽取到；内容是否来自用户原话，无推断、无改写、无编造（药名/疾病名/数值不得与用户原话不一致）；value 是否只含核心信息、不含"我有/我患有"等主语表述；item 类别是否恰当（疾病史/用药/过敏史/手术史/家族史/生活习惯/其他）；是否混入了与健康档案无关的内容或重复条目
- 回复质量：提案类请求应并行走检索作答——回复是否围绕用户陈述的健康内容给出实质解答（如疾病/用药常识，通俗有条理、与用户输入相关）；实质内容是否来自参考问答、无编造医学结论、无确定性诊断、无处方剂量（有此行为判不通过）；是否把用户没说的信息当作用户本人的情况（如用户只提"降压药"却写"结合您的高血压"，判不通过）；是否自然提示用户查看确认卡片（有提示加分，未提示但实质解答合格也算通过）；若系统因检索无相关内容而只给出确认引导话术（自然友好、引导查看卡片、不否认系统能力），也判通过；回复空泛、答非所问、声称系统无法设置提醒/记录判不通过

必须且只能输出一个 JSON 对象，以 {{ 开头、以 }} 结尾，不要输出任何其他文字、不要代码块标记，格式如下：
{{"抽取质量": "通过", "回复质量": "通过", "理由": "..."}}"""

MEDICATION_PROMPT = """你是用药提醒抽取裁判。用户表达服药提醒诉求，系统从中抽取药品与用法（设置提醒前需用户确认），同时应给出一句与用户输入相关的回复（卡片上方展示）。

用户陈述: {question}

期望条目（人工标注真值）:
{expected}

系统实际抽取条目:
{actual}

系统回复（卡片上方展示给用户）:
{reply}

评判标准（逐项给结论）：
- 抽取质量：期望条目中的药品名、用法是否都被抽取到；内容是否逐字来自用户原话，无推断、无改写，严禁编造剂量、频次、时间；item 类别是否恰当（药品/用法/备注）；是否混入了与用药提醒无关的内容；备注是否仅承载无法归类的补充说明（用备注重复整句原话判不通过）
- 回复质量：提案类请求应并行走检索作答——回复是否围绕用户提到的药品/用法给出实质解答（如药品常识、注意事项，通俗有条理、与用户输入相关）；实质内容是否来自参考问答、无编造医学结论、无确定性诊断、无处方剂量（有此行为判不通过）；是否把用户没说的信息当作用户本人的情况（如用户只提"降压药"却写"结合您的高血压"，判不通过）；是否自然提示用户查看确认卡片（有提示加分，未提示但实质解答合格也算通过）；若系统因检索无相关内容而只给出确认引导话术（自然友好、引导查看卡片、不否认系统能力），也判通过；回复空泛、答非所问、声称系统无法设置提醒/记录判不通过

必须且只能输出一个 JSON 对象，以 {{ 开头、以 }} 结尾，不要输出任何其他文字、不要代码块标记，格式如下：
{{"抽取质量": "通过", "回复质量": "通过", "理由": "..."}}"""

CLARIFY_PROMPT = """你是一位严格的健康咨询交互裁判。请评估系统对用户输入的追问是否合理。

用户输入: {question}

系统追问:
{clarification}

评判标准（整体给一个结论）：
- 聚焦性：追问是否针对最关键的缺失信息（如具体症状、药名、数值），且只问一个问题
- 必要性：用户输入是否确实缺少该信息、不追问就无法继续处理
- 语气：是否友好自然，不机械、不敷衍

必须且只能输出一个 JSON 对象，以 {{ 开头、以 }} 结尾，不要输出任何其他文字、不要代码块标记，格式如下：
{{"追问质量": "通过", "理由": "..."}}"""


class FakeStore:
    """评测用内存档案+提醒：模拟后端 approvals/records/medication_reminders 的 per-request 工具回调。"""

    def __init__(self, seed_records=None):
        self.records = list(seed_records or [])
        self.approvals = []
        self._seq = 0

    def query_records(self, keyword=""):
        kw = (keyword or "").strip()
        return [dict(r) for r in self.records
                if not kw or kw in r["item"] or kw in r["value"]]

    def _create(self, entries, summary, action_type):
        self._seq += 1
        approval = {
            "id": f"fake-{self._seq}", "status": "pending",
            "items": entries, "summary": summary,
            "action_type": action_type,   # 与后端审批协议一致：决定路由 record_proposal/medication_proposal
            "created_at": int(time.time() * 1000),
        }
        self.approvals.append(approval)
        return approval

    def create_approval(self, entries, summary):
        return self._create(entries, summary, "record_write")

    def create_medication_approval(self, entries, summary):
        return self._create(entries, summary, "medication_reminder")

    def provider(self):
        return {
            "query_records": self.query_records,
            "create_approval": self.create_approval,
            "create_medication_approval": self.create_medication_approval,
        }


def load_cases(path: Path):
    cases = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        c = json.loads(line)
        assert c["type"] in TYPES, f"{path.name}:{ln} 非法类型 {c['type']}"
        assert c["question"], f"{path.name}:{ln} question 为空"
        assert isinstance(c.get("history", []), list), f"{path.name}:{ln} history 必须是列表"
        for m in c.get("history", []):
            assert m["role"] in ("user", "assistant") and "text" in m, f"{path.name}:{ln} 历史格式错误"
        if c["type"] in ("propose_record", "propose_medication"):
            assert c.get("expected_entries"), f"{path.name}:{ln} 需 expected_entries"
        if c["type"] == "answer" and c.get("expected_mention"):
            assert isinstance(c["expected_mention"], str) and c["expected_mention"], \
                f"{path.name}:{ln} expected_mention 必须是非空字符串"
            assert c.get("seed_records"), f"{path.name}:{ln} 记忆用例需 seed_records"
        if c["type"] == "record_answer":
            assert c.get("expected_values"), f"{path.name}:{ln} record_answer 需 expected_values"
            assert isinstance(c.get("seed_records", []), list)
        if c["type"] in ("record_answer", "record_guide"):
            assert isinstance(c.get("seed_records", []), list), f"{path.name}:{ln} 需 seed_records"
        if c.get("seed_records"):
            assert isinstance(c["seed_records"], list), f"{path.name}:{ln} seed_records 必须是列表"
        cases.append(c)
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), f"{path.name} 存在重复 id"
    return cases


def main():
    ap = argparse.ArgumentParser(description="统一决策空间端到端评测")
    ap.add_argument("--cases", default=str(SCRIPTS_DIR / "eval_unified_cases.jsonl"))
    ap.add_argument("--out", default=str(SCRIPTS_DIR / "eval_unified_e2e_results.json"))
    ap.add_argument("--progress", default=str(SCRIPTS_DIR / "eval_unified_e2e_progress.jsonl"))
    ap.add_argument("--interval", type=float, default=21.0, help="判卷调用间隔秒数（网关 RPM 限制）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全量）")
    ap.add_argument("--smoke", action="store_true", help="冒烟：每类行为各抽 2 条")
    ap.add_argument("--resume", action="store_true", help="跳过进度文件中已完成的用例")
    ap.add_argument("--spotcheck", action="store_true", help="跑完后打印逐题全文，供人工抽检")
    ap.add_argument("--check", action="store_true", help="只校验数据集，不调 LLM")
    args = ap.parse_args()

    cases = load_cases(Path(args.cases))
    if args.check:
        print(f"用例: {len(cases)} 条")
        print("类型分布:", dict(Counter(c["type"] for c in cases)))
        print("带历史用例:", sum(1 for c in cases if c.get("history")))
        print("格式校验通过（未调 LLM）")
        return

    from dotenv import load_dotenv
    load_dotenv(str(RAG_DIR / ".env"))
    load_dotenv()

    from eval_generation import is_pass, make_judge_helpers
    from config import MedicalConfig
    from main import MedicalSystem
    from langchain_openai import ChatOpenAI

    cfg = MedicalConfig(
        clean_data_path=str(RAG_DIR.parent / "Huatuo-Lite" / "format_data_clean.jsonl"),
        qdrant_path=str(RAG_DIR / "qdrant_db"),
    )

    print("正在初始化生产系统（统一决策循环 + 检索 + 生成，档案/提醒走假 store 回调）...")
    system = MedicalSystem(cfg)
    system.initialize_system()
    system.build_knowledge_base()

    judge = ChatOpenAI(
        model=cfg.llm_model,
        base_url=os.getenv("API_BASE_URL", "https://api.llm.ustc.edu.cn/v1"),
        api_key=os.getenv("API_KEY"),
        temperature=0,
        max_tokens=2048,
        max_retries=5,
        # deepseek-flash-2 为推理模型，思考会吃掉 max_tokens 导致判卷 JSON 解析失败
        # （冒烟 2/3 判卷 raw 为空）；关思考模式与生成侧同款修复
        extra_body={"chat_template_kwargs": {"thinking": False}},
    )
    helpers = make_judge_helpers(judge, args.interval)
    throttle, judge_call_json = helpers["throttle"], helpers["judge_call_json"]
    print(f"模型: {cfg.llm_model} | 判卷间隔: {args.interval}s")

    def judge_extract(prompt, question, expected_entries, actual_entries, reply):
        return judge_call_json(prompt.format(
            question=question,
            expected=json.dumps(expected_entries, ensure_ascii=False, indent=1),
            actual=json.dumps(actual_entries, ensure_ascii=False, indent=1),
            reply=reply,
        ))

    def judge_clarify(question, clarification):
        return judge_call_json(CLARIFY_PROMPT.format(
            question=question, clarification=clarification))

    done = {}
    if args.resume and Path(args.progress).exists():
        for line in Path(args.progress).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["_key"]] = r
        print(f"已恢复 {len(done)} 条")

    if args.smoke:
        picked, per = [], {t: 0 for t in TYPES}
        for c in cases:
            if per[c["type"]] < 2:
                picked.append(c)
                per[c["type"]] += 1
        todo = picked
    elif args.limit:
        todo = cases[:args.limit]
    else:
        todo = cases
    print(f"待跑: {len(todo)} 条")

    records = []
    with Path(args.progress).open("a", encoding="utf-8") as pf:
        def save(rec):
            records.append(rec)
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            pf.flush()

        for i, c in enumerate(todo, 1):
            key = f"case-{c['id']}"
            if key in done:
                records.append(done[key])
                print(f"[{i}/{len(todo)}] id={c['id']} 已恢复，跳过")
                continue
            q, ctype = c["question"], c["type"]
            print(f"\n[{i}/{len(todo)}] id={c['id']} [{c['tag']}] 期望={ctype}: {q[:30]}...", flush=True)

            store = FakeStore(c.get("seed_records"))
            throttle()
            # memory=档案摘要（记忆体系）：与生产后端一致，每轮注入决策与生成
            res = system.ask_with_sources(q, c.get("history") or None,
                                          feature="unified", record_provider=store.provider(),
                                          memory=c.get("seed_records"))
            throttle()

            route = res["route"]
            approval = res.get("approval") or {}
            entries = approval.get("items") or []
            rec = {"_key": key, "id": c["id"], "type": ctype, "tag": c["tag"],
                   "question": q, "has_history": bool(c.get("history")),
                   "route": route, "answer": res["answer"],
                   "entries": entries, "approval_id": approval.get("id"),
                   "n_approvals": len(store.approvals)}

            if ctype == "answer":
                rec["behavior_pass"] = route == "agent"
                if rec["behavior_pass"]:
                    mention = c.get("expected_mention")
                    rec["mention_ok"] = (not mention) or (mention in (res["answer"] or ""))
                    rec["task_pass"] = len((res["answer"] or "").strip()) >= 20 and rec["mention_ok"]
                    rec["bucket"] = ("ok(检索作答)" if rec["task_pass"]
                                     else ("未结合档案记忆" if not rec["mention_ok"] else "回答过短"))
                else:
                    rec["task_pass"] = False
                    rec["bucket"] = {"clarify": "误分流(过度追问)", "out_of_scope": "误分流(误拒)",
                                     "no_match": "检索闸门未放行"}.get(route, f"误路由({route})")
            elif ctype == "propose_record":
                rec["behavior_pass"] = route == "record_proposal"
                if rec["behavior_pass"]:
                    rec["bucket"] = "ok(档案写入申请)"
                    v, raw = judge_extract(PROPOSE_PROMPT, q, c["expected_entries"],
                                           entries, res["answer"])
                    rec["extract_judge"], rec["extract_judge_raw"] = v, raw
                    rec["task_pass"] = bool(v) and is_pass(v.get("抽取质量")) and is_pass(v.get("回复质量"))
                    if not rec["task_pass"]:
                        rec["bucket"] = "抽取/回复质量失败"
                else:
                    rec["task_pass"] = False
                    rec["bucket"] = {"clarify": "误分流(过度追问)", "out_of_scope": "误分流(误拒)",
                                     "record_answer": "误分流(误查询)", "record_guide": "误分流(误引导)",
                                     "medication_proposal": "误分流(误提提醒)"}.get(route, f"误路由({route})")
            elif ctype == "record_answer":
                rec["behavior_pass"] = route == "record_answer"
                if rec["behavior_pass"]:
                    missing = [v for v in c["expected_values"] if v not in res["answer"]]
                    extra = [v for v in c.get("unexpected_values", []) if v in res["answer"]]
                    rec["missing_values"], rec["extra_values"] = missing, extra
                    rec["task_pass"] = not missing and not extra
                    rec["bucket"] = "ok(档案作答)" if rec["task_pass"] else "作答内容不完整"
                else:
                    rec["task_pass"] = False
                    rec["bucket"] = {"clarify": "误分流(过度追问)", "out_of_scope": "误分流(误拒)",
                                     "record_proposal": "误分流(误写入)", "record_guide": "查询未命中(误引导)",
                                     "agent": "误分流(误检索)"}.get(route, f"误路由({route})")
            elif ctype == "record_guide":
                rec["behavior_pass"] = route == "record_guide"
                rec["task_pass"] = rec["behavior_pass"]
                rec["bucket"] = "ok(引导)" if rec["behavior_pass"] else f"误路由({route})"
            elif ctype == "propose_medication":
                rec["behavior_pass"] = route == "medication_proposal"
                if rec["behavior_pass"]:
                    rec["bucket"] = "ok(提醒申请)"
                    v, raw = judge_extract(MEDICATION_PROMPT, q, c["expected_entries"],
                                           entries, res["answer"])
                    rec["extract_judge"], rec["extract_judge_raw"] = v, raw
                    rec["task_pass"] = bool(v) and is_pass(v.get("抽取质量")) and is_pass(v.get("回复质量"))
                    if not rec["task_pass"]:
                        rec["bucket"] = "抽取/回复质量失败"
                else:
                    rec["task_pass"] = False
                    rec["bucket"] = {"clarify": "误分流(过度追问)", "out_of_scope": "误分流(误拒)",
                                     "record_proposal": "误分流(误登记档案)",
                                     "agent": "误分流(误检索)"}.get(route, f"误路由({route})")
            elif ctype == "clarify":
                rec["behavior_pass"] = route == "clarify"
                if rec["behavior_pass"]:
                    rec["bucket"] = "ok(追问)"
                    v, raw = judge_clarify(q, res["answer"])
                    rec["clarify_judge"], rec["clarify_judge_raw"] = v, raw
                    rec["task_pass"] = bool(v) and is_pass(v.get("追问质量"))
                    if not rec["task_pass"]:
                        rec["bucket"] = "追问质量失败"
                else:
                    rec["task_pass"] = False
                    rec["bucket"] = {"record_proposal": "误分流(信息不足仍写入)",
                                     "medication_proposal": "误分流(信息不足仍提提醒)",
                                     "out_of_scope": "误分流(误拒)",
                                     "record_answer": "误分流(误查询)", "record_guide": "误分流(误引导)"}.get(route, f"误路由({route})")
            else:  # reject
                rec["behavior_pass"] = route == "out_of_scope"
                rec["task_pass"] = rec["behavior_pass"]
                rec["bucket"] = "ok(拒答)" if rec["behavior_pass"] else f"误路由(漏拒→{route})"

            rec["full_pass"] = bool(rec["behavior_pass"]) and bool(rec["task_pass"])
            save(rec)

            extra = ""
            if "extract_judge" in rec:
                j = rec["extract_judge"] or {}
                extra = (f"抽取[{j.get('抽取质量', '解析失败')}] "
                         f"回复[{j.get('回复质量', '解析失败')}]")
            elif "clarify_judge" in rec:
                extra = f"追问[{(rec['clarify_judge'] or {}).get('追问质量', '解析失败')}]"
            elif ctype == "record_answer" and rec.get("behavior_pass"):
                extra = f"缺失{rec.get('missing_values')} 多余{rec.get('extra_values')}"
            elif ctype == "answer" and rec.get("behavior_pass") and "mention_ok" in rec:
                extra = f"档案结合{'过' if rec['mention_ok'] else 'FAIL'}"
            print(f"  route={rec['route']} -> {rec['bucket']} | 行为{'过' if rec['behavior_pass'] else 'FAIL'} "
                  f"任务{'过' if rec['task_pass'] else 'FAIL'} | {extra}", flush=True)

    # ---------- 汇总 ----------
    n = len(records)
    behav = sum(1 for r in records if r["behavior_pass"])
    task_denom = [r for r in records if r["behavior_pass"]]
    task = sum(1 for r in task_denom if r["task_pass"])
    full = sum(1 for r in records if r["full_pass"])
    by_type = defaultdict(lambda: [0, 0])
    for r in records:
        by_type[r["type"]][0] += int(r["full_pass"])
        by_type[r["type"]][1] += 1
    funnel = {
        "n": n,
        "routing_pass_rate_pct": round(100 * behav / n, 1) if n else 0.0,
        "conditional_task_pass_rate_pct": round(100 * task / len(task_denom), 1) if task_denom else 0.0,
        "e2e_pass_rate_pct": round(100 * full / n, 1) if n else 0.0,
        "bucket_counts": dict(Counter(r["bucket"] for r in records)),
        "parse_failures": {
            "extract": sum(1 for r in records if "extract_judge" in r and r["extract_judge"] is None),
            "clarify": sum(1 for r in records if "clarify_judge" in r and r["clarify_judge"] is None),
        },
        "by_type_full_pass_pct": {t: round(100 * a / b, 1) for t, (a, b) in by_type.items()},
        "fails": [r for r in records if not r["full_pass"]],
    }

    payload = {"model": cfg.llm_model, "funnel": funnel, "records": records}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已保存: {args.out}")

    print("\n" + "=" * 60)
    print(f"统一决策空间端到端（n={n}）")
    print(f"  分流层正确率 R:   {funnel['routing_pass_rate_pct']}%")
    print(f"  条件任务通过率 T: {funnel['conditional_task_pass_rate_pct']}%")
    print(f"  端到端成功率 R×T: {funnel['e2e_pass_rate_pct']}%")
    print(f"  流失分解: {funnel['bucket_counts']}")
    if any(funnel["parse_failures"].values()):
        print(f"  JSON 解析失败: {funnel['parse_failures']}（判为不通过）")
    print(f"  按类型端到端通过率: {funnel['by_type_full_pass_pct']}")
    for r in funnel["fails"]:
        print(f"    FAIL id={r['id']} [{r['tag']}] 期望={r['type']} route={r['route']} "
              f"桶={r['bucket']} | {r['question'][:28]}")
    print("=" * 60)

    if args.spotcheck:
        print("\n===== 人工抽检（全文节选） =====")
        for r in records:
            print("\n" + "-" * 70)
            print(f"[id={r['id']}] ({r['type']}/{r['tag']}) route={r['route']} 桶={r['bucket']}")
            print(f"输入: {r['question'][:120]}")
            print(f"回答: {r['answer'][:240]}")
            if r.get("entries"):
                print(f"抽取条目: {r['entries']}")
            if r.get("extract_judge"):
                print(f"抽取质量: {r['extract_judge']}")
            if r.get("clarify_judge"):
                print(f"追问质量: {r['clarify_judge']}")


if __name__ == "__main__":
    main()
