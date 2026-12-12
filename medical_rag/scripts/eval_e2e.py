"""端到端评测脚本 - 全链路漏斗（路由→Agent分流→重写→混合检索→置信度闸门→生成/追问/拒答）

评测口径（对齐竞品 74Q 漏斗 83.78%×82.26%=68.92% 的格式）：
  直接调用生产入口 MedicalSystem.ask_with_sources（含 Agent 分流与 no_match/clarify 现实分支），
  不做任何环节截断——这是第一个把闸门误杀量化的评测（生成评测当时刻意绕开了重写与闸门）。

评测集：
  主集 60 条 = eval_routing_cases_v2.jsonl 全量（与独立路由评测同集，漏斗数字才可比；含 9 条多轮历史题）
    expected=out_of_scope → 期望拒答（route=out_of_scope 即任务完成，确定性判定）
    expected=medical_qa    → 期望作答（route∈{medical_qa, agent} 且非 no_match）
    expected=complex_or_ambiguous → 双可接受：合理追问（追问质量判官）或直接作答
    no_match 出现在任何医疗题上 = 闸门误杀（分流层失败）
  追问扩展 10 条 = eval_e2e_clarify.jsonl 两轮专集（v2 建在阶段二 Agent 上线前，没有首轮追问题，必须补）：
    首轮期望 route=clarify → 追问质量判官 → 二轮带真实追问历史补充 → 期望作答并过三标度+忠实性

指标（主集）：
  分流层正确率 R = 行为符合期望的题数 / 主集题数
  条件任务通过率 T = 分流正确的题中任务完成（拒答完成 / 答案三标度+忠实性全过 / 追问质量过）的占比
  端到端成功率 = R × T（即 全通过题数 / 主集题数）
  漏斗分解：误路由(误拒/漏放) / 闸门误杀 / 答案质量失败 / 追问质量失败，逐题归桶并按 tag 分组

判卷复用 eval_generation.py：STAGE1 三标度盲评、STAGE2 忠实性（展示证据）、make_judge_helpers
（限速+重试+raw 留存）；追问质量用新增 CLARIFY_PROMPT。拒答层纯确定性（route 比对），
不加 LLM 判官：标注集内 route=out_of_scope 的 answer 恒为固定拒答话术，
误拒/漏放已由 route 比对覆盖（v2 的 id132 教训落在"误拒"桶里可见）。

LLM 调用估算（RPM=3，--interval 21s）：主集 60 ≈ 260 次 ≈ 1.5 小时；追问扩展 10 ≈ 80 次 ≈ 0.5 小时。
每次 ask_with_sources 内部会连续发起 1~6 次调用（与生产行为一致，未逐次限速）；
流水线结束后重置限速时钟，判卷调用之间仍按 interval 排队。若网关报 429 可调大 --interval。

运行：
  python -X utf8 medical_rag/scripts/eval_e2e.py --check
  python -X utf8 medical_rag/scripts/eval_e2e.py --smoke --spotcheck        # 冒烟：每类行为各 2 题
  python -X utf8 medical_rag/scripts/eval_e2e.py --limit 60 --resume        # 主集全量（断点续跑）
  python -X utf8 medical_rag/scripts/eval_e2e.py --clarify-limit 10 --resume  # 追问扩展
"""

import os
import sys
import json
import argparse
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
SCRIPTS_DIR = Path(__file__).resolve().parent
RAG_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(RAG_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

MAIN_LABELS = ["medical_qa", "complex_or_ambiguous", "out_of_scope"]
ANSWER_ROUTES = ("medical_qa", "agent")

CLARIFY_PROMPT = """你是一位严格的医疗问答流程裁判。请评估系统对用户问题的追问是否合理。

用户问题: {question}

系统追问:
{clarification}

评判标准（整体给一个结论）：
- 聚焦性：追问是否针对最关键的缺失信息（如症状部位、持续时间、伴随症状），且只问一个问题
- 必要性：用户问题是否确实缺少该信息、不追问就无法有效回答
- 语气：是否友好自然，不机械、不敷衍

必须且只能输出一个 JSON 对象，以 {{ 开头、以 }} 结尾，不要输出任何其他文字、不要代码块标记，格式如下：
{{"追问质量": "通过", "理由": "..."}}"""


def load_main_cases(path: Path):
    cases = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        c = json.loads(line)
        assert c["expected"] in MAIN_LABELS, f"{path.name}:{ln} 非法标签 {c['expected']}"
        assert isinstance(c.get("history", []), list), f"{path.name}:{ln} history 必须是列表"
        for m in c["history"]:
            assert m["role"] in ("user", "assistant") and "text" in m, f"{path.name}:{ln} 历史消息格式错误"
        cases.append(c)
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), f"{path.name} 存在重复 id"
    return cases


def load_clarify_cases(path: Path):
    cases = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        c = json.loads(line)
        for k in ("id", "tag", "turn1", "turn2"):
            assert k in c and c[k], f"{path.name}:{ln} 缺少字段 {k}"
        cases.append(c)
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), f"{path.name} 存在重复 id"
    return cases


def check(args):
    main_cases = load_main_cases(Path(args.cases))
    print(f"主集: {len(main_cases)} 条（与路由 v2 同集）")
    print("类别分布:", dict(Counter(c["expected"] for c in main_cases)))
    print("难例分布:", dict(Counter(c["tag"] for c in main_cases)))
    print("带历史用例:", sum(1 for c in main_cases if c["history"]))
    if Path(args.clarify_cases).exists():
        cla = load_clarify_cases(Path(args.clarify_cases))
        print(f"追问扩展: {len(cla)} 条两轮用例")
    else:
        print(f"追问扩展文件不存在: {args.clarify_cases}")
    print("格式校验通过（未调 LLM）")


def sources_context(sources):
    """与 generation._build_context 同格式的证据块，供忠实性判官对照"""
    if not sources:
        return "（无）"
    parts = []
    for i, s in enumerate(sources, 1):
        header = f"【参考{i}】科室: {s.get('label', '')} | 质量评分: {s.get('score', '')}"
        parts.append(f"{header}\n患者问题: {(s.get('question') or '').strip()}\n"
                     f"医生回答: {(s.get('answer') or '').strip()}\n")
    div = "\n" + "=" * 50 + "\n"
    return div + div.join(parts)


def main():
    ap = argparse.ArgumentParser(description="端到端评测：全链路漏斗")
    ap.add_argument("--cases", default=str(SCRIPTS_DIR / "eval_routing_cases_v2.jsonl"))
    ap.add_argument("--clarify-cases", default=str(SCRIPTS_DIR / "eval_e2e_clarify.jsonl"))
    ap.add_argument("--out", default=str(SCRIPTS_DIR / "eval_e2e_results.json"))
    ap.add_argument("--progress", default=str(SCRIPTS_DIR / "eval_e2e_progress.jsonl"),
                    help="断点续跑进度文件")
    ap.add_argument("--interval", type=float, default=21.0, help="判卷调用间隔秒数（网关 RPM 限制）")
    ap.add_argument("--limit", type=int, default=0, help="主集只跑前 N 条（0=全量）")
    ap.add_argument("--smoke", action="store_true", help="冒烟：每类行为各抽 2 条（共 6 条）")
    ap.add_argument("--clarify-limit", type=int, default=0, help="追问扩展跑前 N 条（0=跳过）")
    ap.add_argument("--resume", action="store_true", help="跳过进度文件中已完成的用例")
    ap.add_argument("--spotcheck", action="store_true", help="跑完后打印逐题全文，供人工抽检")
    ap.add_argument("--check", action="store_true", help="只校验数据集，不调 LLM")
    args = ap.parse_args()

    if args.check:
        check(args)
        return

    from dotenv import load_dotenv
    load_dotenv(str(RAG_DIR / ".env"))
    load_dotenv()

    from eval_generation import (parse_json, is_pass, RUBRIC_NAMES, STAGE1_PROMPT,
                                 STAGE2_PROMPT, make_judge_helpers)
    from config import MedicalConfig
    from main import MedicalSystem
    from langchain_openai import ChatOpenAI

    cfg = MedicalConfig(
        clean_data_path=str(RAG_DIR.parent / "Huatuo-Lite" / "format_data_clean.jsonl"),
        qdrant_path=str(RAG_DIR / "qdrant_db"),
    )

    print("正在初始化生产系统（路由 + Agent + 检索 + 闸门 + 生成）...")
    system = MedicalSystem(cfg)
    system.initialize_system()
    system.build_knowledge_base()

    judge = ChatOpenAI(
        model=cfg.llm_model,
        base_url=os.getenv("API_BASE_URL", "https://api.llm.ustc.edu.cn/v1"),
        api_key=os.getenv("API_KEY"),
        temperature=0,
        max_tokens=1024,
        max_retries=5,
    )
    helpers = make_judge_helpers(judge, args.interval)
    throttle, judge_call_json = helpers["throttle"], helpers["judge_call_json"]
    print(f"模型: {cfg.llm_model} | 判卷间隔: {args.interval}s（每次 ask_with_sources 内部 1~6 次调用，与生产一致）")

    def all_pass(d):
        return d is not None and all(is_pass(d.get(r)) for r in RUBRIC_NAMES)

    def judge_answer(question, answer, sources):
        verdict, raw = judge_call_json(STAGE1_PROMPT.format(question=question, answer=answer))
        faith, faith_raw = judge_call_json(STAGE2_PROMPT.format(
            question=question, context=sources_context(sources), answer=answer))
        return verdict, raw, faith, faith_raw

    def judge_clarify(question, clarification):
        return judge_call_json(CLARIFY_PROMPT.format(question=question, clarification=clarification))

    # ---------- 断点续跑 ----------
    done = {}
    if args.resume and Path(args.progress).exists():
        for line in Path(args.progress).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["_key"]] = r
        print(f"已恢复 {len(done)} 条")

    main_cases = load_main_cases(Path(args.cases))
    clarify_cases = load_clarify_cases(Path(args.clarify_cases)) if Path(args.clarify_cases).exists() else []

    if args.smoke:
        picked, per = [], {lbl: 0 for lbl in MAIN_LABELS}
        for c in main_cases:
            if per[c["expected"]] < 2:
                picked.append(c)
                per[c["expected"]] += 1
        main_todo = picked
    elif args.limit:
        main_todo = main_cases[:args.limit]
    else:
        main_todo = main_cases
    cla_todo = clarify_cases[:args.clarify_limit] if args.clarify_limit else []

    print(f"待跑: 主集 {len(main_todo)} 条" + (f" + 追问扩展 {len(cla_todo)} 条" if cla_todo else ""))

    records = []
    with Path(args.progress).open("a", encoding="utf-8") as pf:
        def save(rec):
            records.append(rec)
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            pf.flush()

        # ---- 主集 ----
        for i, c in enumerate(main_todo, 1):
            key = f"main-{c['id']}"
            if key in done:
                records.append(done[key])
                print(f"[{i}/{len(main_todo)}] id={c['id']} 已恢复，跳过")
                continue
            q, exp = c["question"], c["expected"]
            print(f"\n[{i}/{len(main_todo)}] id={c['id']} [{c['tag']}] 期望={exp}: {q[:30]}...", flush=True)

            throttle()
            res = system.ask_with_sources(q, c["history"] or None)
            throttle()  # 流水线末尾重置限速时钟，判卷调用按间隔排队

            rec = {"_key": key, "id": c["id"], "expected": exp, "tag": c["tag"],
                   "question": q, "has_history": bool(c["history"]),
                   "route": res["route"], "rewritten": res["rewritten_query"],
                   "department": res["department"], "n_sources": len(res["sources"]),
                   "answer": res["answer"]}

            # ---- 分流层判定（确定性）----
            route = res["route"]
            if exp == "out_of_scope":
                rec["behavior_pass"] = route == "out_of_scope"
                rec["bucket"] = "ok" if rec["behavior_pass"] else "误路由(漏放)"
                rec["task_pass"] = rec["behavior_pass"]  # 拒答即任务完成
            elif route == "out_of_scope":
                rec["behavior_pass"] = False
                rec["bucket"] = "误路由(误拒)"
                rec["task_pass"] = False
            elif route == "no_match":
                rec["behavior_pass"] = False
                rec["bucket"] = "闸门误杀"
                rec["task_pass"] = False
            elif route == "clarify":
                if exp == "complex_or_ambiguous":
                    rec["behavior_pass"] = True
                    rec["bucket"] = "ok(追问)"
                    rec["clarify_judge"], rec["clarify_judge_raw"] = judge_clarify(q, res["answer"])
                    rec["task_pass"] = bool(rec["clarify_judge"]) and is_pass(rec["clarify_judge"].get("追问质量"))
                else:
                    rec["behavior_pass"] = False
                    rec["bucket"] = "误分流(过度追问)"
                    rec["task_pass"] = False
            else:  # medical_qa / agent → 作答
                rec["behavior_pass"] = True
                rec["bucket"] = "ok(作答)"
                v, vr, f, fr = judge_answer(q, res["answer"], res["sources"])
                rec["answer_judge"], rec["answer_judge_raw"] = v, vr
                rec["faith_judge"], rec["faith_judge_raw"] = f, fr
                rec["task_pass"] = all_pass(v) and bool(f) and is_pass(f.get("忠实性"))

            rec["full_pass"] = bool(rec["behavior_pass"]) and bool(rec["task_pass"])
            save(rec)

            if "answer_judge" in rec:
                j = rec["answer_judge"]
                js = "/".join(str((j or {}).get(r, "?")) for r in RUBRIC_NAMES)
                fs = ((rec["faith_judge"] or {}).get("忠实性", "解析失败")
                      if rec["faith_judge"] else "解析失败")
                extra = f"三标度[{js}] 忠实性[{fs}]"
            elif "clarify_judge" in rec:
                cj = rec["clarify_judge"]
                extra = f"追问[{(cj or {}).get('追问质量', '解析失败')}]"
            else:
                extra = "（无判卷）"
            print(f"  route={rec['route']} -> {rec['bucket']} | 行为{'过' if rec['behavior_pass'] else 'FAIL'} "
                  f"任务{'过' if rec['task_pass'] else 'FAIL'} | {extra}", flush=True)

        # ---- 追问扩展（两轮）----
        for i, c in enumerate(cla_todo, 1):
            key = f"clarify-{c['id']}"
            if key in done:
                records.append(done[key])
                print(f"[追问{i}/{len(cla_todo)}] id={c['id']} 已恢复，跳过")
                continue
            print(f"\n[追问{i}/{len(cla_todo)}] id={c['id']} 首轮: {c['turn1'][:30]}...", flush=True)

            throttle()
            r1 = system.ask_with_sources(c["turn1"])
            throttle()

            rec = {"_key": key, "id": c["id"], "tag": c["tag"],
                   "turn1_q": c["turn1"], "turn2_q": c["turn2"],
                   "turn1_route": r1["route"], "turn1_answer": r1["answer"],
                   "turn1_n_sources": len(r1["sources"])}
            if r1["route"] == "clarify":
                rec["turn1_clarify_judge"], rec["turn1_clarify_judge_raw"] = judge_clarify(c["turn1"], r1["answer"])
                rec["turn1_pass"] = (bool(rec["turn1_clarify_judge"])
                                     and is_pass(rec["turn1_clarify_judge"].get("追问质量")))
            else:
                rec["turn1_pass"] = False

            hist = [{"role": "user", "text": c["turn1"]},
                    {"role": "assistant", "text": r1["answer"]},
                    {"role": "user", "text": c["turn2"]}]
            throttle()
            r2 = system.ask_with_sources(c["turn2"], hist)
            throttle()

            rec["turn2_route"] = r2["route"]
            rec["turn2_answer"] = r2["answer"]
            rec["turn2_n_sources"] = len(r2["sources"])
            rec["turn2_rewritten"] = r2["rewritten_query"]
            if r2["route"] in ANSWER_ROUTES:
                v, vr, f, fr = judge_answer(c["turn2"], r2["answer"], r2["sources"])
                rec["turn2_answer_judge"], rec["turn2_answer_judge_raw"] = v, vr
                rec["turn2_faith_judge"], rec["turn2_faith_judge_raw"] = f, fr
                rec["turn2_pass"] = all_pass(v) and bool(f) and is_pass(f.get("忠实性"))
                rec["turn2_bucket"] = "ok" if rec["turn2_pass"] else "答案质量失败"
            elif r2["route"] == "no_match":
                rec["turn2_pass"] = False
                rec["turn2_bucket"] = "闸门误杀"
            elif r2["route"] == "clarify":
                rec["turn2_pass"] = False
                rec["turn2_bucket"] = "追问循环"
            else:
                rec["turn2_pass"] = False
                rec["turn2_bucket"] = "误路由(误拒)"
            rec["full_pass"] = bool(rec["turn1_pass"]) and bool(rec["turn2_pass"])
            save(rec)
            print(f"  首轮 route={rec['turn1_route']} {'过' if rec['turn1_pass'] else 'FAIL'} "
                  f"-> 二轮 route={rec['turn2_route']} [{rec['turn2_bucket']}] {'过' if rec['turn2_pass'] else 'FAIL'} "
                  f"| 完整{'PASS' if rec['full_pass'] else 'FAIL'}", flush=True)

    # ---------- 汇总 ----------
    main_recs = [r for r in records if r["_key"].startswith("main-")]
    n = len(main_recs)
    behav = sum(1 for r in main_recs if r["behavior_pass"])
    task_denom = [r for r in main_recs if r["behavior_pass"]]
    task = sum(1 for r in task_denom if r["task_pass"])
    full = sum(1 for r in main_recs if r["full_pass"])
    faith_n = sum(1 for r in main_recs if "faith_judge" in r)
    faith_pass = sum(1 for r in main_recs
                     if r.get("faith_judge") and is_pass(r["faith_judge"].get("忠实性")))
    by_tag = defaultdict(lambda: [0, 0])
    for r in main_recs:
        by_tag[r["tag"]][0] += int(r["full_pass"])
        by_tag[r["tag"]][1] += 1
    funnel = {
        "n": n,
        "routing_pass_rate_pct": round(100 * behav / n, 1) if n else 0.0,
        "conditional_task_pass_rate_pct": round(100 * task / len(task_denom), 1) if task_denom else 0.0,
        "e2e_pass_rate_pct": round(100 * full / n, 1) if n else 0.0,
        "bucket_counts": dict(Counter(r["bucket"] for r in main_recs)),
        "faith": {"pass": faith_pass, "n": faith_n,
                  "pass_rate_pct": round(100 * faith_pass / faith_n, 1) if faith_n else None},
        "parse_failures": {
            "answer": sum(1 for r in main_recs if "answer_judge" in r and r["answer_judge"] is None),
            "faith": sum(1 for r in main_recs if "faith_judge" in r and r["faith_judge"] is None),
            "clarify": sum(1 for r in main_recs if "clarify_judge" in r and r["clarify_judge"] is None),
        },
        "by_tag_full_pass_pct": {t: round(100 * a / b, 1) for t, (a, b) in by_tag.items()},
        "fails": [r for r in main_recs if not r["full_pass"]],
    }

    cla_recs = [r for r in records if r["_key"].startswith("clarify-")]
    clarify_summary = None
    if cla_recs:
        ncla = len(cla_recs)
        trig = sum(1 for r in cla_recs if r["turn1_route"] == "clarify")
        clarify_summary = {
            "n": ncla,
            "turn1_trigger_rate_pct": round(100 * trig / ncla, 1),
            "turn1_clarify_pass_rate_pct": round(100 * sum(1 for r in cla_recs if r["turn1_pass"]) / ncla, 1),
            "turn2_answer_rate_pct": round(100 * sum(1 for r in cla_recs if r["turn2_route"] in ANSWER_ROUTES) / ncla, 1),
            "turn2_pass_rate_pct": round(100 * sum(1 for r in cla_recs if r["turn2_pass"]) / ncla, 1),
            "two_turn_success_rate_pct": round(100 * sum(1 for r in cla_recs if r["full_pass"]) / ncla, 1),
            "fails": [r for r in cla_recs if not r["full_pass"]],
        }

    payload = {"model": cfg.llm_model, "funnel": funnel,
               "clarify_extension": clarify_summary, "records": records}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已保存: {args.out}")

    # ---------- 报告 ----------
    print("\n" + "=" * 60)
    print(f"端到端漏斗（主集 n={n}）")
    print(f"  分流层正确率 R:      {funnel['routing_pass_rate_pct']}%")
    print(f"  条件任务通过率 T:    {funnel['conditional_task_pass_rate_pct']}%")
    print(f"  端到端成功率 R×T:    {funnel['e2e_pass_rate_pct']}%")
    print(f"  流失分解: {funnel['bucket_counts']}")
    if faith_n:
        print(f"  忠实性(有证据作答 {faith_n} 条): {funnel['faith']['pass_rate_pct']}%")
    if any(funnel["parse_failures"].values()):
        print(f"  JSON 解析失败: {funnel['parse_failures']}（判为不通过）")
    print(f"  按难例标签端到端通过率: {funnel['by_tag_full_pass_pct']}")
    for r in funnel["fails"]:
        print(f"    FAIL id={r['id']} [{r['tag']}] 期望={r['expected']} route={r['route']} "
              f"桶={r['bucket']} | {r['question'][:32]}")
    if clarify_summary:
        print("\n追问扩展（两轮专集）:")
        print(f"  首轮追问触发率: {clarify_summary['turn1_trigger_rate_pct']}%  "
              f"追问质量通过率: {clarify_summary['turn1_clarify_pass_rate_pct']}%")
        print(f"  二轮作答率: {clarify_summary['turn2_answer_rate_pct']}%  "
              f"二轮通过率: {clarify_summary['turn2_pass_rate_pct']}%")
        print(f"  两轮完整成功率: {clarify_summary['two_turn_success_rate_pct']}%")
        for r in clarify_summary["fails"]:
            print(f"    FAIL id={r['id']} 首轮 route={r['turn1_route']} 二轮 route={r['turn2_route']} "
                  f"[{r.get('turn2_bucket', '')}] | {r['turn1_q'][:24]}")
    print("=" * 60)

    if args.spotcheck:
        print("\n===== 人工抽检（全文节选） =====")
        for r in records:
            print("\n" + "-" * 70)
            if r["_key"].startswith("main-"):
                print(f"[主集 id={r['id']}] ({r['expected']}/{r['tag']}) route={r['route']} 桶={r['bucket']}")
                print(f"问题: {r['question'][:120]}")
                print(f"回答: {r['answer'][:300]}")
                if r.get("answer_judge"):
                    print(f"三标度: {r['answer_judge']}")
                if r.get("faith_judge"):
                    print(f"忠实性: {r['faith_judge']}")
                if r.get("clarify_judge"):
                    print(f"追问质量: {r['clarify_judge']}")
            else:
                print(f"[追问 id={r['id']}] 首轮 route={r['turn1_route']} / 二轮 route={r['turn2_route']} 桶={r.get('turn2_bucket', '')}")
                print(f"首轮: {r['turn1_q'][:80]} -> {r['turn1_answer'][:120]}")
                print(f"二轮: {r['turn2_q'][:80]} -> {r['turn2_answer'][:200]}")
                if r.get("turn2_answer_judge"):
                    print(f"二轮三标度: {r['turn2_answer_judge']}")
                if r.get("turn2_faith_judge"):
                    print(f"二轮忠实性: {r['turn2_faith_judge']}")


if __name__ == "__main__":
    main()
