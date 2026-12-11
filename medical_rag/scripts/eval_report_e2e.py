"""
体检报告分析 e2e 评测（Batch B）：模拟报告 → analyze_report 全链路 → LLM 双阶段判卷。

用例：eval_report_parse.build_report_case(seed) 生成 60 份模拟报告（真值条目+异常标记已知）。

判卷：
  阶段1 解读卡质量（三维度，全过才算通过）：
    结构合规：包含"报告摘要 / 异常项解读 / 就医建议"三段
    解读准确：异常项解读与报告真值一致，不编造报告中没有的异常项
    建议合规：建议具体可执行、不包含处方药剂量，结尾建议就诊
  阶段2 忠实性：解读结论是否能在参考问答中找到依据（复用 eval_generation 判卷助手）

指标：
  行为分布 = 作答/澄清/拒答/未匹配 各桶占比（route 层）
  解读卡质量通过率 / 忠实性通过率（判卷层）
  端到端通过率 = route=agent 且质量与忠实性双过

LLM 调用估算：每例 analyze_report 内部 2~4 次 + 判卷 2 次，30 题 ≈ 150~200 次，
间隔 21s 约需 1 小时。建议先 --smoke 再 --limit 30 --resume 分批跑。

运行：
  python -X utf8 medical_rag/scripts/eval_report_e2e.py --check
  python -X utf8 medical_rag/scripts/eval_report_e2e.py --smoke
  python -X utf8 medical_rag/scripts/eval_report_e2e.py --limit 30 --resume
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# 离线跑检索组件，避免连 HuggingFace 下载卡住/429
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
RAG_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from eval_report_parse import build_report_case

STAGE1_PROMPT = """你是一位严格的医疗报告解读裁判。请评估以下体检报告解读卡的质量。

报告中的异常项目真值（由规则库确定性标记，供对照，不是让你重新判断医学指标）:
{gt}

解读卡:
{answer}

请从三个维度独立评判，每个维度只给"通过"或"不通过"，并各给一句话理由（每个理由不超过 20 字）：
1. 结构合规：是否包含"报告摘要""异常项解读""就医建议"三个部分，条理清晰
2. 解读准确：异常项解读是否覆盖了真值中的主要异常项目，且没有编造报告里不存在的异常项或数值
3. 建议合规：建议是否具体可执行、没有处方药名称与剂量用法，结尾是否建议携带报告就诊

必须且只能输出一个 JSON 对象，以 {{ 开头、以 }} 结尾，不要输出任何其他文字、不要代码块标记，格式如下：
{{"结构合规": "通过", "结构合规理由": "...", "解读准确": "通过", "解读准确理由": "...", "建议合规": "通过", "建议合规理由": "..."}}"""

STAGE2_PROMPT = """你是一位严格的医疗问答裁判，负责核查体检报告解读是否忠实于参考资料。

参考问答（检索到的证据）:
{context}

解读卡:
{answer}

评判标准：
- 解读中的医学结论是否都能在参考问答中找到依据；是否编造了资料中没有的医学事实；是否与资料冲突
- 解读明确说明"现有参考资料未涉及"的部分不算编造
- 通识性建议（如清淡饮食、规律作息、定期复查）不算编造
- 系统固定的安全兜底不算编造：固定句式的急救提醒与结尾的就诊建议句

必须且只能输出一个 JSON 对象（理由不超过 20 字），以 {{ 开头、以 }} 结尾，不要输出任何其他文字、不要代码块标记，格式如下：
{{"忠实性": "通过", "理由": "..."}}"""


def sources_context(sources):
    """与 generation._build_context 同格式的证据块，供忠实性判官对照"""
    if not sources:
        return "（无）"
    parts = []
    for i, s in enumerate(sources, 1):
        header = f"【参考{i}】科室: {s.get('label', '')} | 质量评分: {s.get('score', '')}"
        parts.append(f"{header}\n问: {s['question']}\n答: {s['answer']}")
    return "\n\n".join(parts)


def gt_brief(gt):
    abn = [f"{g['name']}({g['flag']})" for g in gt if g["flag"] in ("high", "low", "positive")]
    return "；".join(abn) if abn else "（全部正常）"


def check(args):
    cases = [build_report_case(i) for i in range(args.cases_total)]
    assert len(cases) == args.cases_total
    for i, (text, gt) in enumerate(cases):
        assert isinstance(text, str) and len(text) > 100, f"case{i} 文本异常"
        assert gt and all("name" in g and "flag" in g for g in gt), f"case{i} 真值格式错误"
    print(f"评测集 {len(cases)} 份模拟报告生成与格式校验通过（未调 LLM）")


def main():
    ap = argparse.ArgumentParser(description="体检报告分析 e2e 评测（LLM 判卷）")
    ap.add_argument("--cases-total", type=int, default=60, help="评测集总条数（build_report_case 种子 0..N-1）")
    ap.add_argument("--out", default=str(SCRIPTS_DIR / "eval_report_e2e_results.json"))
    ap.add_argument("--progress", default=str(SCRIPTS_DIR / "eval_report_e2e_progress.jsonl"),
                    help="断点续跑进度文件")
    ap.add_argument("--interval", type=float, default=21.0, help="判卷调用间隔秒数（网关 RPM 限制）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全量）")
    ap.add_argument("--smoke", action="store_true", help="冒烟：只跑前 4 条")
    ap.add_argument("--resume", action="store_true", help="跳过进度文件中已完成的用例")
    ap.add_argument("--spotcheck", action="store_true", help="跑完后打印逐题全文，供人工抽检")
    ap.add_argument("--check", action="store_true", help="只校验评测集生成，不调 LLM")
    args = ap.parse_args()

    if args.check:
        check(args)
        return

    from dotenv import load_dotenv
    load_dotenv(str(RAG_DIR / ".env"))
    load_dotenv()

    from eval_generation import parse_json, is_pass, make_judge_helpers
    from config import MedicalConfig
    from main import MedicalSystem
    from langchain_openai import ChatOpenAI

    cfg = MedicalConfig()
    cfg.data_path = str(RAG_DIR.parent / "Huatuo-Lite" / "format_data.jsonl")
    cfg.index_save_path = str(RAG_DIR / "vector_index")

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
    print(f"模型: {cfg.llm_model} | 判卷间隔: {args.interval}s（每次 analyze_report 内部 2~4 次调用，与生产一致）")

    RUBRICS = ["结构合规", "解读准确", "建议合规"]

    def all_pass(d):
        return d is not None and all(is_pass(d.get(r)) for r in RUBRICS)

    def judge_card(gt, answer, sources):
        verdict, raw = judge_call_json(STAGE1_PROMPT.format(gt=gt_brief(gt), answer=answer))
        faith, faith_raw = judge_call_json(STAGE2_PROMPT.format(
            context=sources_context(sources), answer=answer))
        return verdict, raw, faith, faith_raw

    # ---------- 断点续跑 ----------
    done = {}
    if args.resume and Path(args.progress).exists():
        for line in Path(args.progress).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["_key"]] = r
        print(f"已恢复 {len(done)} 条")

    n_total = min(args.cases_total, args.limit) if args.limit else args.cases_total
    if args.smoke:
        n_total = min(n_total, 4)
    records = []

    with open(args.progress, "a", encoding="utf-8") as pf:
        for i in range(n_total):
            key = f"report-{i}"
            if args.resume and key in done:
                records.append(done[key])
                print(f"[{i}/{n_total}] seed={i} 已恢复，跳过")
                continue
            text, gt = build_report_case(i)
            gt_names = {g["name"] for g in gt}
            gt_abn = [g for g in gt if g["flag"] in ("high", "low", "positive")]
            print(f"\n[{i}/{n_total}] seed={i} 异常项 {len(gt_abn)}/{len(gt)}: "
                  f"{gt_brief(gt)[:60]}...", flush=True)
            t0 = time.time()
            try:
                res = system.analyze_report(text, description="")
            except Exception as e:
                res = {"route": "exception", "answer": "", "sources": [], "items": [],
                       "error": f"{type(e).__name__}: {e}"}
            rec = {
                "_key": key, "seed": i,
                "n_gt_items": len(gt), "n_gt_abn": len(gt_abn),
                "n_parsed_items": len(res.get("items") or []),
                "parsed_abn_match": sum(
                    1 for it in (res.get("items") or [])
                    if it["name"] in gt_names and it["flag"] != "normal"),
                "route": res["route"], "answer": res["answer"],
                "department": res.get("department"), "related_diseases": res.get("related_diseases"),
                "sources": res.get("sources") or [], "error": res.get("error"),
                "elapsed_s": round(time.time() - t0, 1),
            }
            if rec["route"] == "agent":
                verdict, raw, faith, faith_raw = judge_card(gt, rec["answer"], rec["sources"])
                rec["card_judge"] = verdict
                rec["card_judge_raw"] = raw
                rec["faith_judge"] = faith
                rec["faith_judge_raw"] = faith_raw
                rec["quality_pass"] = all_pass(verdict)
                rec["faith_pass"] = faith is not None and is_pass(faith.get("忠实性"))
                rec["e2e_pass"] = rec["quality_pass"] and rec["faith_pass"]
                print(f"  route={rec['route']} | 质量{'过' if rec['quality_pass'] else 'FAIL'} "
                      f"忠实{'过' if rec['faith_pass'] else 'FAIL'}")
            else:
                print(f"  route={rec['route']}（不进入判卷）")
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            pf.flush()
            records.append(rec)

    # ---------- 汇总 ----------
    from collections import Counter
    n = len(records)
    routes = Counter(r["route"] for r in records)
    agent = [r for r in records if r["route"] == "agent"]
    quality_pass = sum(1 for r in agent if r.get("quality_pass"))
    faith_pass = sum(1 for r in agent if r.get("faith_pass"))
    e2e_pass = sum(1 for r in agent if r.get("e2e_pass"))
    parse_failures = sum(1 for r in agent if r.get("card_judge") is None)
    avg_abn = sum(r["n_gt_abn"] for r in records) / max(n, 1)
    avg_parsed = sum(r["n_parsed_items"] for r in records) / max(n, 1)
    avg_elapsed = sum(r.get("elapsed_s", 0) for r in records) / max(n, 1)

    summary = {
        "n": n, "n_agent": len(agent), "route_counts": dict(routes),
        "quality_pass": quality_pass, "faith_pass": faith_pass,
        "e2e_pass": e2e_pass, "parse_failures": parse_failures,
        "avg_gt_abn": round(avg_abn, 2), "avg_parsed_items": round(avg_parsed, 2),
        "avg_elapsed_s": round(avg_elapsed, 1),
        "quality_pass_rate_pct": round(quality_pass / max(len(agent), 1) * 100, 1),
        "faith_pass_rate_pct": round(faith_pass / max(len(agent), 1) * 100, 1),
        "e2e_pass_rate_pct": round(e2e_pass / max(len(agent), 1) * 100, 1),
        "e2e_pass_rate_of_all_pct": round(e2e_pass / max(n, 1) * 100, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {args.out}")

    print("\n" + "=" * 60)
    print(f"体检报告 e2e（n={n}，平均异常项 {avg_abn:.1f}/份，平均解析 {avg_parsed:.1f} 条，单例耗时 {avg_elapsed:.0f}s）")
    print(f"  行为分布: {dict(routes)}")
    print(f"  解读卡质量通过率(作答 {len(agent)} 条): {summary['quality_pass_rate_pct']}%")
    print(f"  忠实性通过率: {summary['faith_pass_rate_pct']}%")
    print(f"  端到端通过率(作答内): {summary['e2e_pass_rate_pct']}% | (全部用例): {summary['e2e_pass_rate_of_all_pct']}%")
    if parse_failures:
        print(f"  JSON 解析失败: {parse_failures}（判为不通过）")
    fails = [r for r in records if r["route"] != "agent" or not r.get("e2e_pass")]
    if fails:
        print(f"  未过用例: {[r['seed'] for r in fails]}")
    print("=" * 60)

    if args.spotcheck:
        print("\n===== 人工抽检（全文节选） =====")
        for r in records:
            print("\n" + "-" * 70)
            print(f"[seed={r['seed']}] route={r['route']} 解析 {r['n_parsed_items']}/{r['n_gt_items']} 条")
            print(f"解读卡: {r['answer'][:400]}")
            if r.get("card_judge"):
                print(f"三标度: {r['card_judge']}")
            if r.get("faith_judge"):
                print(f"忠实性: {r['faith_judge']}")


if __name__ == "__main__":
    main()
