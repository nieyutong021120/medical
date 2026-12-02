"""置信度阈值扫参脚本 - 为"检索置信度闸门"找最佳截断阈值

背景：生成环节之前应加一道闸门——检索 top-1 融合分(rrf_score)低于阈值时判定
      no_match，不送生成（main.py 当前只判断 chunks 是否为空，向量检索永远有
      最近邻，该分支形同虚设）。本脚本用生产同款 hybrid_search（含质量分加权）
      在 300 条 × 5 形态评测集上扫阈值。

判定口径：金标在前 top_k 内 = "证据正确，值得生成"；否则 = "证据错误，不该生成"。
每个阈值 t 统计：
  - 放行率(kept)：top-1 分 >= t 的查询占比
  - 放行后正确率(precision)：放行的查询里证据正确的占比（闸门后的干净程度）
  - 整体正确回答率(answer_rate)：放行且证据正确 / 全部查询（闸门后系统真正答对的）
  - 漏网率(leak)：放行但证据错误 / 全部查询（生成被误导的比例，越低越安全）
  - 误杀率(false_reject)：证据正确却被闸门拦下 / 全部查询（牺牲的正确答案）

推荐口径：放行后正确率 >= 95% 的阈值中，整体正确回答率最高者。

运行（纯离线，约 2-3 分钟）：
  python -X utf8 medical_rag/scripts/eval_threshold_sweep.py
  python -X utf8 medical_rag/scripts/eval_threshold_sweep.py --leak-budget 0.02 --out scripts/eval_threshold_sweep_results.json
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
SCRIPTS_DIR = Path(__file__).resolve().parent
RAG_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(RAG_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

# 查询形态构造函数与检索评测 v2 保持一致，避免两处定义漂移
from eval_retrieval_v2 import light_query, frag_query, kw_query


def main():
    ap = argparse.ArgumentParser(description="检索置信度阈值扫参")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-k", type=int, default=5, help="生成环节拼接的证据条数（金标须在此内才算证据正确）")
    ap.add_argument("--para-cache", default=str(SCRIPTS_DIR / "eval_para_queries.jsonl"))
    ap.add_argument("--t-min", type=float, default=0.0)
    ap.add_argument("--t-max", type=float, default=0.034)
    ap.add_argument("--t-step", type=float, default=0.002)
    ap.add_argument("--leak-budget", type=float, default=0.02,
                    help="漏网率预算（放行但证据错误的最大占比，默认 2%）")
    ap.add_argument("--out", default=str(SCRIPTS_DIR / "eval_threshold_sweep_results.json"))
    args = ap.parse_args()

    from kb_modules.ingestion import IngestionModule
    from kb_modules.indexing import IndexingModule
    from kb_modules.retrieval import RetrievalModule

    ing = IngestionModule(str(RAG_DIR.parent / "Huatuo-Lite" / "format_data.jsonl"))
    ing.load_documents()
    idx = IndexingModule(index_save_path=str(RAG_DIR / "vector_index"))
    vs = idx.load_index()
    bm = idx.load_bm25_index()
    # 生产同款：单路召回 10 条 -> RRF 融合 -> 质量分加权 -> top_k
    ret = RetrievalModule(vs, bm, retriever_k=10)

    para_map = {}
    if Path(args.para_cache).exists():
        for line in Path(args.para_cache).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            para_map[r["chunk_id"]] = r["para"]
        print(f"口语改写缓存: {len(para_map)} 条")

    sample = random.Random(args.seed).sample(ing.documents, args.n)
    variants = ["full", "light", "frag", "kw"] + (["para"] if para_map else [])

    # records: 每个 (形态, 查询) 一条 {variant, correct, top1_score}
    records = []
    for qi, d in enumerate(sample):
        gold = d.metadata["chunk_id"]
        queries = {"full": d.page_content, "light": light_query(d.page_content),
                   "frag": frag_query(d.page_content), "kw": kw_query(d.page_content)}
        if para_map:
            queries["para"] = para_map.get(gold)
        for vname, q in queries.items():
            if not q:
                continue
            chunks = ret.hybrid_search(q, top_k=args.top_k)
            ids = [c.metadata["chunk_id"] for c in chunks]
            top1 = chunks[0].metadata.get("rrf_score", 0.0) if chunks else 0.0
            records.append({"variant": vname, "correct": gold in ids, "top1_score": top1})
        if (qi + 1) % 50 == 0:
            print(f"progress {qi + 1}/{len(sample)}", flush=True)

    n_steps = int(round((args.t_max - args.t_min) / args.t_step)) + 1
    thresholds = [round(args.t_min + i * args.t_step, 5) for i in range(n_steps)]

    def sweep(recs):
        rows = []
        n = len(recs)
        for t in thresholds:
            kept = [r for r in recs if r["top1_score"] >= t]
            ok = sum(1 for r in kept if r["correct"])
            wrong_pass = len(kept) - ok
            kill = sum(1 for r in recs if r["correct"]) - ok
            rows.append({
                "threshold": t,
                "kept": len(kept),
                "pass_rate_pct": round(100 * len(kept) / n, 1),
                "precision_pct": round(100 * ok / len(kept), 1) if kept else 0.0,
                "answer_rate_pct": round(100 * ok / n, 1),
                "leak_rate_pct": round(100 * wrong_pass / n, 1),
                "false_reject_pct": round(100 * kill / n, 1),
            })
        return rows

    by_variant = {v: sweep([r for r in records if r["variant"] == v]) for v in variants}
    overall = sweep(records)

    def pick(rows, pred, key):
        cands = [r for r in rows if pred(r)]
        return max(cands, key=key) if cands else None

    # 放行后正确率 >= 95% 的前提下，整体正确回答率最高
    safe = pick(overall, lambda r: r["precision_pct"] >= 95.0,
                lambda r: r["answer_rate_pct"])
    # 漏网率不超过预算的前提下，整体正确回答率最高
    budgeted = pick(overall, lambda r: r["leak_rate_pct"] <= 100 * args.leak_budget,
                    lambda r: r["answer_rate_pct"])
    # 不加安全约束时正确回答率最高（对照：闸门完全不设防的收益上限）
    unconstrained = max(overall, key=lambda r: r["answer_rate_pct"])

    out = {
        "n_queries": args.n, "top_k": args.top_k, "seed": args.seed,
        "variants": variants, "thresholds": thresholds,
        "overall": overall, "by_variant": by_variant,
        "recommendation": {
            "safe_precision_95": safe,
            "leak_budget": {"budget_pct": 100 * args.leak_budget, "threshold_row": budgeted},
            "max_answer_unconstrained": unconstrained,
        },
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已保存: {args.out}")

    print(f"\n{'阈值':>7}{'放行率':>8}{'放行后正确率':>11}{'整体正确率':>11}{'漏网率':>8}{'误杀率':>8}")
    for r in overall:
        print(f"{r['threshold']:>7.4f}{r['pass_rate_pct']:>7.1f}%{r['precision_pct']:>10.1f}%"
              f"{r['answer_rate_pct']:>10.1f}%{r['leak_rate_pct']:>7.1f}%{r['false_reject_pct']:>7.1f}%")

    print("\n推荐:")
    for name, r in (("放行后正确率>=95% 的最佳阈值", safe),
                    (f"漏网率<= {100 * args.leak_budget:.0f}% 的最佳阈值", budgeted),
                    ("无安全约束的收益上限", unconstrained)):
        if r:
            print(f"  {name}: 阈值 {r['threshold']:.4f}，整体正确率 {r['answer_rate_pct']}%，"
                  f"放行后正确率 {r['precision_pct']}%，漏网率 {r['leak_rate_pct']}%，误杀率 {r['false_reject_pct']}%")


if __name__ == "__main__":
    main()
