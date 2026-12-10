"""置信度阈值扫参脚本 v2 - 双信号版（rrf 共识分 + 向量绝对相似度）

背景：闸门原信号 top-1 rrf_score（两路共识）对高频话题失效——"感冒 治疗 方法"
      的向量/BM25 top-10 零交集，共识分 0.0169 把好检索误杀为 no_match。
      诊断确认检索本身正确（融合 top-5 全是感冒相关），问题出在信号，故新增
      向量最近邻 L2 距离（绝对相似度，越小越可靠）作为备选闸门信号，双信号扫参。

判定口径：金标在前 top_k 内 = "证据正确，值得生成"；否则 = "证据错误，不该生成"。
每个阈值 t 统计：
  - 放行率(kept)：通过的查询占比（rrf: 分 >= t；dist: 距离 <= t）
  - 放行后正确率(precision)：放行的查询里证据正确的占比（闸门后的干净程度）
  - 整体正确回答率(answer_rate)：放行且证据正确 / 全部查询
  - 漏网率(leak)：放行但证据错误 / 全部查询（生成被误导的比例，越低越安全）
  - 误杀率(false_reject)：证据正确却被闸门拦下 / 全部查询

推荐口径：放行后正确率 >= 95% 的阈值中，整体正确回答率最高者。

运行（纯离线，约 2-3 分钟）：
  python -X utf8 medical_rag/scripts/eval_threshold_sweep.py
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path
from statistics import median

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
SCRIPTS_DIR = Path(__file__).resolve().parent
RAG_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(RAG_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

# 查询形态构造函数与检索评测 v2 保持一致，避免两处定义漂移
from eval_retrieval_v2 import light_query, frag_query, kw_query


def main():
    ap = argparse.ArgumentParser(description="检索置信度阈值扫参（双信号）")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-k", type=int, default=5, help="生成环节拼接的证据条数（金标须在此内才算证据正确）")
    ap.add_argument("--para-cache", default=str(SCRIPTS_DIR / "eval_para_queries.jsonl"))
    ap.add_argument("--rrf-min", type=float, default=0.0)
    ap.add_argument("--rrf-max", type=float, default=0.034)
    ap.add_argument("--rrf-step", type=float, default=0.002)
    ap.add_argument("--dist-min", type=float, default=0.40)
    ap.add_argument("--dist-max", type=float, default=1.50)
    ap.add_argument("--dist-step", type=float, default=0.05)
    ap.add_argument("--leak-budget", type=float, default=0.02,
                    help="漏网率预算（放行但证据错误的最大占比，默认 2%）")
    ap.add_argument("--out", default=str(SCRIPTS_DIR / "eval_threshold_sweep_v2_results.json"))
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

    # records: 每个 (形态, 查询) 一条 {variant, correct, top1_rrf, top1_dist}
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
            records.append({
                "variant": vname, "gold": gold, "q": q,
                "correct": gold in ids,
                "top1_rrf": chunks[0].metadata.get("rrf_score", 0.0) if chunks else 0.0,
                "top1_dist": chunks[0].metadata.get("vector_top1_dist") if chunks else None,
            })
        if (qi + 1) % 50 == 0:
            print(f"progress {qi + 1}/{len(sample)}", flush=True)

    def mk_thresholds(t_min, t_max, t_step):
        n_steps = int(round((t_max - t_min) / t_step)) + 1
        return [round(t_min + i * t_step, 5) for i in range(n_steps)]

    rrf_thresholds = mk_thresholds(args.rrf_min, args.rrf_max, args.rrf_step)
    dist_thresholds = mk_thresholds(args.dist_min, args.dist_max, args.dist_step)

    def sweep(recs, thresholds, passes):
        rows = []
        n = len(recs)
        for t in thresholds:
            kept = [r for r in recs if passes(r, t)]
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

    def sweep_rrf(recs):
        return sweep(recs, rrf_thresholds, lambda r, t: r["top1_rrf"] >= t)

    def sweep_dist(recs):
        return sweep(recs, dist_thresholds,
                     lambda r, t: r["top1_dist"] is not None and r["top1_dist"] <= t)

    def pick(rows, pred, key):
        cands = [r for r in rows if pred(r)]
        return max(cands, key=key) if cands else None

    def recommend(rows):
        safe = pick(rows, lambda r: r["precision_pct"] >= 95.0,
                    lambda r: r["answer_rate_pct"])
        budgeted = pick(rows, lambda r: r["leak_rate_pct"] <= 100 * args.leak_budget,
                        lambda r: r["answer_rate_pct"])
        unconstrained = max(rows, key=lambda r: r["answer_rate_pct"])
        return {
            "safe_precision_95": safe,
            "leak_budget": {"budget_pct": 100 * args.leak_budget, "threshold_row": budgeted},
            "max_answer_unconstrained": unconstrained,
        }

    overall_rrf = sweep_rrf(records)
    by_variant_rrf = {v: sweep_rrf([r for r in records if r["variant"] == v]) for v in variants}
    overall_dist = sweep_dist(records)
    by_variant_dist = {v: sweep_dist([r for r in records if r["variant"] == v]) for v in variants}

    # ---- 双信号 OR 闸门：放行 = rrf >= t_r 或 dist <= t_d ----
    # 动机：rrf 盲区是高频话题（两路各推正确文档、共识分低），dist 盲区是关键词形态
    # （距离偏大）；两者盲区不同，OR 组合可互补。
    rrf_gates = [0.018, 0.028, 0.030, 0.032]
    dist_gates = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    def gate_metrics(recs, passes):
        n = len(recs)
        kept = [r for r in recs if passes(r)]
        ok = sum(1 for r in kept if r["correct"])
        wrong_pass = len(kept) - ok
        kill = sum(1 for r in recs if r["correct"]) - ok
        return {
            "pass_rate_pct": round(100 * len(kept) / n, 1),
            "precision_pct": round(100 * ok / len(kept), 1) if kept else 0.0,
            "answer_rate_pct": round(100 * ok / n, 1),
            "leak_rate_pct": round(100 * wrong_pass / n, 1),
            "false_reject_pct": round(100 * kill / n, 1),
        }

    or_grid = []
    for tr in rrf_gates:
        for td in dist_gates:
            passes = lambda r, tr=tr, td=td: (r["top1_rrf"] >= tr) or (
                r["top1_dist"] is not None and r["top1_dist"] <= td)
            m = gate_metrics(records, passes)
            # 被 dist 救回的部分（rrf 不过但距离过）的质量
            rescued = [r for r in records
                       if r["top1_rrf"] < tr and r["top1_dist"] is not None and r["top1_dist"] <= td]
            m["rescued_n"] = len(rescued)
            m["rescued_correct_pct"] = (round(100 * sum(1 for r in rescued if r["correct"]) / len(rescued), 1)
                                        if rescued else None)
            or_grid.append({"rrf_gate": tr, "dist_gate": td, **m})

    # 两个信号的区分度概览：证据正确 vs 错误 的分数分布
    def dist_stats(flag):
        vals = [r["top1_dist"] for r in records if r["correct"] == flag and r["top1_dist"] is not None]
        if not vals:
            return None
        return {"n": len(vals), "min": round(min(vals), 4),
                "median": round(median(vals), 4), "max": round(max(vals), 4)}

    out = {
        "n_queries": args.n, "top_k": args.top_k, "seed": args.seed,
        "variants": variants,
        "signal_separation": {
            "correct_top1_dist": dist_stats(True),
            "wrong_top1_dist": dist_stats(False),
        },
        "rrf_sweep": {
            "thresholds": rrf_thresholds, "overall": overall_rrf,
            "by_variant": by_variant_rrf, "recommendation": recommend(overall_rrf),
        },
        "dist_sweep": {
            "thresholds": dist_thresholds, "overall": overall_dist,
            "by_variant": by_variant_dist, "recommendation": recommend(overall_dist),
        },
        "or_gate_grid": {"rrf_gates": rrf_gates, "dist_gates": dist_gates, "rows": or_grid},
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已保存: {args.out}")

    rec_path = str(Path(args.out).with_name(Path(args.out).stem + "_records.jsonl"))
    with open(rec_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"逐条记录已保存: {rec_path}")

    sep = out["signal_separation"]
    if sep["correct_top1_dist"] and sep["wrong_top1_dist"]:
        c, w = sep["correct_top1_dist"], sep["wrong_top1_dist"]
        print(f"\n向量距离分布: 证据正确 n={c['n']} 中位 {c['median']} [{c['min']}~{c['max']}]; "
              f"证据错误 n={w['n']} 中位 {w['median']} [{w['min']}~{w['max']}]")

    for name, rows in (("rrf 共识分", overall_rrf), ("向量距离", overall_dist)):
        print(f"\n=== {name} 扫参 ===")
        print(f"{'阈值':>7}{'放行率':>8}{'放行后正确率':>11}{'整体正确率':>11}{'漏网率':>8}{'误杀率':>8}")
        for r in rows:
            print(f"{r['threshold']:>7.4f}{r['pass_rate_pct']:>7.1f}%{r['precision_pct']:>10.1f}%"
                  f"{r['answer_rate_pct']:>10.1f}%{r['leak_rate_pct']:>7.1f}%{r['false_reject_pct']:>7.1f}%")
        rec = recommend(rows)
        print("推荐:")
        for rname, r in (("放行后正确率>=95% 的最佳阈值", rec["safe_precision_95"]),
                        (f"漏网率<= {100 * args.leak_budget:.0f}% 的最佳阈值", rec["leak_budget"]["threshold_row"]),
                        ("无安全约束的收益上限", rec["max_answer_unconstrained"])):
            if r:
                print(f"  {rname}: 阈值 {r['threshold']:.4f}，整体正确率 {r['answer_rate_pct']}%，"
                      f"放行后正确率 {r['precision_pct']}%，漏网率 {r['leak_rate_pct']}%，误杀率 {r['false_reject_pct']}%")


    print("\n各形态 证据正确/错误 的向量距离中位:")
    for v in variants:
        recs = [r for r in records if r["variant"] == v]
        c = [r["top1_dist"] for r in recs if r["correct"] and r["top1_dist"] is not None]
        w = [r["top1_dist"] for r in recs if not r["correct"] and r["top1_dist"] is not None]
        cm = f"{median(c):.3f}" if c else "-"
        wm = f"{median(w):.3f}" if w else "-"
        print(f"  {v}: 正确中位 {cm} (n={len(c)}) / 错误中位 {wm} (n={len(w)})")

    print("\n=== 双信号 OR 闸门 (放行 = rrf>=t_r 或 dist<=t_d) ===")
    print("整体正确回答率 / 漏网率 / 距离救回条数(救回部分正确率):")
    print(f"{'':>10}" + "".join(f"{td:>16.2f}" for td in dist_gates))
    for tr in rrf_gates:
        cells = []
        for td in dist_gates:
            row = next(g for g in or_grid if g["rrf_gate"] == tr and g["dist_gate"] == td)
            res = (f"{row['rescued_n']}({row['rescued_correct_pct']}%)"
                   if row["rescued_correct_pct"] is not None else "-")
            cells.append(f"{row['answer_rate_pct']:.1f}/{row['leak_rate_pct']:.1f}/{res}")
        print(f"{'rrf>=' + str(tr):>10}" + "".join(f"{c:>16}" for c in cells))
    print("单元格 = 整体正确率%/漏网率%/救回n(救回中正确占比)；救回 = rrf 不过但距离过")


if __name__ == "__main__":
    main()
