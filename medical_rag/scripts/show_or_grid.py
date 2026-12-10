"""读取已保存的扫参结果，打印双信号 OR 闸门网格（免重跑检索）

运行（纯离线，秒级）：
  python -X utf8 medical_rag/scripts/show_or_grid.py
"""

import sys
import json
from pathlib import Path
from statistics import median

SCRIPTS_DIR = Path(__file__).resolve().parent


def main():
    res_path = SCRIPTS_DIR / "eval_threshold_sweep_v2_results.json"
    rec_path = SCRIPTS_DIR / "eval_threshold_sweep_v2_results_records.jsonl"
    if not res_path.exists() or not rec_path.exists():
        sys.exit(f"缺少结果文件: {res_path} / {rec_path}")

    out = json.loads(res_path.read_text(encoding="utf-8"))
    grid = out["or_gate_grid"]
    rrf_gates, dist_gates = grid["rrf_gates"], grid["dist_gates"]

    print("=== 双信号 OR 闸门 (放行 = rrf>=t_r 或 dist<=t_d) ===")
    print("整体正确率 / 漏网率 / 放行后正确率 / 误杀率:")
    print(f"{'':>10}" + "".join(f"{td:>18.2f}" for td in dist_gates))
    for tr in rrf_gates:
        cells = []
        for td in dist_gates:
            row = next(g for g in grid["rows"] if g["rrf_gate"] == tr and g["dist_gate"] == td)
            cells.append(f"{row['answer_rate_pct']}/{row['leak_rate_pct']}/"
                         f"{row['precision_pct']}/{row['false_reject_pct']}")
        print(f"{'rrf>=' + str(tr):>10}" + "".join(f"{c:>18}" for c in cells))
    print("单元格 = 整体正确率/漏网率/放行后正确率/误杀率 (均为 %)")

    print("\n距离救回分析 (救回 = rrf 不过但距离过):")
    print(f"{'':>10}" + "".join(f"{td:>12.2f}" for td in dist_gates))
    for tr in rrf_gates:
        cells = []
        for td in dist_gates:
            row = next(g for g in grid["rows"] if g["rrf_gate"] == tr and g["dist_gate"] == td)
            res = (f"{row['rescued_n']}({row['rescued_correct_pct']}%)"
                   if row["rescued_correct_pct"] is not None else "-")
            cells.append(res)
        print(f"{'rrf>=' + str(tr):>10}" + "".join(f"{c:>12}" for c in cells))
    print("单元格 = 救回n(救回中正确占比%)")

    records = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines()]
    variants = [v for v in ["full", "light", "frag", "kw", "para"]
                if any(r["variant"] == v for r in records)]
    print("\n各形态 证据正确/错误 的向量距离中位:")
    for v in variants:
        recs = [r for r in records if r["variant"] == v]
        c = [r["top1_dist"] for r in recs if r["correct"] and r["top1_dist"] is not None]
        w = [r["top1_dist"] for r in recs if not r["correct"] and r["top1_dist"] is not None]
        cm = f"{median(c):.3f}" if c else "-"
        wm = f"{median(w):.3f}" if w else "-"
        print(f"  {v}: 正确中位 {cm} (n={len(c)}) / 错误中位 {wm} (n={len(w)})")


if __name__ == "__main__":
    main()
