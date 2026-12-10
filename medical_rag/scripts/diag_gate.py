"""闸门诊断脚本 - 打印指定查询的检索细节（纯离线，无 LLM 调用）

背景：置信度闸门按 top-1 融合分(rrf_score)拦 no_match。高频话题（如"感冒"）可能
      两路各推不同文档、融合第一名只有单路支持，导致分数虚低被误杀。
      本脚本打印：融合 top-5 的融合分/质量分/两路排名、向量 top-5 原始距离
      （评估"绝对相似度"作为闸门信号的可行性），并给出两种阈值下的判定。

运行（查询请用改写后的形态，与生产链路一致）：
  python -X utf8 medical_rag/scripts/diag_gate.py "感冒 治疗 方法"
  python -X utf8 medical_rag/scripts/diag_gate.py "感冒 治疗 方法" "肚子疼" "坠胀感 小腹 两天"
"""

import os
import sys
import argparse
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
SCRIPTS_DIR = Path(__file__).resolve().parent
RAG_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(RAG_DIR))


def main():
    ap = argparse.ArgumentParser(description="检索闸门诊断：打印查询的融合分/两路排名/向量距离")
    ap.add_argument("queries", nargs="+", help="要诊断的查询（可多个）")
    args = ap.parse_args()

    from kb_modules.indexing import IndexingModule
    from kb_modules.retrieval import RetrievalModule

    idx = IndexingModule(index_save_path=str(RAG_DIR / "vector_index"))
    vs = idx.load_index()
    bm = idx.load_bm25_index()
    ret = RetrievalModule(vs, bm, retriever_k=10)

    for q in args.queries:
        print("=" * 72)
        print(f"查询: {q}")
        v_docs = vs.similarity_search(q, k=10)
        b_docs = bm.invoke(q)
        v_ids = [d.metadata["chunk_id"] for d in v_docs]
        b_ids = [d.metadata["chunk_id"] for d in b_docs]
        chunks = ret.hybrid_search(q, top_k=5)

        print("\n向量 top-5 原始距离(L2, 越小越近):")
        for d, s in vs.similarity_search_with_score(q, k=5):
            print(f"  {s:.4f}  [{d.metadata.get('label', '')}] {d.page_content[:26]}")

        print("\n融合 top-5 (rrf_score | 质量分 | 向量排名 | BM25排名 | 科室 | 问题摘要):")
        for i, c in enumerate(chunks, 1):
            cid = c.metadata["chunk_id"]
            vr = v_ids.index(cid) + 1 if cid in v_ids else "-"
            br = b_ids.index(cid) + 1 if cid in b_ids else "-"
            print(f"  {i}. {c.metadata.get('rrf_score', 0):.5f} | {c.metadata.get('score', 0)} "
                  f"| v{vr} | b{br} | {c.metadata.get('label', '')} | {c.page_content[:22]}")

        top1 = chunks[0].metadata.get("rrf_score", 0.0)
        dist = chunks[0].metadata.get("vector_top1_dist")
        rrf_ok = top1 >= 0.028
        dist_ok = dist is not None and dist <= 0.55
        print(f"\n闸门判定: top-1 融合分 = {top1:.5f}, 向量最近邻距离 = {round(dist, 4) if dist is not None else 'N/A'}")
        print(f"  双信号 OR: rrf({'pass' if rrf_ok else 'FAIL'}) 或 dist({'pass' if dist_ok else 'FAIL'}) "
              f"-> {'放行' if (rrf_ok or dist_ok) else '拦截(no_match)'}")
        print()


if __name__ == "__main__":
    main()
