"""数据清洗管线（入库前处理）：字段清洗 -> 标签标准化 -> 精确去重 -> 近似去重 -> 稳定ID

运行（仓库根目录）：
  python data/clean_pipeline.py                 # 默认源/目标；产物已存在则跳过
  python data/clean_pipeline.py --force         # 强制重跑清洗（嵌入缓存仍按条数复用）
  python data/clean_pipeline.py --cos 0.97      # 调整近似去重余弦阈值

输出：
  Huatuo-Lite/format_data_clean.jsonl   清洗后QA（含稳定 chunk_id 与 source_id 溯源）
  Huatuo-Lite/clean_embeddings.npz      问题向量（与清洗后条目逐行对齐，供 Qdrant 入库复用）

设计要点：
- 近似去重只在"科室内"聚类：同一问题出现在不同科室（如"发烧"在内科/儿科）是不同专业的
  合法问答，跨科室聚类会把专业答案误删。
- 向量侧沿用 question 单文本嵌入（与在线检索同模型同参数，bge-small-zh-v1.5 归一化），
  余弦相似度 >= 阈值判为近似重复，簇内保留 score 最高者（同分取答案更长者）。
- 稳定 ID 按最终保留顺序编号（c0000000 起），同源数据重跑结果确定，支撑增量 upsert 与复现。
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "medical_rag"))

# 嵌入模型已在本机HF缓存，离线加载避免访问网络
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from kb_modules.ingestion import IngestionModule  # noqa: E402

DEPARTMENTS = IngestionModule.get_supported_departments()
DEPT_SET = set(DEPARTMENTS)

EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
EMBED_BATCH = 256
DEFAULT_COS = 0.95
NEAR_DUP_CHUNK = 512  # 近似去重矩阵乘法的行分块（控制峰值内存）

HTML_RE = re.compile(r"<[^>]*>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WS_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """字段清洗：去HTML标签/URL/控制字符，压缩空白。"""
    t = (text or "").strip()
    t = HTML_RE.sub("", t)
    t = URL_RE.sub("", t)
    t = CONTROL_RE.sub("", t)
    return WS_RE.sub(" ", t).strip()


def load_records(src: Path):
    """读取源数据：字段清洗 + 标签标准化（非法科室归'其他'）。"""
    records, counters = [], {"raw": 0, "bad_json": 0, "empty": 0, "label_mapped": 0}
    with open(src, encoding="utf-8") as f:
        for line in f:
            counters["raw"] += 1
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                counters["bad_json"] += 1
                continue
            q = clean_text(d.get("question"))
            a = clean_text(d.get("answer"))
            if not q or not a:
                counters["empty"] += 1
                continue
            label = str(d.get("label") or "").strip() or "其他"
            if label not in DEPT_SET:
                label = "其他"
                counters["label_mapped"] += 1
            records.append({
                "source_id": str(d.get("id", "")).strip(),
                "question": q,
                "answer": a,
                "score": int(d.get("score", 4)),
                "label": label,
                "related_diseases": str(d.get("related_diseases") or "").strip(),
            })
    return records, counters


def exact_dedup(records):
    """精确去重：同 source_id 或同 (question, answer) 完全重复，保留 score 最高者（同分先到先得）。"""
    by_id, no_id = {}, []
    for r in records:
        if r["source_id"]:
            prev = by_id.get(r["source_id"])
            if prev is None or r["score"] > prev["score"]:
                by_id[r["source_id"]] = r
        else:
            no_id.append(r)
    by_qa = {}
    for r in list(by_id.values()) + no_id:
        key = (r["question"], r["answer"])
        prev = by_qa.get(key)
        if prev is None or r["score"] > prev["score"]:
            by_qa[key] = r
    return list(by_qa.values())


def embed_questions(questions, cache_path: Path):
    """批量嵌入问题文本（CPU）。缓存存在且条数一致时直接复用，避免重复编码。"""
    if cache_path.exists():
        vecs = np.load(cache_path, allow_pickle=False)["vectors"]
        if vecs.shape[0] == len(questions):
            print(f"[嵌入] 复用缓存向量: {cache_path} ({vecs.shape[0]}条)", flush=True)
            return vecs
    from langchain_huggingface import HuggingFaceEmbeddings

    print(f"[嵌入] 开始编码 {len(questions)} 条问题（CPU，耗时较长）...", flush=True)
    t0 = time.time()
    emb = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    vecs = []
    n = len(questions)
    for i in range(0, n, EMBED_BATCH):
        vecs.extend(emb.embed_documents(questions[i:i + EMBED_BATCH]))
        done = min(i + EMBED_BATCH, n)
        if (i // EMBED_BATCH + 1) % 20 == 0 or done == n:
            print(f"[嵌入] progress {done}/{n} ({time.time() - t0:.0f}s)", flush=True)
    vecs = np.asarray(vecs, dtype=np.float32)
    np.savez(cache_path, vectors=vecs)
    print(f"[嵌入] 完成并缓存: {cache_path}", flush=True)
    return vecs


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def near_dedup_indices(records, vecs, cos_threshold: float):
    """科室内近似去重：问题向量余弦 >= 阈值聚簇，簇内保留 score 最高者。
    返回最终保留记录的原始下标（升序，保持原顺序 → 稳定ID可复现）。"""
    by_dept = {}
    for i, r in enumerate(records):
        by_dept.setdefault(r["label"], []).append(i)

    kept, n_merged = [], 0
    for dept, idxs in sorted(by_dept.items()):
        if len(idxs) == 1:
            kept.extend(idxs)
            continue
        X = vecs[idxs]  # 归一化向量，点积即余弦
        uf = UnionFind(len(idxs))
        n = len(idxs)
        for s in range(0, n, NEAR_DUP_CHUNK):
            S = X[s:s + NEAR_DUP_CHUNK] @ X.T
            for i in range(S.shape[0]):
                g = s + i
                cols = np.nonzero(S[i] >= cos_threshold)[0]
                for c in cols:
                    if c > g:  # 只取上三角，避免重复合并
                        uf.union(g, c)
        best = {}
        for pos, gi in enumerate(idxs):
            r = records[gi]
            root = uf.find(pos)
            prev = best.get(root)
            if prev is None or (r["score"], len(r["answer"])) > \
                    (records[prev]["score"], len(records[prev]["answer"])):
                best[root] = gi
        dept_kept = sorted(best.values())
        kept.extend(dept_kept)
        merged = len(idxs) - len(dept_kept)
        n_merged += merged
        print(f"[近似去重] {dept}: {len(idxs)} -> {len(dept_kept)} (合并{merged}条)", flush=True)
    return sorted(kept), n_merged


def write_output(records, kept_idx, target: Path, emb_path: Path, vecs):
    """写出清洗产物 + 与产物对齐的向量缓存（ids 与行序一致）。"""
    ids, out_vecs = [], []
    with open(target, "w", encoding="utf-8") as f:
        for i, gi in enumerate(kept_idx):
            r = records[gi]
            cid = f"c{i:07d}"
            f.write(json.dumps({**r, "chunk_id": cid}, ensure_ascii=False) + "\n")
            ids.append(cid)
            out_vecs.append(vecs[gi])
    np.savez(emb_path, ids=np.array(ids), vectors=np.asarray(out_vecs, dtype=np.float32))
    print(f"[输出] {target} ({len(kept_idx)}条)", flush=True)
    print(f"[输出] {emb_path} (ids x vectors 与产物逐行对齐)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="QA数据清洗管线（字段清洗/标签标准化/去重/稳定ID）")
    ap.add_argument("--source", default=str(ROOT / "Huatuo-Lite" / "format_data.jsonl"))
    ap.add_argument("--target", default=str(ROOT / "Huatuo-Lite" / "format_data_clean.jsonl"))
    ap.add_argument("--embeddings", default=str(ROOT / "Huatuo-Lite" / "clean_embeddings.npz"))
    ap.add_argument("--cos", type=float, default=DEFAULT_COS, help="近似去重余弦阈值")
    ap.add_argument("--force", action="store_true", help="产物已存在仍重跑清洗")
    args = ap.parse_args()

    src, tgt = Path(args.source), Path(args.target)
    emb_path = Path(args.embeddings)
    cache = emb_path.with_name(emb_path.stem + "_cache" + emb_path.suffix)

    if tgt.exists() and emb_path.exists() and not args.force:
        print(f"产物已存在，跳过清洗: {tgt}（--force 强制重跑）", flush=True)
        return
    if not src.exists():
        print(f"源数据不存在: {src}（先运行 python data/download_data.py）", flush=True)
        sys.exit(1)

    t0 = time.time()
    print(f"[开始] {src} -> {tgt}（近似去重余弦阈值 {args.cos}）", flush=True)

    records, counters = load_records(src)
    print(f"[字段清洗] raw={counters['raw']} 有效={len(records)} "
          f"坏JSON={counters['bad_json']} 空字段={counters['empty']} "
          f"标签映射'其他'={counters['label_mapped']}", flush=True)

    deduped = exact_dedup(records)
    print(f"[精确去重] {len(records)} -> {len(deduped)}", flush=True)

    questions = [r["question"] for r in deduped]
    vecs = embed_questions(questions, cache)

    kept_idx, n_merged = near_dedup_indices(deduped, vecs, args.cos)
    print(f"[近似去重] 合计合并 {n_merged} 条，保留 {len(kept_idx)} 条", flush=True)

    write_output(deduped, kept_idx, tgt, emb_path, vecs)
    print(f"[完成] 总耗时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
