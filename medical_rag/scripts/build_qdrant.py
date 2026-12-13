"""离线构建 Qdrant 分科室向量库 + 分科室/全库倒排 BM25 索引

运行（仓库根目录）：
  python medical_rag/scripts/build_qdrant.py

流程：清洗产物缺失时先跑 data/clean_pipeline.py -> 读清洗数据 + 复用问题向量
-> 按科室重建 Qdrant collection 并入库 -> 构建/缓存分科室倒排 BM25 + 全库兜底 BM25。
Qdrant collection 与 BM25 索引已存在时跳过重建（--force 强制重刷）。
qdrant_db 目录同时只允许一个进程打开，构建期间不要启动后端。
"""

import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

RAG_DIR = Path(__file__).resolve().parent.parent
ROOT = RAG_DIR.parent
sys.path.insert(0, str(RAG_DIR))

# 嵌入模型已在本机HF缓存，离线加载避免访问网络
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from dotenv import load_dotenv
load_dotenv(RAG_DIR / ".env", override=True)

from config import MedicalConfig
from kb_modules import IngestionModule
from kb_modules.indexing import _jieba_tokenize, convert_bm25_to_inverted
from kb_modules.qdrant_store import DepartmentQdrantStore


def ensure_clean_data(clean_path: Path, emb_path: Path):
    """清洗产物缺失时自动跑清洗管线；返回 (clean jsonl, embeddings npz)。"""
    if clean_path.exists() and emb_path.exists():
        return
    script = ROOT / "data" / "clean_pipeline.py"
    print(f"清洗产物缺失，先运行清洗管线: {script}", flush=True)
    ret = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
    if ret.returncode != 0:
        raise RuntimeError("清洗管线执行失败，请检查上方输出")


def load_clean_records(path: Path):
    ingestion = IngestionModule(str(path))
    docs = ingestion.load_clean_documents()
    return [{
        "chunk_id": d.metadata["chunk_id"],
        "question": d.page_content,
        "answer": d.metadata["answer"],
        "score": d.metadata["score"],
        "label": d.metadata["label"],
        "related_diseases": d.metadata["related_diseases"],
        "source_id": d.metadata.get("source_id", ""),
    } for d in docs]


def build_bm25(store: DepartmentQdrantStore, records, config: MedicalConfig):
    """分科室倒排 BM25 + 全库兜底 BM25，落盘 pkl（复用方案A倒排检索器）。"""
    bm25_dir = store.path / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)

    def _to_doc(r):
        return Document(
            page_content=r["question"] + "\n" + r["answer"],
            metadata={
                "chunk_id": r["chunk_id"], "answer": r["answer"], "score": r["score"],
                "label": r["label"], "related_diseases": r["related_diseases"],
            },
        )

    by_dept = {}
    for r in records:
        by_dept.setdefault(r["label"], []).append(r)

    for dept, rows in sorted(by_dept.items()):
        bm25 = BM25Retriever.from_documents(
            [_to_doc(r) for r in rows], k=config.retriever_k,
            preprocess_func=_jieba_tokenize,
        )
        inverted = convert_bm25_to_inverted(bm25)
        with open(store.bm25_path(dept), "wb") as f:
            pickle.dump(inverted, f)
        print(f"[BM25] {dept}: {len(rows)}条 -> {store.bm25_path(dept).name}", flush=True)

    full = BM25Retriever.from_documents(
        [_to_doc(r) for r in records], k=config.retriever_k,
        preprocess_func=_jieba_tokenize,
    )
    inverted = convert_bm25_to_inverted(full)
    with open(store.bm25_full_path(), "wb") as f:
        pickle.dump(inverted, f)
    print(f"[BM25] 全库兜底: {len(records)}条 -> {store.bm25_full_path().name}", flush=True)


def bm25_files_ready(store: DepartmentQdrantStore) -> bool:
    """分科室与全库兜底 BM25 索引是否都已存在。"""
    return store.bm25_full_path().exists() and all(
        store.bm25_path(d).exists() for d in store.departments)


def main():
    parser = argparse.ArgumentParser(description="构建 Qdrant 分科室向量库与 BM25 索引")
    parser.add_argument("--force", action="store_true",
                        help="强制全量重建，忽略已存在的 collection 与 BM25 索引")
    args = parser.parse_args()

    config = MedicalConfig(
        clean_data_path=str(ROOT / "Huatuo-Lite" / "format_data_clean.jsonl"),
        clean_embedding_path=str(ROOT / "Huatuo-Lite" / "clean_embeddings.npz"),
        qdrant_path=str(RAG_DIR / "qdrant_db"),
    )
    clean, emb = Path(config.clean_data_path), Path(config.clean_embedding_path)
    ensure_clean_data(clean, emb)
    print(f"清洗数据: {clean.name} -> Qdrant: {config.qdrant_path}", flush=True)

    store = DepartmentQdrantStore(
        path=config.qdrant_path, model_name=config.embedding_model,
        retriever_k=config.retriever_k,
    )
    qdrant_ready = store.is_built() if not args.force else False
    bm25_ok = bm25_files_ready(store) if not args.force else False

    if qdrant_ready and bm25_ok:
        print("Qdrant 与 BM25 索引均已存在，跳过重建（--force 可强制重刷）", flush=True)
    else:
        records = load_clean_records(clean)
        data = np.load(emb, allow_pickle=False)
        ids, vectors = data["ids"], data["vectors"]
        if len(records) != len(vectors):
            raise RuntimeError(
                f"清洗数据({len(records)})与向量缓存({len(vectors)})条数不一致，"
                f"请重跑 python data/clean_pipeline.py --force")
        for i, r in enumerate(records):
            if r["chunk_id"] != str(ids[i]):
                raise RuntimeError(
                    "清洗数据与向量缓存行序不同步，请重跑 python data/clean_pipeline.py --force")

        if not qdrant_ready:
            store.build(records, vectors)
        else:
            print("Qdrant 各科室 collection 已存在，跳过入库（--force 可强制重刷）", flush=True)
        if not bm25_ok:
            build_bm25(store, records, config)
        else:
            print("BM25 索引已存在，跳过构建（--force 可强制重刷）", flush=True)

    # 释放文件锁后，新实例才能重新打开同一本地库
    store.close()

    # 回载验证：新实例重新打开本地库并抽样检索
    store2 = DepartmentQdrantStore(
        path=config.qdrant_path, model_name=config.embedding_model,
    )
    store2.load()
    hits = store2.search("内科", store2.embed_query("高血压患者饮食上要注意什么"), k=3)
    print("\n回载验证检索样例(内科):")
    for h in hits:
        print(" -", h.page_content[:40], "| score", h.metadata["score"],
              "| 1-cos", h.metadata["vector_score"])
    print("\nQdrant 分科室库构建并验证完成:", config.qdrant_path)


if __name__ == "__main__":
    main()
