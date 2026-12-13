"""
Qdrant 分科室向量库（专用向量库 + 按科室划分存储）

- 本地嵌入式模式（path 落盘，免 Docker）；同一目录同一时刻只允许一个进程打开，
  构建（scripts/build_qdrant.py）与后端服务不能同时运行。
- 每科室一个 collection（medqa_XX），Qdrant collection 名不允许中文，中文科室名
  经 dept_index.json 互映射（collection 名按科室枚举下标确定，可复现）。
- 向量侧为 question 单文本嵌入（bge-small-zh-v1.5，归一化后余弦），payload 携带
  chunk_id/answer/score/label/related_diseases/source_id；检索重建的 Document 元数据
  供 RRF/闸门/投票逻辑消费。
- 向量相似度统一换算为 vector_score = 1 - 余弦（越小越相关），供闸门与兜底判定。
- 增量 upsert 以稳定 chunk_id（uuid5 映射点 ID）为前提，重复写入即覆盖。
"""

import json
import logging
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .ingestion import IngestionModule

logger = logging.getLogger(__name__)

COLLECTION_PREFIX = "medqa_"
FULL_BM25_NAME = "medqa_all"  # 全库兜底 BM25 文件名（不含 .pkl）
UPSERT_BATCH = 512


class DepartmentQdrantStore:
    """分科室 Qdrant 向量库：构建 / 服务加载 / 检索。"""

    def __init__(self, path: str = "./qdrant_db",
                 model_name: str = "BAAI/bge-small-zh-v1.5",
                 vector_size: int = 512, retriever_k: int = 10):
        self.path = Path(path)
        self.retriever_k = retriever_k
        self.departments: List[str] = IngestionModule.get_supported_departments()
        self.vector_size = vector_size
        self.client: Optional[QdrantClient] = None
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True},
        )
        self._map_path = self.path / "dept_index.json"

    # ------------------------------------------------------------------ #
    def connect(self) -> QdrantClient:
        """打开本地嵌入式库（同一目录同时仅一个进程可打开）。"""
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.path))
        logger.info(f"Qdrant 本地库已连接: {self.path}")
        return self.client

    def collection_name(self, dept: str) -> str:
        idx = self.departments.index(dept)
        return f"{COLLECTION_PREFIX}{idx:02d}"

    def _save_dept_map(self):
        m = {d: self.collection_name(d) for d in self.departments}
        self._map_path.write_text(
            json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

    def bm25_path(self, dept: str) -> Path:
        return self.path / "bm25" / f"{self.collection_name(dept)}.pkl"

    def bm25_full_path(self) -> Path:
        return self.path / "bm25" / f"{FULL_BM25_NAME}.pkl"

    # ------------------------------------------------------------------ #
    def build(self, records: List[dict], vectors: np.ndarray):
        """全量构建：按科室重建 collection 并分批 upsert。
        records 与 vectors 逐行对齐（清洗管线产物）。"""
        if len(records) != len(vectors):
            raise ValueError(f"records({len(records)}) 与 vectors({len(vectors)}) 数量不一致")
        if self.client is None:
            self.connect()
        self._save_dept_map()

        by_dept: Dict[str, List] = {}
        for i, r in enumerate(records):
            by_dept.setdefault(r["label"], []).append((i, r))

        for dept in self.departments:
            rows = by_dept.get(dept, [])
            name = self.collection_name(dept)
            if self.client.collection_exists(name):
                self.client.delete_collection(name)
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )
            for s in range(0, len(rows), UPSERT_BATCH):
                batch = rows[s:s + UPSERT_BATCH]
                self.client.upsert(
                    collection_name=name,
                    points=[
                        PointStruct(
                            id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["chunk_id"])),
                            vector=vectors[i].tolist(),
                            payload={
                                "chunk_id": r["chunk_id"],
                                "question": r["question"],
                                "answer": r["answer"],
                                "score": int(r.get("score", 4)),
                                "label": r["label"],
                                "related_diseases": r.get("related_diseases", ""),
                                "source_id": r.get("source_id", ""),
                            },
                        )
                        for i, r in batch
                    ],
                )
            print(f"[Qdrant] {dept}: {len(rows)}条 -> {name}", flush=True)
        print(f"[Qdrant] 全量入库完成: {len(records)}条 / {len(self.departments)}个collection",
              flush=True)

    def is_built(self) -> bool:
        """各科室 collection 是否全部就绪（存在即可跳过重建）。"""
        if self.client is None:
            self.connect()
        return all(
            self.client.collection_exists(self.collection_name(d))
            for d in self.departments)

    def close(self):
        """释放本地库文件锁（同一目录同时仅一个进程可打开）。"""
        if self.client is not None:
            self.client.close()
            self.client = None

    def load(self) -> "DepartmentQdrantStore":
        """服务启动加载：连接并校验各科室 collection 就绪。"""
        if self.client is None:
            self.connect()
        missing = [d for d in self.departments
                   if not self.client.collection_exists(self.collection_name(d))]
        if missing:
            raise RuntimeError(
                f"Qdrant 科室 collection 缺失: {missing}。"
                f"请先运行 python medical_rag/scripts/build_qdrant.py 完成入库"
            )
        total = sum(self.client.get_collection(self.collection_name(d)).points_count
                    for d in self.departments)
        logger.info(f"Qdrant 加载完成: {len(self.departments)}个collection / {total}条")
        return self

    # ------------------------------------------------------------------ #
    def embed_query(self, query: str) -> List[float]:
        return self.embeddings.embed_query(query)

    def search(self, dept: str, query_vector: List[float], k: int) -> List[Document]:
        """单科室向量检索。metadata.vector_score = 1 - 余弦相似度（越小越相关）。"""
        hits = self.client.query_points(
            collection_name=self.collection_name(dept),
            query=query_vector,
            limit=k,
            with_payload=True,
        ).points
        return [self._to_document(h) for h in hits]

    def search_all(self, query_vector: List[float], k: int) -> List[Document]:
        """全库兜底检索：逐 collection 召回 k 条后按相似度合并取 top-k。
        置信度闸门已移除，当前生产链路未调用；保留供评测/后续兜底实验使用。"""
        docs = []
        for dept in self.departments:
            docs.extend(self.search(dept, query_vector, k))
        docs.sort(key=lambda d: d.metadata["vector_score"])
        return docs[:k]

    @staticmethod
    def _to_document(hit) -> Document:
        p = hit.payload or {}
        meta = {
            "chunk_id": p.get("chunk_id", ""),
            "answer": p.get("answer", ""),
            "score": int(p.get("score", 4)),
            "label": p.get("label", "其他"),
            "related_diseases": p.get("related_diseases", ""),
            "vector_score": round(1.0 - float(hit.score), 6),
        }
        return Document(page_content=p.get("question", ""), metadata=meta)
