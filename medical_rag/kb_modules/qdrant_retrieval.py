"""
Qdrant 分科室混合检索模块（方案2：先定科室再检索 + 闸门不过回退全库）

与 FAISS 版 RetrievalModule 接口一致（hybrid_search(query, top_k, filters)），
agent_loop 工具与主程序闸门零改动。链路：
  科室判定(LLM, 缓存) -> 该科室 collection 向量 + 该科室 BM25 -> RRF融合 + 质量加权
  -> 置信度闸门(双信号OR)未过 -> 全库向量 + 全库 BM25 兜底重排。
向量侧相似度统一换算为 vector_score = 1 - cos（越小越相关），闸门阈值由
config.qdrant_dist_confidence_threshold 提供（待评测扫参标定）。
"""

import logging
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .retrieval import rrf_rerank

logger = logging.getLogger(__name__)


class QdrantRetrievalModule:
    """Qdrant 分科室混合检索：科室路由 -> 混合召回 -> RRF -> 闸门 -> 全库兜底。"""

    def __init__(self, store, bm25_by_dept: Dict[str, BaseRetriever],
                 bm25_full: BaseRetriever, router,
                 retriever_k: int = 10,
                 rrf_confidence_threshold: float = 0.028,
                 dist_confidence_threshold: float = 0.28):
        self.store = store
        self.bm25_by_dept = bm25_by_dept
        self.bm25_full = bm25_full
        self.router = router
        self.retriever_k = retriever_k
        self.rrf_confidence_threshold = rrf_confidence_threshold
        self.dist_confidence_threshold = dist_confidence_threshold
        for r in bm25_by_dept.values():
            if r is not None:
                r.k = retriever_k
        bm25_full.k = retriever_k

    # ------------------------------------------------------------------ #
    def _resolve_department(self, query: str, filters: Optional[Dict] = None) -> str:
        """科室判定：显式过滤优先，否则 LLM 分类。"""
        if filters and "label" in filters:
            val = filters["label"]
            dept = val[0] if isinstance(val, list) and val else val
            if dept in self.bm25_by_dept:
                return dept
        return self.router.classify(query)

    @staticmethod
    def _attach_top1(reranked: List[Document], top1_dist: Optional[float]):
        if top1_dist is not None:
            for doc in reranked:
                doc.metadata["vector_top1_dist"] = top1_dist

    def _confident(self, reranked: List[Document], top1_dist: Optional[float]) -> bool:
        if not reranked:
            return False
        if reranked[0].metadata.get("rrf_score", 0.0) >= self.rrf_confidence_threshold:
            return True
        return top1_dist is not None and top1_dist <= self.dist_confidence_threshold

    # ------------------------------------------------------------------ #
    def hybrid_search(self, query: str, top_k: int = 5, filters: Dict = None) -> List[Document]:
        dept = self._resolve_department(query, filters)
        qv = self.store.embed_query(query)

        vector_docs = self.store.search(dept, qv, self.retriever_k)
        bm25 = self.bm25_by_dept.get(dept)
        bm25_docs = bm25.invoke(query) if bm25 is not None else []
        top1 = vector_docs[0].metadata["vector_score"] if vector_docs else None
        reranked = rrf_rerank(vector_docs, bm25_docs)
        self._attach_top1(reranked, top1)
        if self._confident(reranked, top1):
            logger.info(f"科室检索放行: 科室={dept} 候选{len(reranked)}条")
            return reranked[:top_k]

        # 科室路由未过闸门 -> 全库兜底（路由误判会直接杀召回；最终闸门仍由主程序判定）
        logger.info(f"科室检索未过闸门(科室={dept})，回退全库检索")
        full_vec = self.store.search_all(qv, self.retriever_k)
        full_top1 = full_vec[0].metadata["vector_score"] if full_vec else None
        reranked_full = rrf_rerank(full_vec, self.bm25_full.invoke(query))
        self._attach_top1(reranked_full, full_top1)
        for doc in reranked_full:
            doc.metadata["fallback"] = True
        return reranked_full[:top_k]
