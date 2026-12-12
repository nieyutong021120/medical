"""
Qdrant 分科室混合检索模块（先定科室再检索，纯管线无闸门）

链路：
  科室判定(LLM, 缓存) -> 该科室 collection 向量 top-k + 该科室 BM25 top-k
  -> RRF融合 + 质量加权 -> 候选池取前 rerank_pool 条
  -> 交叉编码器精排(bge-reranker) -> top_k。
检索充分性不再由硬阈值闸门判定：精排分数随结果交给决策 LLM，
由循环引擎综合判断（换词重搜 / 追问 / 作答），无"未过闸门回退全库"分支。
"""

import logging
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .rerank import RerankModule
from .retrieval import rrf_rerank

logger = logging.getLogger(__name__)


class QdrantRetrievalModule:
    """Qdrant 分科室混合检索：科室路由 -> 混合召回 -> RRF -> 候选池 -> 精排 -> top_k。"""

    def __init__(self, store, bm25_by_dept: Dict[str, BaseRetriever],
                 bm25_full: BaseRetriever, router,
                 retriever_k: int = 10,
                 reranker: Optional[RerankModule] = None,
                 rerank_pool: int = 10):
        self.store = store
        self.bm25_by_dept = bm25_by_dept
        self.bm25_full = bm25_full  # 全库兜底 BM25 保留（闸门已移除，当前链路未用）
        self.router = router
        self.retriever_k = retriever_k
        self.reranker = reranker
        self.rerank_pool = rerank_pool  # RRF 融合后送入精排的候选数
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

    def _finalize(self, query: str, reranked: List[Document], top_k: int) -> List[Document]:
        """候选池截取 -> 精排 -> top_k；未配置精排时按融合序直接截断。"""
        if self.reranker is not None:
            reranked = self.reranker.rerank(query, reranked[:self.rerank_pool])
        return reranked[:top_k]

    # ------------------------------------------------------------------ #
    def hybrid_search(self, query: str, top_k: int = 5, filters: Dict = None) -> List[Document]:
        dept = self._resolve_department(query, filters)
        qv = self.store.embed_query(query)

        vector_docs = self.store.search(dept, qv, self.retriever_k)
        bm25 = self.bm25_by_dept.get(dept)
        bm25_docs = bm25.invoke(query) if bm25 is not None else []
        reranked = rrf_rerank(vector_docs, bm25_docs)
        logger.info(f"科室检索: 科室={dept} 融合候选{len(reranked)}条")
        return self._finalize(query, reranked, top_k)
