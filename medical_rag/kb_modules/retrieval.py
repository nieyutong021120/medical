"""
检索融合工具 - RRF重排 + 质量评分加权（供 Qdrant 分科室检索模块复用）

RRF 先按 chunk_id（QA唯一id）去重合并两路召回，再按质量评分加权：
final = rrf * (1 + 0.05 * (score - 4))，score=5 的参考问答适度优先。
"""

import hashlib
from typing import Dict, List

from langchain_core.documents import Document


def rrf_rerank(vector_docs: List[Document], bm25_docs: List[Document], k: int = 60) -> List[Document]:
    """RRF重排 + 质量评分加权（模块级，供 Qdrant 检索模块复用）。
    去重键用 chunk_id（QA唯一id），缺失时回退内容MD5。"""
    doc_scores: Dict[str, float] = {}
    doc_objects: Dict[str, Document] = {}

    def _key(doc: Document) -> str:
        cid = doc.metadata.get("chunk_id")
        if cid:
            return f"id::{cid}"
        return "md5::" + hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()

    def _accumulate(docs: List[Document]):
        for rank, doc in enumerate(docs):
            key = _key(doc)
            doc_objects[key] = doc
            doc_scores[key] = doc_scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    _accumulate(vector_docs)
    _accumulate(bm25_docs)

    scored = []
    for key, rrf in doc_scores.items():
        score = doc_objects[key].metadata.get("score", 4)
        final = rrf * (1 + 0.05 * (score - 4))
        doc_objects[key].metadata['rrf_score'] = final
        scored.append((final, key))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc_objects[key] for _, key in scored]
