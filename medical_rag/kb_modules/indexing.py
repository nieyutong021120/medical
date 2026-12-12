"""
倒排 BM25 检索器 - jieba 分词 + term→postings 倒排索引（numpy 向量化打分）

分数与 rank_bm25.BM25Okapi 逐位一致；build_qdrant.py 用 convert_bm25_to_inverted
把分科室/全库 BM25 转成倒排结构后 pickle 落盘（qdrant_db/bm25/），在线检索零分词构建。
"""

from typing import Any, List

import jieba
import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field


def _jieba_tokenize(text: str) -> List[str]:
    """中文分词(BM25 预处理)。模块级函数以便pickle按引用序列化。"""
    return [w for w in jieba.cut(text) if w.strip()]


class InvertedBM25Retriever(BaseRetriever):
    """倒排索引BM25检索器：分数与 rank_bm25.BM25Okapi 逐位一致。

    postings: term -> (doc_ids int32, tfs int32)，仅含该词的文档；
    idf/doc_len/avgdl/k1/b 原样复用原 BM25Okapi 统计量（含负idf的epsilon下限）。
    查询成本从 O(N·|q|) 的Python全库扫描降为 O(Σ|postings(q_t)|) 的numpy向量运算。
    逐位一致的关键：运算分组、查询词顺序（不去重）、argsort 均与原实现相同；
    原式对 tf=0 文档贡献恰为0，倒排跳过它们不改变任何分数。
    """

    postings: Any = None
    idf: Any = None
    doc_len: Any = None
    norm: Any = None
    avgdl: float = 0.0
    k1: float = 1.5
    b: float = 0.75
    docs: List[Document] = Field(repr=False)
    k: int = 10

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(len(self.docs))
        for t in query_tokens:
            post = self.postings.get(t)
            if post is None:
                continue
            ids, tfs = post
            # 分组与 rank_bm25 一致: idf * (tf*(k1+1) / (tf + k1*(1-b+b*len/avgdl)))
            scores[ids] += (self.idf.get(t) or 0) * (
                tfs * (self.k1 + 1) / (tfs + self.norm[ids])
            )
        return scores

    def _get_relevant_documents(self, query: str, *, run_manager) -> List[Document]:
        scores = self.get_scores(_jieba_tokenize(query))
        top_n = np.argsort(scores)[::-1][: self.k]
        return [self.docs[i] for i in top_n]


def convert_bm25_to_inverted(old: BM25Retriever, progress_every: int = 20000) -> InvertedBM25Retriever:
    """从 BM25Retriever 转换：复用分词与统计量，不重新jieba。

    仅把 doc_freqs(文档→{词:tf}) 重排为 postings(词→(ids,tfs))，
    norm 用原表达式预计算，保证查询时逐元素浮点结果与原实现相同。
    """
    v = old.vectorizer
    buckets = {}
    n = len(v.doc_freqs)
    for did, freq in enumerate(v.doc_freqs):
        for term, tf in freq.items():
            if term in buckets:
                buckets[term].append((did, tf))
            else:
                buckets[term] = [(did, tf)]
        if progress_every and (did + 1) % progress_every == 0:
            print(f"convert progress {did + 1}/{n}", flush=True)
    postings = {
        t: (np.array([p[0] for p in lst], dtype=np.int32),
            np.array([p[1] for p in lst], dtype=np.int32))
        for t, lst in buckets.items()
    }
    doc_len = np.array(v.doc_len)
    norm = v.k1 * (1 - v.b + v.b * doc_len / v.avgdl)
    return InvertedBM25Retriever(
        postings=postings, idf=v.idf, doc_len=doc_len, norm=norm,
        avgdl=v.avgdl, k1=v.k1, b=v.b, docs=old.docs, k=old.k,
    )
