"""交叉编码器精排模块（bge-reranker-base）

RRF 融合给出候选清单后，用 bge-reranker 对 (query, 候选问题文本) 逐对打分重排：
- 惰性加载：首次调用才加载模型（CPU 推理，约 1GB），只建库不检索的脚本零开销
- 分数 = sigmoid(logits)（bge-reranker 官方用法），写入 metadata["rerank_score"]，越大越相关
- 模型从本地 HF 缓存加载，HF_HUB_OFFLINE=1 由调用方环境保证（脚本侧已设置）
"""

from typing import List

import numpy as np
from langchain_core.documents import Document


class RerankModule:
    """bge-reranker 精排：输入 RRF 融合后的候选，输出按交叉编码分数降序的新列表。"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(self, query: str, docs: List[Document]) -> List[Document]:
        if len(docs) <= 1:
            return list(docs)
        model = self._ensure_model()
        pairs = [(query, d.page_content) for d in docs]
        logits = model.predict(pairs)
        if hasattr(logits, "numpy"):  # 兼容返回 torch tensor 的旧版本
            logits = logits.numpy()
        scores = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float32)))
        out = []
        for i in np.argsort(scores)[::-1]:
            doc = docs[int(i)]
            doc.metadata["rerank_score"] = round(float(scores[int(i)]), 6)
            out.append(doc)
        return out
