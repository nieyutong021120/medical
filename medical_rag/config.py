"""
医疗问答RAG系统配置文件
"""

from dataclasses import asdict, dataclass
from typing import Dict, Any


@dataclass
class MedicalConfig:
    """医疗智能助手RAG系统配置类"""

    # 路径配置
    clean_data_path: str = "../Huatuo-Lite/format_data_clean.jsonl"    # 清洗管线产物（入库数据源）
    clean_embedding_path: str = "../Huatuo-Lite/clean_embeddings.npz"  # 清洗后问题向量（入库复用）
    qdrant_path: str = "./qdrant_db"  # Qdrant 本地嵌入式库目录（collection + BM25 pkl）
    near_dup_cosine_threshold: float = 0.95  # 近似去重：问题向量余弦相似度下限（清洗管线）

    # 模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "deepseek-flash-2"

    # 检索配置
    top_k: int = 5          # 最终返回的参考QA数量
    retriever_k: int = 10   # 单路(向量/BM25)召回候选数，供RRF融合
    # 置信度闸门（双信号 OR）：top-1 rrf 共识分 >= rrf 阈值，或 向量最近邻距离(1-cos) <= dist 阈值，即放行。
    # 单信号各有盲区：rrf 对高频话题误杀（两路各推正确文档、共识分低）；dist 对关键词形态无区分度。
    rrf_confidence_threshold: float = 0.028   # rrf 共识分下限（两路前 10 共识）
    dist_confidence_threshold: float = 0.28   # 向量最近邻 1-cos 距离上限（临时值，需评测扫参标定）

    # 生成配置
    temperature: float = 0.2
    # deepseek-flash-2 为推理模型：审批卡等复杂 prompt 会先花 token 思考再输出文本，
    # 2048 预算会被推理全部吃掉（finish_reason=length、text 为空），须留足推理+输出余量
    max_tokens: int = 8192

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'MedicalConfig':
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = MedicalConfig()
