"""
医疗问答RAG系统配置文件（改自 hr_compliance_rag/config.py，模型配置沿用）
"""

from dataclasses import asdict, dataclass
from typing import Dict, Any


@dataclass
class MedicalConfig:
    """医疗智能助手RAG系统配置类"""

    # 路径配置
    # 旧：raw_data_path/laws_md_path 双路径（法规JSON+Markdown），QA对单一jsonl即可
    data_path: str = "../Huatuo-Lite/format_data.jsonl"  # 华佗QA对数据
    index_save_path: str = "./vector_index"              # 向量索引持久化目录

    # 检索后端（批次一~三）：专用向量库 + 分科室路由
    vector_backend: str = "faiss"   # "faiss"（旧全库混合检索）| "qdrant"（分科室Qdrant+兜底）
    clean_data_path: str = "../Huatuo-Lite/format_data_clean.jsonl"    # 清洗管线产物（qdrant 后端读此文件）
    clean_embedding_path: str = "../Huatuo-Lite/clean_embeddings.npz"  # 清洗后问题向量（入库复用）
    qdrant_path: str = "./qdrant_db"  # Qdrant 本地嵌入式库目录（collection + BM25 pkl）
    near_dup_cosine_threshold: float = 0.95  # 近似去重：问题向量余弦相似度下限（清洗管线）
    # Qdrant 向量相似度换算为 1-cos 后喂闸门（越小越相关），与旧 FAISS L2² 阈值不同量纲。
    # 以下为临时值（≈旧 0.55 的一半量纲），需评测扫参标定（scripts/eval_threshold_sweep.py）
    qdrant_dist_confidence_threshold: float = 0.28

    # 模型配置（沿用现有项目）
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "deepseek-flash-2"

    # 检索配置
    top_k: int = 5          # 最终返回的参考QA数量
    retriever_k: int = 10   # 单路(向量/BM25)召回候选数，供RRF融合
    # 置信度闸门（双信号 OR）：top-1 rrf 共识分 >= rrf 阈值，或 向量最近邻 L2 距离 <= dist 阈值，即放行。
    # 单信号各有盲区：rrf 对高频话题误杀（两路各推正确文档、共识分仅 0.0169，如"感冒 治疗 方法"）；
    # dist 对关键词形态无区分度（扫参：证据正确/错误的距离中位 0.470/0.466，几乎重合）。
    # OR 组合扫参（300Q×5 形态）：整体正确率 75.5%→82.6%，误杀 10.1%→2.9%，漏网 6.2%→10.9%。
    rrf_confidence_threshold: float = 0.028   # rrf 共识分下限（两路前 10 共识）
    dist_confidence_threshold: float = 0.55   # 向量最近邻 L2 距离上限（越小越可靠）

    # 生成配置（沿用现有项目）
    temperature: float = 0.2
    # deepseek-flash-2 为推理模型：报告卡等复杂 prompt 会先花 token 思考再输出文本，
    # 2048 预算会被推理全部吃掉（finish_reason=length、text 为空），须留足推理+输出余量
    max_tokens: int = 8192

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'MedicalConfig':
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = MedicalConfig()