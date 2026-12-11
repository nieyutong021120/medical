"""
科室判定器（方案2：检索前先定科室）：LLM 分类 + 枚举约束 + LRU 缓存

- 复用主链路 LLM（ChatOpenAI 兼容端点，思考关闭），temperature=0；
- prompt 约束输出必须落在 16 科室枚举内；解析取"输出中包含的第一个科室名"；
- 分类结果按问题文本 LRU 缓存（FAQ 长尾分布，热点问题省掉 LLM 调用）；
- LLM 异常/解析失败一律回退"其他"（catch-all collection，不阻断检索）。
"""

import logging
import os
from collections import OrderedDict

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from .ingestion import IngestionModule

logger = logging.getLogger(__name__)

DEPARTMENTS = IngestionModule.get_supported_departments()

CLASSIFY_PROMPT = (
    "你是医疗问诊分诊助手。判断用户问题最可能属于哪个科室，"
    "只能从以下科室中选择一个输出：\n"
    + "、".join(DEPARTMENTS)
    + "\n\n只输出科室名称本身，不要输出任何解释、标点或其他文字。\n"
    "用户问题：{question}"
)

CACHE_KEY_MAX = 200


class DepartmentRouter:
    """LLM 科室分类器（枚举约束输出 + LRU 缓存 + 异常回退'其他'）。"""

    def __init__(self, model_name: str = "deepseek-flash-2", temperature: float = 0.0,
                 cache_size: int = 4096):
        api_key = os.getenv("API_KEY")
        if not api_key:
            raise ValueError("请设置 API_KEY 环境变量")
        logger.info(f"正在初始化科室判定LLM: {model_name}")
        self.llm = ChatOpenAI(
            model=model_name,
            base_url=os.getenv("API_BASE_URL", "https://api.llm.ustc.edu.cn/v1"),
            api_key=api_key,
            temperature=temperature,
            max_tokens=256,
            max_retries=2,
            # 推理模型思考会吃掉 max_tokens 预算（同 generation.setup_llm）
            extra_body={"chat_template_kwargs": {"thinking": False}},
        )
        self._cache: OrderedDict = OrderedDict()
        self.cache_size = cache_size

    def classify(self, question: str) -> str:
        key = (question or "").strip()[:CACHE_KEY_MAX]
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        dept = "其他"
        try:
            out = self.llm.invoke(
                [HumanMessage(content=CLASSIFY_PROMPT.format(question=key))])
            dept = self._parse(str(out.content or ""))
        except Exception as e:
            logger.warning(f"科室判定失败({e})，回退'其他'")
        self._cache[key] = dept
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return dept

    @staticmethod
    def _parse(text: str) -> str:
        for d in DEPARTMENTS:
            if d in text:
                return d
        return "其他"
