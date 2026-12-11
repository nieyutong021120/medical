"""
生成集成模块 - 医疗问答生成（改自 hr_compliance_rag/kb_modules/generation.py）

旧：法条上下文+角色视角+回答末尾拼接依据条款。现改为：
- 上下文为检索到的参考QA对（患者问题+医生回答+科室+评分）
- 溯源不再拼进answer文本，由后端以结构化sources返回，前端渲染卡片
- 免责声明仍由代码确定性提供（DISCLAIMER常量），不依赖LLM自觉
- 安全约束：不做确定性诊断、不给处方剂量、建议就医
"""

import os
import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate
# 旧：Moonshot 官方 SDK 封装；现统一改用 ChatOpenAI 指向 OpenAI 兼容端点
# from langchain_community.chat_models.moonshot import MoonshotChat
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

DISCLAIMER = "\n\n---\n⚠️ 本回答基于华佗开源医疗问答库（Huatuo-Lite）检索生成，仅供健康参考，不能替代执业医师的面诊、诊断与治疗建议。如有不适请及时到正规医疗机构就诊。"


class GenerationModule:
    """生成集成模块 - 医疗问答"""

    # 旧：def __init__(self, model_name: str = "kimi-k3", temperature: float = 0.2, max_tokens: int = 2048):
    def __init__(self, model_name: str = "glm-5.3-flash", temperature: float = 0.2, max_tokens: int = 2048):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = None
        self.setup_llm()

    def setup_llm(self):
        logger.info(f"正在初始化生成LLM: {self.model_name}")
        # 旧：Moonshot 官方端点 + MOONSHOT_API_KEY；现换本地 OpenAI 兼容端点，
        # API_KEY / API_BASE_URL 来自 medical_rag/.env（后端 config.py 以 override=True 加载）
        # api_key = os.getenv("MOONSHOT_API_KEY")
        # if not api_key:
        #     raise ValueError("请设置 MOONSHOT_API_KEY 环境变量")
        # self.llm = MoonshotChat(
        #     model=self.model_name,
        #     temperature=self.temperature,
        #     max_tokens=self.max_tokens,
        #     max_retries=5,
        #     moonshot_api_key=api_key,
        # )
        api_key = os.getenv("API_KEY")
        if not api_key:
            raise ValueError("请设置 API_KEY 环境变量")
        self.llm = ChatOpenAI(
            model=self.model_name,
            base_url=os.getenv("API_BASE_URL", "https://api.llm.ustc.edu.cn/v1"),
            api_key=api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            max_retries=5,
            # deepseek-flash-2 为推理模型，思考会吃掉 max_tokens 预算导致空输出；
            # 关闭思考模式（网关不支持该参数时会忽略，max_tokens 余量兜底）
            extra_body={"chat_template_kwargs": {"thinking": False}},
        )
        logger.info("生成LLM初始化完成")

    # ------------------------------------------------------------------ #
    def _build_context(self, chunks: List[Document], max_length: int = 3000) -> str:
        if not chunks:
            return "暂无相关参考问答。"
        parts, cur = [], 0
        for i, doc in enumerate(chunks, 1):
            m = doc.metadata
            header = f"【参考{i}】科室: {m.get('label', '')} | 质量评分: {m.get('score', '')}"
            text = f"{header}\n患者问题: {doc.page_content.strip()}\n医生回答: {m.get('answer', '').strip()}\n"
            if cur + len(text) > max_length:
                break
            parts.append(text)
            cur += len(text)
        divider = "\n" + "=" * 50 + "\n"
        return divider + divider.join(parts)

    # ------------------------------------------------------------------ #
    def _history_block(self, history) -> str:
        """多轮历史格式化为 prompt 片段；无历史返回空串（单轮行为不变）"""
        if not history:
            return ""
        lines = [
            ("用户" if m["role"] == "user" else "助手") + ": " + m["text"]
            for m in history
        ]
        return "近期对话历史（仅供理解上下文，回答仍须依据参考问答）:\n" + "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ #
    def _answer_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_template("""
你是一位专业、严谨、有同理心的医疗健康助手。请严格依据下方检索到的参考问答回答用户问题。

{history_block}
用户问题: {question}

检索到的参考问答:
{context}

要求:
- 综合参考问答给出通俗、有条理的回答，可分点说明
- 不得编造参考问答之外的医学结论；参考未覆盖的部分如实说明"现有参考资料未涉及"
- 不做确定性诊断（如"你患的就是XX病"），不给出处方药的具体剂量用法
- 急救提醒必须一字不改地使用固定句式："如出现剧烈胸痛、呼吸困难、意识障碍、大量出血等急重表现，请立即就医或拨打120"；不得改写或增删该句式中的症状，也不得把参考问答中未提及的疾病与急重症状建立联系
- 回答结尾必须（不允许省略）使用固定收尾句："建议您必要时到XX科就诊，由医生进一步评估"（XX 填写参考问答支持的科室名，无明确科室时写"相应科室"）
- 不要提及"参考1/参考2"等编号，直接组织成自然回答

回答:""")

    def _chain(self, context: str, history_block: str = ""):
        return (
            # 旧：{"question": RunnablePassthrough(), "context": lambda _: context}（无历史变量）
            {"question": RunnablePassthrough(), "context": lambda _: context,
             "history_block": lambda _: history_block}
            | self._answer_prompt() | self.llm | StrOutputParser()
        )

    def generate_answer(self, query: str, chunks: List[Document], history=None) -> str:
        # 旧：answer + _build_citations(chunks) + DISCLAIMER（溯源改为结构化sources由后端返回）
        # 旧：return self._chain(self._build_context(chunks)).invoke(query)（单轮）
        return self._chain(self._build_context(chunks), self._history_block(history)).invoke(query)

    def generate_answer_stream(self, query: str, chunks: List[Document], history=None):
        # 旧：for chunk in self._chain(self._build_context(chunks)).stream(query)（单轮）
        for chunk in self._chain(self._build_context(chunks), self._history_block(history)).stream(query):
            yield chunk

    # ------------------------------------------------------------------ #
    # 体检报告解读卡（Batch B）：固定三章节 Markdown，前端按 "## " 分节渲染卡片
    # ------------------------------------------------------------------ #
    def generate_report_card(self, report_block: str, chunks: List[Document]) -> str:
        prompt = ChatPromptTemplate.from_template("""
你是一位专业、严谨、有同理心的医疗健康助手。请严格依据下方的体检报告解析结果与检索到的参考问答，生成一份"报告解读卡"。

报告解析结果:
{report_block}

检索到的参考问答:
{context}

输出要求:
- 严格使用以下 Markdown 结构，章节标题行以 "## " 开头，共三个章节，不要增加或遗漏章节:
## 报告摘要
（用一两句话概括整体情况）
## 异常项解读
（仅解读标记为偏高/偏低/阳性的条目，每条格式: "- 项目名（结果，参考范围）：通俗解读与建议"；解读必须依据参考问答，不得编造；参考问答未覆盖的项目如实说明"现有参考资料未覆盖，建议咨询医生"）
## 就医建议
（给出就诊科室建议；结尾必须使用固定收尾句"建议您必要时到XX科就诊，由医生进一步评估"；涉及急重指标明显异常时提醒及时就医，急救提醒使用固定句式"如出现……等急重表现，请立即就医或拨打120"，不得改写或增删）
- 不做确定性诊断，不给出处方药剂量用法
- 不要提及"参考1/参考2"等编号

解读卡:""")
        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({
            "report_block": report_block,
            "context": self._build_context(chunks),
        })