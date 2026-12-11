"""
生成集成模块 - 医疗问答生成（改自 hr_compliance_rag/kb_modules/generation.py）

旧：法条上下文+角色视角+回答末尾拼接依据条款。现改为：
- 上下文为检索到的参考QA对（患者问题+医生回答+科室+评分）
- 溯源不再拼进answer文本，由后端以结构化sources返回，前端渲染卡片
- 免责声明仍由代码确定性提供（DISCLAIMER常量），不依赖LLM自觉
- 安全约束：不做确定性诊断、不给处方剂量、建议就医
- 记忆体系：用户健康档案摘要经 memory 参数注入 prompt，实现个性化作答（医学结论仍以检索证据为准）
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
    def _memory_block(self, memory) -> str:
        """用户健康档案摘要（记忆体系）：注入生成 prompt，支持个性化作答；无档案返回空串。"""
        if not memory:
            return ""
        lines = [f"· {e.get('item', '')}：{e.get('value', '')}" for e in memory]
        return "用户健康档案（已登记条目，可结合做个性化）:\n" + "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ #
    def _proposal_block(self, proposal) -> str:
        """提案路由（档案写入/用药提醒）提示块：回答随确认卡并行下发时注入；无提案返回空串。"""
        if not proposal:
            return ""
        return ("[背景] 系统已根据用户刚才的话整理出待确认申请（确认卡片随本回答一并展示，"
                "用户点卡片确认后生效）。请在回答中简短、自然地提示用户留意并确认下方卡片；"
                "严禁声称系统无法设置提醒或记录。\n")

    # ------------------------------------------------------------------ #
    def _answer_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_template("""
你是一位专业、严谨、有同理心的医疗健康助手。请严格依据下方检索到的参考问答回答用户问题。

{history_block}{memory_block}{proposal_block}
用户问题: {question}

检索到的参考问答:
{context}

要求:
- 综合参考问答给出通俗、有条理的回答，可分点说明
- 不得编造参考问答之外的医学结论；参考未覆盖的部分如实说明"现有参考资料未涉及"
- 不做确定性诊断（如"你患的就是XX病"），不给出处方药的具体剂量用法
- 不得由用户提到的药物反推其患有某种疾病（如用户只说在吃降压药，不得表述为"您的高血压"），除非用户明确说过
- 用户健康档案（如有）可结合进回答做个性化（如"结合您档案中的高血压史"）；但不得声称档案中未记载的信息已登记在档案中，医学结论仍须来自参考问答
- 急救提醒必须一字不改地使用固定句式："如出现剧烈胸痛、呼吸困难、意识障碍、大量出血等急重表现，请立即就医或拨打120"；不得改写或增删该句式中的症状，也不得把参考问答中未提及的疾病与急重症状建立联系
- 回答结尾必须（不允许省略）使用固定收尾句："建议您必要时到XX科就诊，由医生进一步评估"（XX 填写参考问答支持的科室名，无明确科室时写"相应科室"）
- 不要提及"参考1/参考2"等编号，直接组织成自然回答

回答:""")

    def _chain(self, context: str, history_block: str = "", memory_block: str = "",
               proposal_block: str = ""):
        return (
            # 旧：{"question": RunnablePassthrough(), "context": lambda _: context}（无历史变量）
            {"question": RunnablePassthrough(), "context": lambda _: context,
             "history_block": lambda _: history_block,
             "memory_block": lambda _: memory_block,
             "proposal_block": lambda _: proposal_block}
            | self._answer_prompt() | self.llm | StrOutputParser()
        )

    def generate_answer(self, query: str, chunks: List[Document], history=None,
                        memory=None, proposal=None) -> str:
        # 旧：answer + _build_citations(chunks) + DISCLAIMER（溯源改为结构化sources由后端返回）
        # 旧：return self._chain(self._build_context(chunks)).invoke(query)（单轮）
        return self._chain(self._build_context(chunks),
                           self._history_block(history),
                           self._memory_block(memory),
                           self._proposal_block(proposal)).invoke(query)

    def generate_answer_stream(self, query: str, chunks: List[Document], history=None,
                               memory=None, proposal=None):
        # 旧：for chunk in self._chain(self._build_context(chunks)).stream(query)（单轮）
        for chunk in self._chain(self._build_context(chunks),
                                 self._history_block(history),
                                 self._memory_block(memory),
                                 self._proposal_block(proposal)).stream(query):
            yield chunk

    # ------------------------------------------------------------------ #
    def _proposal_prompt(self) -> ChatPromptTemplate:
        """提案类路由（档案写入/用药提醒）的确认引导回复 prompt。"""
        return ChatPromptTemplate.from_template("""
你是医疗健康助手的回复生成器。用户刚才的输入已被系统识别为可执行动作，并整理成待确认条目（条目显示在确认卡片上，由用户点卡片按钮确认）。请生成一句简短、自然、友好的确认引导回复。

动作类型: {kind_text}
用户输入: {question}
待确认条目: {entries_text}

要求:
- 先自然确认你理解了用户的话，可简要复述关键信息
- 再说明接下来会发生什么（{kind_text}），引导用户查看下方卡片并确认
- 1~2 句话，不超过 60 字
- 严禁提供任何医学建议、诊断、治疗或用药指导；严禁补充用户没有说过的信息

回复:""")

    def generate_proposal_reply(self, kind: str, question: str, entries: list) -> str:
        """生成提案确认引导回复。kind: record（写入档案）/ medication（设置用药提醒）。"""
        kind_text = "将条目写入健康档案" if kind == "record" else "设置用药提醒"
        entries_text = "、".join(
            f"{e.get('item', '')}:{e.get('value', '')}" for e in (entries or []))
        prompt = self._proposal_prompt()
        return (prompt | self.llm | StrOutputParser()).invoke({
            "kind_text": kind_text,
            "question": question,
            "entries_text": entries_text,
        })