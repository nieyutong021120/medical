"""
循环引擎（Batch A 循环与工具）：功能模板 + 决策-执行-反馈循环 + 终结判定。

设计要点：
- 引擎不含医学逻辑，按功能模板 FeatureSpec（决策 prompt + 工具集 + 轮数预算）驱动；
  新增功能 = 新增 FeatureSpec + 注册工具，引擎零改动。
- 每轮 = 1 次 LLM 调用。模型调用工具 = 继续执行；不再调用 = 宣告终结；
  终结型工具（ask_clarification/reject）执行且载荷有效即终结。
- LLM 自由文本不作医学回答：医疗回答永远由外层基于检索证据生成（防幻觉）。
- 检索空结果不回退快速路径：空观察反馈给 LLM，由它决定换词重搜还是追问（用户确认）。
- 事件：decision/tool_call/terminate 经 sink 落线程事件流（审计/断点重放）；
  tool 事件同时 yield 给上层透传 SSE（前端展示工具轨迹，由后端落库避免双写）。
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from .harness import RunContext, Tool, ToolRegistry, summarize_chunks

logger = logging.getLogger(__name__)

INQUIRY_SYSTEM_PROMPT = """你是医疗健康助手的决策核心，负责"健康问询"功能。你对用户输入做出决策，并通过调用工具执行：

决策选项：
1. 快速问答：用户问题明确（含具体症状/疾病/药品），调用 search_medical_qa 检索；检索结果足以支撑回答后停止调用工具，系统会基于检索结果生成最终回答。
2. 澄清反问：用户问题缺少关键信息（症状部位、持续时间、诱因、伴随症状）时，调用 ask_clarification 提出一个最关键的澄清问题，调用后本轮结束。
3. 越界拒答：用户输入与医疗健康无关（闲聊、天气、写诗、编程等），或要求诊断、开处方等超出你能力范围时，调用 reject 拒绝。

你有三个工具：
1. search_medical_qa：检索医疗问答知识库。凡需要给出医疗回答，必须先检索，严禁凭自身知识直接回答医学问题。
2. ask_clarification：向用户提出一个最关键的澄清问题。一次只问一个信息点（一句话、一个问号），即使缺失多个信息也只问你当前最需要的那一个；禁止在同一个反问中罗列多个问题、多个信息点或选项清单。语气友好。调用后本轮立即结束。
3. reject：拒绝回答。reason 为简短原因（不超过 30 字）。

决策规则：
- 结合对话历史理解当前问题；传给 search_medical_qa 的 query 必须自包含、使用规范医学词汇。
- 若一句话同时包含身体不适/医疗诉求和其他请求（如问天气、写东西），优先按医疗意图处理（医疗安全优先）；仅当整句核心任务与医疗健康无关且不含求助症状时，才调用 reject。
- 若当前问题是对你上一轮澄清追问的补充回答（结合对话历史判断，如只回答"阵发性，早上明显"），应直接检索作答，不要再追问。
- 若用户对上一轮澄清追问的回复仍然模糊、未提供新的有效信息（如"说不好""反正就是不舒服""都有点吧"），不得替用户假定任何具体症状或疾病来检索作答；应再次调用 ask_clarification 追问最关键的一个信息点（仍然一次只问一个问题）。
- 检索结果返回后，若足以支撑回答，就不要再调用任何工具；仅当结果明显不相关时才换关键词再检索一次。
- 检索无结果时，可换关键词重试一次，或转向 ask_clarification，不要直接放弃。
- 你最多有 {max_iterations} 轮决策机会，请节约使用。"""


@dataclass
class FeatureSpec:
    """功能模板：决策 prompt + 工具集 + 轮数预算。新增功能 = 新增一个 spec 注册工具。"""
    name: str                  # 功能名（对应前端入口与 threads.type）
    system_prompt: str         # 该功能的决策提示词
    tools: List[str] = field(default_factory=list)
    max_iterations: int = 2    # 决策轮数预算（每轮 1 次 LLM 调用）


INQUIRY_SPEC = FeatureSpec(
    name="inquiry",
    system_prompt=INQUIRY_SYSTEM_PROMPT,
    tools=["search_medical_qa", "ask_clarification", "reject"],
    max_iterations=2,
)

REPORT_SYSTEM_PROMPT = """你是医疗健康助手的决策核心，负责"体检报告分析"功能。输入包含[体检报告解析结果]（系统规则库确定性解析出的条目与异常标记）、[报告原文]，可能包含[用户补充说明]。

决策选项：
1. 检索作答：针对标记为偏高/偏低/阳性的异常项目，调用 search_medical_qa 检索相关知识。query 使用规范医学词汇，一次调用可包含多个相关项目（如"转氨酶升高 原因 建议"）；检索证据足以支撑解读后停止调用工具，系统将基于证据生成报告解读卡。
2. 澄清反问：解析结果缺少关键信息、或用户补充说明含义不清导致无法有效解读时，调用 ask_clarification 提出一个澄清问题（一次只问一个信息点、一句话；禁止罗列多个问题），调用后本轮结束。
3. 越界拒答：上传内容不是体检/检验报告（如普通文档、处方、小说），或用户要求诊断、开处方时，调用 reject 拒绝。

决策规则：
- 只检索标记异常的项目；正常项目不需要检索，不要浪费检索次数。
- 异常项目较多时，优先检索异常程度高（数值偏离大）或临床意义大的项目，不必逐个检索。
- 若当前输入是对上一轮解读的追问（结合对话历史判断），直接针对追问内容检索作答，不要再重复解读全部项目。
- 若用户对上一轮澄清追问的回复仍然模糊、未提供新的有效信息，不得替用户假定报告内容或异常项目；应再次调用 ask_clarification 追问最关键的一点（仍然一次只问一个问题）。
- 检索结果足以支撑解读后立即停止调用工具；结果明显不相关时可换关键词再检索一次。
- 你最多有 {max_iterations} 轮决策机会，请节约使用。"""

REPORT_SPEC = FeatureSpec(
    name="report",
    system_prompt=REPORT_SYSTEM_PROMPT,
    tools=["search_medical_qa", "ask_clarification", "reject"],
    max_iterations=2,
)

FEATURE_SPECS = {"inquiry": INQUIRY_SPEC, "report": REPORT_SPEC}


# ------------------------------------------------------------------ #
def register_inquiry_tools(registry: ToolRegistry, retrieval, default_top_k: int = 5):
    """注册通用问答工具：检索（非终结）/ 澄清（终结）/ 拒答（终结）。
    问询与报告分析功能共用同一组工具，决策差异由各自的 FeatureSpec prompt 承载。"""

    def build_search(ctx: RunContext):
        def search_medical_qa(query: str, top_k: int = 5) -> str:
            q = (query or "").strip()
            if not q:
                return "错误：query 不能为空"
            try:
                k = max(1, min(int(top_k or default_top_k), 10))
            except (TypeError, ValueError):
                k = default_top_k
            chunks = retrieval.hybrid_search(q, top_k=k)
            ctx.chunks = chunks
            ctx.rewritten = q
            if not chunks:
                return "未检索到相关问答，请更换关键词重试，或调用 ask_clarification 向用户追问关键信息。"
            return summarize_chunks(chunks)
        return search_medical_qa

    def build_clarify(ctx: RunContext):
        def ask_clarification(question: str) -> str:
            q = (question or "").strip()
            if not q:
                return "错误：question 不能为空，请重新给出澄清问题。"
            ctx.clarification = q
            return "澄清问题已发送给用户，等待用户回复。"
        return ask_clarification

    def build_reject(ctx: RunContext):
        def reject(reason: str) -> str:
            ctx.reject_reason = (reason or "").strip()[:30]
            return "已拒绝回答，本轮结束。"
        return reject

    registry.register(Tool(
        name="search_medical_qa",
        description="检索医疗问答知识库，返回最相关的患者提问与医生回答摘要。"
                    "query 应为自包含的规范医学检索短语（如\"阵发性腹痛 原因\"）；top_k 为返回条数，默认5。",
        terminal=False,
        build=build_search,
    ))
    registry.register(Tool(
        name="ask_clarification",
        description="当用户问题缺少关键信息、无法有效检索时，向用户提出一个澄清问题。"
                    "question 为展示给用户的追问文本；调用后本轮立即结束，等待用户补充。",
        terminal=True,
        build=build_clarify,
    ))
    registry.register(Tool(
        name="reject",
        description="当用户输入与医疗健康无关，或要求诊断、开处方等超出能力范围时调用，拒绝回答。"
                    "reason 为简短原因（不超过 30 字）。",
        terminal=True,
        build=build_reject,
    ))


# ------------------------------------------------------------------ #
class AgentLoop:
    """决策-执行-反馈循环引擎：LLM 决策 → Harness 执行 → 观察反馈 → 继续/终结。"""

    def __init__(self, registry: ToolRegistry, model_name: str = "glm-5.3-flash",
                 temperature: float = 0.2):
        self.registry = registry
        api_key = os.getenv("API_KEY")
        if not api_key:
            raise ValueError("请设置 API_KEY 环境变量")
        logger.info(f"正在初始化循环引擎 LLM: {model_name}")
        self.llm = ChatOpenAI(
            model=model_name,
            base_url=os.getenv("API_BASE_URL", "https://api.llm.ustc.edu.cn/v1"),
            api_key=api_key,
            temperature=temperature,
            max_tokens=1024,
            max_retries=5,
        )
        logger.info("循环引擎 LLM 初始化完成")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _user_content(question: str, history: List[dict], prior_clarification: str) -> str:
        """组装用户消息：prior_clarification 背景 + 对话历史 + 当前问题。"""
        if prior_clarification or history:
            parts = []
            if prior_clarification:
                parts.append(
                    f"[背景] 你上一轮曾向用户追问: {prior_clarification}。用户已补充回答。"
                    f"请先核对追问的关键信息是否已获得，再决定下一步。"
                )
            if history:
                lines = [
                    ("用户" if m["role"] == "user" else "助手") + ": " + m["text"]
                    for m in history
                ]
                parts.append("对话历史:\n" + "\n".join(lines))
            parts.append("当前问题: " + question)
            return "\n\n".join(parts)
        return question

    @staticmethod
    def _terminal_action(name: str, ctx: RunContext) -> Optional[str]:
        """终结型工具的终结动作：载荷无效（如空澄清问题）返回 None，继续循环。"""
        if name == "ask_clarification":
            return "clarify" if ctx.clarification else None
        if name == "reject":
            return "reject"
        return None

    # ------------------------------------------------------------------ #
    def run(self, spec: FeatureSpec, question: str, history: List[dict] = None,
            prior_clarification: str = None, sink: Callable = None):
        """生成器：
          途中 yield {"_event":"tool","name":…,"args":…}（供 SSE 透传；后端据此落库，避免双写）
          末尾 yield {"_event":"loop_result","action":answer|clarify|reject,
                      "chunks":[…],"rewritten":…,"clarification":…,"reject_reason":…}
        sink：事件回调（decision/tool_call/terminate 落线程事件流）。
        prior_clarification：上一轮追问内容（线程挂起恢复时注入）。"""
        ctx = RunContext(question=question, history=history or [])
        bound = self.registry.bind(spec.tools, ctx)
        llm_with_tools = self.llm.bind_tools(list(bound.values()))
        messages = [
            SystemMessage(content=spec.system_prompt.format(max_iterations=spec.max_iterations)),
            HumanMessage(content=self._user_content(question, history, prior_clarification)),
        ]

        def emit(kind: str, **payload):
            if sink is None:
                return
            sink({"kind": kind, "text": None, "payload": payload})

        no_calls = False
        for round_no in range(1, spec.max_iterations + 1):
            logger.info(f"[{spec.name}] 决策轮 {round_no}/{spec.max_iterations}: '{question[:50]}'")
            emit("decision", round=round_no, feature=spec.name)
            ai = llm_with_tools.invoke(messages)
            messages.append(ai)
            calls = ai.tool_calls or []
            if not calls:
                no_calls = True
                break  # LLM 不再调用工具 = 宣告终结
            for tc in calls:
                name, args = tc["name"], (tc.get("args") or {})
                yield {"_event": "tool", "name": name, "args": args}
                emit("tool_call", name=name, args=args)
                result = self.registry.execute(name, args, bound, ctx)   # Harness 统一执行
                messages.append(ToolMessage(content=result.summary, tool_call_id=tc["id"]))
                action = self._terminal_action(name, ctx) if self.registry.is_terminal(name) else None
                if action:
                    emit("terminate", action=action, reason="terminal_tool")
                    yield {"_event": "loop_result", "action": action, "chunks": ctx.chunks,
                           "rewritten": ctx.rewritten or question,
                           "clarification": ctx.clarification,
                           "reject_reason": ctx.reject_reason}
                    return

        # 终结判定：有证据 → 作答；无证据 → 兜底澄清（含"轮数用尽仍有检索结果 → 强制生成"）
        action = "answer" if ctx.chunks else "clarify"
        emit("terminate", action=action,
             reason="no_tool_calls" if no_calls else "budget_exhausted")
        yield {"_event": "loop_result", "action": action, "chunks": ctx.chunks,
               "rewritten": ctx.rewritten or question,
               "clarification": ctx.clarification,
               "reject_reason": ctx.reject_reason}
