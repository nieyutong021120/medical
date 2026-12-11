"""
循环引擎（Batch A 循环与工具）：功能模板 + 决策-执行-反馈循环 + 终结判定。

设计要点：
- 引擎不含医学逻辑，按功能模板 FeatureSpec（决策 prompt + 工具集 + 轮数预算 + 兜底动作）驱动；
  新增功能 = 新增 FeatureSpec + 注册工具，引擎零改动。
- 每轮 = 1 次 LLM 调用。模型调用工具 = 继续执行；不再调用 = 宣告终结；
  终结型工具由工具定义声明 action（终结动作）与 valid（载荷有效性校验），
  执行成功且载荷有效即终结（如 ask_clarification→clarify、propose_record_write→propose_record）。
- LLM 自由文本不作医学回答：医疗回答永远由外层基于检索证据生成（防幻觉）。
- 检索空结果不回退快速路径：空观察反馈给 LLM，由它决定换词重搜还是追问（用户确认）。
- 事件：decision/tool_call/terminate 经 sink 落线程事件流（审计/断点重放）；
  tool 事件同时 yield 给上层透传 SSE（前端展示工具轨迹，由后端落库避免双写）。
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Callable, List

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
    """功能模板：决策 prompt + 工具集 + 轮数预算 + 循环自然终结的兜底动作。
    新增功能 = 新增一个 spec + 注册工具，引擎零改动。"""
    name: str                  # 功能名（对应前端入口与 threads.type）
    system_prompt: str         # 该功能的决策提示词
    tools: List[str] = field(default_factory=list)
    max_iterations: int = 2    # 决策轮数预算（每轮 1 次 LLM 调用）
    fallback: Callable = None  # 循环自然终结（无终结工具触发）时按 RunContext 定动作；默认 有检索证据→answer，否则 clarify


def _inquiry_fallback(ctx) -> str:
    return "answer" if ctx.chunks else "clarify"


INQUIRY_SPEC = FeatureSpec(
    name="inquiry",
    system_prompt=INQUIRY_SYSTEM_PROMPT,
    tools=["search_medical_qa", "ask_clarification", "reject"],
    max_iterations=2,
    fallback=_inquiry_fallback,
)

FEATURE_SPECS = {"inquiry": INQUIRY_SPEC}


# ------------------------------------------------------------------ #
def register_inquiry_tools(registry: ToolRegistry, retrieval, default_top_k: int = 5):
    """注册通用问答工具：检索（非终结）/ 澄清（终结）/ 拒答（终结）。"""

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
        action="clarify",
        valid=lambda ctx: bool(ctx.clarification),
        build=build_clarify,
    ))
    registry.register(Tool(
        name="reject",
        description="当用户输入与医疗健康无关，或要求诊断、开处方等超出能力范围时调用，拒绝回答。"
                    "reason 为简短原因（不超过 30 字）。",
        terminal=True,
        action="reject",
        build=build_reject,
    ))


# ------------------------------------------------------------------ #
# 健康档案管理功能（Batch C）：抽取→审批→落库→查询，动作类写入走审批协议

RECORD_SYSTEM_PROMPT = """你是医疗健康助手的决策核心，负责"健康档案管理"功能。用户在此功能中告知自己的健康信息，或查询档案中已记录的内容。

决策选项：
1. 记录写入：用户主动陈述健康信息（疾病史、用药、过敏史、手术史、生活习惯等）时，调用 propose_record_write 提出写入申请。写入需经用户确认，不会自动落库。
2. 档案查询：用户询问档案中已有的内容（如"我吃的什么药""我有什么过敏史"）时，调用 query_record 按关键词查询；查询结果足以回答用户后，停止调用工具。
3. 澄清反问：用户的陈述缺少关键信息、无法形成有效档案条目（如"我血压有点高"没说具体数值或是否确诊）时，调用 ask_clarification 提出一个最关键的澄清问题，一次只问一个信息点。
4. 越界拒答：用户输入与健康档案无关（闲聊等），或属于医疗咨询（如"高血压怎么治""我头疼怎么办"——这类问题请用户到健康问询功能提问）时，调用 reject 拒绝。

你有四个工具：
1. propose_record_write：提出档案写入申请。entries_json 为 JSON 数组字符串，每条 {"item": 类别, "value": 内容}。
2. query_record：按关键词查询用户档案。keyword 为检索词（如"用药""过敏史"），返回档案中匹配的记录。
3. ask_clarification：向用户提出一个最关键的澄清问题（一句话、一个问号，不罗列选项清单）。调用后本轮立即结束。
4. reject：拒绝回答。reason 为简短原因（不超过 30 字）。

抽取与安全规则（必须严格遵守）：
- 条目内容必须逐字来自用户原话，严禁推断、补充或改写用户没有说过的信息；疾病名、药名、数值必须与用户原话一致。
- item 从以下类别中选一个：疾病史/用药/过敏史/手术史/家族史/生活习惯/其他。
- 一条陈述可拆成多条条目；与健康无关的内容不得抽取为条目；用户明确否认的病史（如"我没有高血压"）也按原话记录。
- 用户同一条消息里陈述了多条健康信息时，一次性全部提出，不要分多次提议。
- 查询结果已显示的内容，不要再提议重复写入。
- 查询后若结果足以回答用户问题，就停止调用工具；只依据档案记录回答，严禁凭档案外的知识做医学推断。
- 你最多有 {max_iterations} 轮决策机会，请节约使用。"""

RECORD_ITEM_CATEGORIES = ["疾病史", "用药", "过敏史", "手术史", "家族史", "生活习惯", "其他"]

RECORD_REJECT_ANSWER = (
    "这里是健康档案管理功能，我可以帮您记录病史、用药、过敏史、手术史等健康信息，"
    "也可以查询您档案中已有的内容。医疗咨询类问题请切换到左侧「健康问询」功能提问。"
)
RECORD_GUIDE_ANSWER = (
    "您的档案中暂时没有找到相关内容。您可以直接告诉我健康信息（如病史、用药、过敏史），"
    "我会帮您整理记录并请您确认。"
)
RECORD_PROPOSAL_TEXT = "请确认是否将以下内容写入您的健康档案："


def format_record_answer(entries: list) -> str:
    """档案查询回答（确定性拼装，零 LLM 调用）：只陈述档案已有条目，不做任何医学推断。"""
    lines = ["根据您的健康档案："]
    for e in entries:
        lines.append(f"· {e.get('item', '')}：{e.get('value', '')}")
    return "\n".join(lines)


def _record_fallback(ctx) -> str:
    return "record_answer" if ctx.record_entries else "record_guide"


RECORD_SPEC = FeatureSpec(
    name="record",
    system_prompt=RECORD_SYSTEM_PROMPT,
    tools=["query_record", "propose_record_write", "ask_clarification", "reject"],
    max_iterations=2,
    fallback=_record_fallback,
)

FEATURE_SPECS["record"] = RECORD_SPEC


def register_record_tools(registry: ToolRegistry):
    """注册健康档案工具：查询（非终结）/ 写入提议（终结，产出审批待用户确认）。"""

    def build_query(ctx: RunContext):
        def query_record(keyword: str) -> str:
            kw = (keyword or "").strip()
            if not kw:
                return "错误：keyword 不能为空，请给出查询关键词（如\"用药\"\"过敏史\"）。"
            provider = (ctx.record_provider or {})
            query_fn = provider.get("query_records")
            if not query_fn:
                return "错误：当前环境未提供档案查询能力。"
            entries = query_fn(kw) or []
            ctx.record_entries = entries
            ctx.record_queried = True
            if not entries:
                return f"档案中没有与\"{kw}\"匹配的记录。"
            lines = [f"[{i + 1}] {e['item']}：{e['value']}" for i, e in enumerate(entries)]
            return "档案匹配记录：\n" + "\n".join(lines)
        return query_record

    def build_propose(ctx: RunContext):
        def propose_record_write(entries_json: str) -> str:
            try:
                entries = json.loads(entries_json or "[]")
            except json.JSONDecodeError:
                return "错误：entries_json 不是合法 JSON，请重新输出 JSON 数组字符串。"
            if not isinstance(entries, list) or not entries:
                return "错误：entries 必须是非空 JSON 数组，格式 [{\"item\":\"疾病史\",\"value\":\"高血压\"}]。"
            norm = []
            for e in entries:
                if not isinstance(e, dict):
                    return "错误：entries 中每项必须是 {\"item\":…,\"value\":…} 对象，请重新输出。"
                item = str(e.get("item", "")).strip()
                value = str(e.get("value", "")).strip()
                if not item or not value:
                    return "错误：item 和 value 均不能为空，请重新输出。"
                if item not in RECORD_ITEM_CATEGORIES:
                    return (f"错误：item 必须是 {RECORD_ITEM_CATEGORIES} 之一"
                            f"（收到\"{item}\"），请重新输出。")
                norm.append({"item": item, "value": value})
            provider = (ctx.record_provider or {})
            create_fn = provider.get("create_approval")
            if not create_fn:
                return "错误：当前环境未提供审批创建能力。"
            summary = "、".join(f"{e['value']}（{e['item']}）" for e in norm)
            ctx.proposal = create_fn(norm, summary)
            return "档案写入申请已创建，等待用户确认。"
        return propose_record_write

    registry.register(Tool(
        name="query_record",
        description="按关键词查询用户健康档案中的已有记录。keyword 为检索词（如\"用药\"\"过敏史\"），"
                    "返回档案中匹配的条目；查到记录后即可停止调用工具，由系统基于档案作答。",
        terminal=False,
        build=build_query,
    ))
    registry.register(Tool(
        name="propose_record_write",
        description="提出档案写入申请（需用户确认后才真正写入，不会自动落库）。"
                    "entries_json 为 JSON 数组字符串，每条 {\"item\": 类别, \"value\": 内容}；"
                    "item 只能是 疾病史/用药/过敏史/手术史/家族史/生活习惯/其他；"
                    "value 必须逐字来自用户原话。调用后本轮立即结束。",
        terminal=True,
        action="propose_record",
        valid=lambda ctx: bool(ctx.proposal),
        build=build_propose,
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

    # ------------------------------------------------------------------ #
    def run(self, spec: FeatureSpec, question: str, history: List[dict] = None,
            prior_clarification: str = None, sink: Callable = None, ctx_extra: dict = None):
        """生成器：
          途中 yield {"_event":"tool","name":…,"args":…}（供 SSE 透传；后端据此落库，避免双写）
          末尾 yield {"_event":"loop_result","action":…,
                      "chunks":[…],"rewritten":…,"clarification":…,"reject_reason":…,
                      "record_entries":[…],"proposal":{…}}
        sink：事件回调（decision/tool_call/terminate 落线程事件流）。
        prior_clarification：上一轮追问内容（线程挂起恢复时注入）。
        ctx_extra：per-run 私有状态扩展（如档案工具的 per-request 回调，防并发串扰）。"""
        ctx = RunContext(question=question, history=history or [], **(ctx_extra or {}))
        bound = self.registry.bind(spec.tools, ctx)
        llm_with_tools = self.llm.bind_tools(list(bound.values()))
        # 用 replace 而非 str.format：功能模板常含 JSON 示例花括号（如 {"item":…}），format 会误当占位符抛 KeyError
        system_content = spec.system_prompt.replace("{max_iterations}", str(spec.max_iterations))
        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=self._user_content(question, history, prior_clarification)),
        ]

        def emit(kind: str, **payload):
            if sink is None:
                return
            sink({"kind": kind, "text": None, "payload": payload})

        def result_of(action: str, reason: str):
            return {"_event": "loop_result", "action": action, "chunks": ctx.chunks,
                    "rewritten": ctx.rewritten or question,
                    "clarification": ctx.clarification,
                    "reject_reason": ctx.reject_reason,
                    "record_entries": ctx.record_entries, "proposal": ctx.proposal,
                    "reason": reason}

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
                # 终结判定：终结型工具执行成功且载荷有效 → 按工具声明的动作终结
                tool_def = self.registry.get(name)
                action = None
                if tool_def and tool_def.terminal and tool_def.action:
                    if tool_def.valid is None or tool_def.valid(ctx):
                        action = tool_def.action
                if action:
                    emit("terminate", action=action, reason="terminal_tool")
                    yield result_of(action, "terminal_tool")
                    return

        # 终结判定（循环自然结束）：按功能模板的兜底规则定动作
        # （问询：有证据→作答，无→兜底澄清；档案：查到条目→档案作答，否则引导）
        action = (spec.fallback(ctx) if spec.fallback
                  else ("answer" if ctx.chunks else "clarify"))
        emit("terminate", action=action,
             reason="no_tool_calls" if no_calls else "budget_exhausted")
        yield result_of(action, "no_tool_calls" if no_calls else "budget_exhausted")
