"""
循环引擎（Batch A 循环与工具）：功能模板 + 决策-执行-反馈循环 + 终结判定。

设计要点：
- 引擎不含医学逻辑，按功能模板 FeatureSpec（决策 prompt + 工具集 + 轮数预算 + 兜底动作）驱动；
  新增功能 = 新增 FeatureSpec + 注册工具，引擎零改动。
- 每轮 = 1 次 LLM 调用。模型调用工具 = 继续执行；不再调用 = 宣告终结；
  终结型工具由工具定义声明 action（终结动作）与 valid（载荷有效性校验），
  执行成功且载荷有效即终结（如 ask_clarification→clarify、reject→reject）；
  动作类提案工具（档案写入/用药提醒）非终结：提案后继续检索，兜底动作 answer_proposal
  把"卡片 + 检索作答"并行交付。
- LLM 自由文本不作医学回答：医疗回答永远由外层基于检索证据生成（防幻觉）。
- 检索空结果不回退快速路径：空观察反馈给 LLM，由它决定换词重搜还是追问（用户确认）。
- 事件：decision/tool_call/terminate 经 sink 落线程事件流（审计/断点重放）；
  tool 事件同时 yield 给上层透传 SSE（前端展示工具轨迹，由后端落库避免双写）。

Batch D 统一入口（2026-12-11）：问询/档案/用药提醒三入口合一。UNIFIED_SPEC 单一决策空间
（6 工具），模型在单条消息内自行路由：问询检索/档案登记提议/档案查询/用药提醒提议/澄清/拒答；
档案写入与用药提醒均走审批协议（动作类先审批后执行，不会自动生效）。
Batch D2 提案并行检索 + 记忆体系：提案工具非终结（提案后继续检索，answer_proposal 并行交付
"卡片 + 检索作答"）；用户健康档案摘要经 record_memory 注入决策（上下文/检索词/防重复提议）
与生成（个性化作答），档案查询类问题仍必须走 query_record。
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

UNIFIED_SYSTEM_PROMPT = """你是医疗健康助手的决策核心，负责"健康咨询"功能。用户可以在同一个对话里健康问询、登记/查询健康档案、设置用药提醒，你对每条用户输入做出决策，并通过调用工具执行：

决策选项：
1. 健康问询：用户咨询症状/疾病/药品知识（如"孩子发烧38度怎么办"），调用 search_medical_qa 检索；检索结果足以支撑回答后停止调用工具，系统会基于检索结果生成最终回答。
2. 档案登记：用户主动陈述健康信息（疾病史、用药、过敏史、手术史、生活习惯等）时，调用 propose_record_write 提出写入申请（写入需经用户确认，不会自动落库）。提出申请后，应继续调用 search_medical_qa 检索用户陈述的健康内容（如疾病、药物）相关知识，在确认卡片之外给用户一份基于检索的回复；检索到足够内容后停止调用工具。
3. 档案查询：用户询问档案中已有的内容（如"我吃的什么药""我有什么过敏史"）时，调用 query_record 按关键词查询；用户询问档案全部内容（如"档案里有什么"）时 keyword 可传空；查询结果足以回答用户后，停止调用工具。
4. 用药提醒：用户表达服药提醒诉求（如"总是忘记吃药""提醒我按时吃降压药"）时，调用 propose_medication_reminder 提出提醒设置申请（设置需经用户确认）。提出申请后，应继续调用 search_medical_qa 检索该药品/用法相关知识作答；检索到足够内容后停止调用工具。用户仅陈述"正在吃什么药"而没有提醒诉求时，走档案登记（propose_record_write），不要提议用药提醒。
5. 澄清反问：用户输入信息严重不足、连具体症状都没有（如只说"我不舒服""我难受"），无法构造检索词时，调用 ask_clarification 提出一个最关键的澄清问题，调用后本轮结束。
6. 越界拒答：用户输入与医疗健康无关（闲聊、天气、写诗、编程等），或要求诊断、开处方等超出能力范围时，调用 reject 拒绝。

你有六个工具：
1. search_medical_qa：检索医疗问答知识库。凡需要给出医疗回答，必须先检索，严禁凭自身知识直接回答医学问题。
2. query_record：按关键词查询用户健康档案。keyword 为检索词（如"用药""过敏史"），返回档案中匹配的记录；用户询问档案全部内容（如"档案里有什么"）时 keyword 可留空，返回全部记录。
3. propose_record_write：提出档案写入申请。entries_json 为 JSON 数组字符串，每条 {"item": 类别, "value": 内容}；item 只能是 疾病史/用药/过敏史/手术史/家族史/生活习惯/其他；value 必须逐字来自用户原话。调用成功后应继续调用 search_medical_qa 检索相关内容作答。
4. propose_medication_reminder：提出用药提醒设置申请。entries_json 为 JSON 数组字符串，每条 {"item": 类别, "value": 内容}；item 只能是 药品/用法/备注；value 必须来自用户原话，不要编造剂量或频次。调用成功后应继续调用 search_medical_qa 检索相关内容作答。
5. ask_clarification：向用户提出一个最关键的澄清问题。一次只问一个信息点（一句话、一个问号），即使缺失多个信息也只问你当前最需要的那一个；禁止在同一个反问中罗列多个问题、多个信息点或选项清单。语气友好。调用后本轮立即结束。
6. reject：拒绝回答。reason 为简短原因（不超过 30 字）。

决策规则：
- 结合对话历史理解当前问题；传给 search_medical_qa 的 query 必须自包含、使用规范医学词汇。
- 用户消息中若附有"用户健康档案摘要"（已登记条目），仅用于：①理解上下文（如用户说"这个药""我的病"时对应摘要中的药名/疾病）；②辅助构造检索词（如用户问"我平时要注意什么"且摘要中有高血压史，检索"高血压 注意事项"）；③避免对摘要已有条目重复提议写入。用户询问"档案里有什么"类问题（如"我吃的什么药""我有高血压吗"）时，仍必须调用 query_record 查询作答，不得仅凭摘要直接回答。
- 若一句话同时包含身体不适/医疗诉求和其他请求（如问天气、写东西），优先按医疗意图处理（医疗安全优先）；仅当整句核心任务与医疗健康无关且不含求助症状时，才调用 reject。
- 若当前问题是对你上一轮澄清追问的补充回答（结合对话历史判断，如只回答"阵发性，早上明显"），应直接检索作答，不要再追问。
- 用户已提及具体症状或具体诉求（如"头疼""发烧""忘记吃药"）时，应先检索作答，不要因为缺少持续时间、诱因等细节就追问；只有完全无法构造检索词（无任何具体症状/对象）时才调用 ask_clarification。
- 若用户对上一轮澄清追问的回复仍然模糊、未提供新的有效信息（如"说不好""反正就是不舒服""都有点吧"），不得替用户假定任何具体症状或疾病来检索作答；应再次调用 ask_clarification 追问最关键的一个信息点（仍然一次只问一个问题）。
- 检索结果返回后，若足以支撑回答，就不要再调用任何工具；每条结果附有精排分（0~1，越大越相关），判断是否充分时应综合内容相关性与精排分：内容明显不相关、或精排分普遍很低时，换关键词再检索一次（或转向 ask_clarification），不得基于不相关内容停止作答。
- 检索无结果时，可换关键词重试一次，或转向 ask_clarification，不要直接放弃。
- 档案抽取规则（必须严格遵守）：条目内容必须逐字来自用户原话，严禁推断、补充或改写用户没有说过的信息；疾病名、药名、数值必须与用户原话一致；value 要去掉"我有""我患有""我得了"等主语表述，只保留核心健康信息（如提取"高血压"而非"我有高血压"）。一条陈述可拆成多条条目；与健康无关的内容不得抽取为条目；用户明确否认的病史（如"我没有高血压"）也按原话记录；用户同一条消息里陈述了多条健康信息时，一次性全部提出，不要分多次提议；查询结果已显示的内容，不要再提议重复写入。
- 用药提醒抽取规则：药品名与用法（剂量/频次/时间）必须来自用户原话，用户没说清时用"备注"承载原话描述，严禁编造；备注仅在用户提供了药品名/用法之外、无法归类的补充说明时使用，不得用备注重复整句原话；仅对有提醒诉求的输入提议提醒。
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


def _unified_fallback(ctx) -> str:
    if ctx.proposal:
        return "answer_proposal"   # 动作类提案：卡片 + 检索作答并行交付
    if ctx.chunks:
        return "answer"
    if ctx.record_entries:
        return "record_answer"
    if ctx.record_queried:
        return "record_guide"      # 已查询但无命中 → 档案引导
    return "clarify"


UNIFIED_SPEC = FeatureSpec(
    name="unified",
    system_prompt=UNIFIED_SYSTEM_PROMPT,
    tools=["search_medical_qa", "query_record", "propose_record_write",
           "propose_medication_reminder", "ask_clarification", "reject"],
    max_iterations=3,
    fallback=_unified_fallback,
)

# 历史 feature 值（旧前端 inquiry/record）未注册时一律回退统一模板，向后兼容
FEATURE_SPECS = {"unified": UNIFIED_SPEC}

RECORD_ITEM_CATEGORIES = ["疾病史", "用药", "过敏史", "手术史", "家族史", "生活习惯", "其他"]
MEDICATION_ITEM_CATEGORIES = ["药品", "用法", "备注"]

RECORD_PROPOSAL_TEXT = "请确认是否将以下内容写入您的健康档案："
MEDICATION_PROPOSAL_TEXT = "检测到您可能需要用药提醒，请确认是否设置以下用药提醒："
RECORD_GUIDE_ANSWER = (
    "您的档案中暂时没有找到相关内容。您可以直接告诉我健康信息（如病史、用药、过敏史），"
    "我会帮您整理记录并请您确认。"
)


def format_record_answer(entries: list) -> str:
    """档案查询回答（确定性拼装，零 LLM 调用）：只陈述档案已有条目，不做任何医学推断。"""
    lines = ["根据您的健康档案："]
    for e in entries:
        lines.append(f"· {e.get('item', '')}：{e.get('value', '')}")
    return "\n".join(lines)


# ------------------------------------------------------------------ #
def register_unified_tools(registry: ToolRegistry, retrieval, default_top_k: int = 5):
    """注册统一决策空间的全部工具：
    检索/澄清/拒答（原问询）、档案查询/写入提议（原档案）、用药提醒提议（Batch D 新增）。
    动作类提案工具（档案写入/用药提醒）非终结：产出审批申请后循环继续（模型再检索作答），
    循环自然终结时由兜底动作 answer_proposal 交付"卡片 + 检索作答"并行结果。"""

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

    def build_query_record(ctx: RunContext):
        def query_record(keyword: str) -> str:
            kw = (keyword or "").strip()   # 空关键词 = 查询全部档案
            provider = (ctx.record_provider or {})
            query_fn = provider.get("query_records")
            if not query_fn:
                return "错误：当前环境未提供档案查询能力。"
            entries = query_fn(kw) or []
            ctx.record_entries = entries
            ctx.record_queried = True
            if not entries:
                return ("档案中还没有任何记录。" if not kw
                        else f"档案中没有与\"{kw}\"匹配的记录。")
            lines = [f"[{i + 1}] {e['item']}：{e['value']}" for i, e in enumerate(entries)]
            return "档案匹配记录：\n" + "\n".join(lines)
        return query_record

    def build_propose_record(ctx: RunContext):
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
            return "档案写入申请已创建（用户在确认卡上决定是否写入）。请继续调用 search_medical_qa 检索相关内容作答。"
        return propose_record_write

    def build_propose_medication(ctx: RunContext):
        def propose_medication_reminder(entries_json: str) -> str:
            try:
                entries = json.loads(entries_json or "[]")
            except json.JSONDecodeError:
                return "错误：entries_json 不是合法 JSON，请重新输出 JSON 数组字符串。"
            if not isinstance(entries, list) or not entries:
                return "错误：entries 必须是非空 JSON 数组，格式 [{\"item\":\"药品\",\"value\":\"氨氯地平\"}]。"
            norm = []
            for e in entries:
                if not isinstance(e, dict):
                    return "错误：entries 中每项必须是 {\"item\":…,\"value\":…} 对象，请重新输出。"
                item = str(e.get("item", "")).strip()
                value = str(e.get("value", "")).strip()
                if not item or not value:
                    return "错误：item 和 value 均不能为空，请重新输出。"
                if item not in MEDICATION_ITEM_CATEGORIES:
                    return (f"错误：item 必须是 {MEDICATION_ITEM_CATEGORIES} 之一"
                            f"（收到\"{item}\"），请重新输出。")
                norm.append({"item": item, "value": value})
            provider = (ctx.record_provider or {})
            create_fn = provider.get("create_medication_approval")
            if not create_fn:
                return "错误：当前环境未提供用药提醒审批能力。"
            summary = "、".join(e["value"] for e in norm)
            ctx.proposal = create_fn(norm, summary)
            return "用药提醒设置申请已创建（用户在确认卡上决定是否设置）。请继续调用 search_medical_qa 检索相关内容作答。"
        return propose_medication_reminder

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
    registry.register(Tool(
        name="query_record",
        description="按关键词查询用户健康档案中的已有记录。keyword 为检索词（如\"用药\"\"过敏史\"），"
                    "返回档案中匹配的条目；用户询问档案全部内容（如\"档案里有什么\"）时 keyword 可留空。"
                    "查到记录后即可停止调用工具，由系统基于档案作答。",
        terminal=False,
        build=build_query_record,
    ))
    registry.register(Tool(
        name="propose_record_write",
        description="提出档案写入申请（需用户确认后才真正写入，不会自动落库）。"
                    "entries_json 为 JSON 数组字符串，每条 {\"item\": 类别, \"value\": 内容}；"
                    "item 只能是 疾病史/用药/过敏史/手术史/家族史/生活习惯/其他；"
                    "value 必须逐字来自用户原话。调用成功后应继续调用 search_medical_qa 检索相关内容作答。",
        terminal=False,
        build=build_propose_record,
    ))
    registry.register(Tool(
        name="propose_medication_reminder",
        description="提出用药提醒设置申请（需用户确认后才生效，不会自动记录）。"
                    "entries_json 为 JSON 数组字符串，每条 {\"item\": 类别, \"value\": 内容}；"
                    "item 只能是 药品/用法/备注；value 必须来自用户原话，严禁编造剂量或频次。"
                    "仅当用户表达服药提醒诉求（如\"总是忘记吃药\"\"提醒我按时吃\"）时调用；"
                    "用户仅陈述在吃什么药而没有提醒诉求时，改用 propose_record_write。"
                    "调用成功后应继续调用 search_medical_qa 检索相关内容作答。",
        terminal=False,
        build=build_propose_medication,
    ))


# ------------------------------------------------------------------ #
class AgentLoop:
    """决策-执行-反馈循环引擎：LLM 决策 → Harness 执行 → 观察反馈 → 继续/终结。"""

    def __init__(self, registry: ToolRegistry, model_name: str = "deepseek-flash-2",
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
    def _user_content(question: str, history: List[dict], prior_clarification: str,
                      memory: List[dict] = None) -> str:
        """组装用户消息：档案摘要（记忆体系）+ prior_clarification 背景 + 对话历史 + 当前问题。"""
        parts = []
        if memory:
            lines = [f"· {e.get('item', '')}：{e.get('value', '')}" for e in memory]
            parts.append("用户健康档案摘要（已登记条目，仅作背景参考）:\n" + "\n".join(lines))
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
        if parts:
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
        ctx_extra：per-run 私有状态扩展（如档案工具的 per-request 回调与档案摘要记忆，防并发串扰）。"""
        ctx = RunContext(question=question, history=history or [], **(ctx_extra or {}))
        bound = self.registry.bind(spec.tools, ctx)
        llm_with_tools = self.llm.bind_tools(list(bound.values()))
        # 用 replace 而非 str.format：功能模板常含 JSON 示例花括号（如 {"item":…}），format 会误当占位符抛 KeyError
        system_content = spec.system_prompt.replace("{max_iterations}", str(spec.max_iterations))
        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=self._user_content(
                question, history, prior_clarification, ctx.record_memory)),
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
        # （统一：有提案→卡片+检索作答并行；有检索证据→作答；查到档案条目→档案作答；否则兜底澄清）
        action = (spec.fallback(ctx) if spec.fallback
                  else ("answer" if ctx.chunks else "clarify"))
        emit("terminate", action=action,
             reason="no_tool_calls" if no_calls else "budget_exhausted")
        yield result_of(action, "no_tool_calls" if no_calls else "budget_exhausted")
