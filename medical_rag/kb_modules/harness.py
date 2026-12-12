"""
Harness 执行器（Batch A 循环与工具）：工具注册表 + 统一执行管道 + 观察格式化。

设计要点：
- 注册表存无状态"工具定义"（Tool.build 工厂）；每次运行 bind(names, ctx) 生成绑定实例
  （langchain 工具，闭包持有本次运行的 RunContext），避免并发请求串扰。
- execute() 统一执行管道：未知工具 / 参数异常 / 执行异常全部转为 ToolResult 观察文本
  反馈给 LLM，由 LLM 决定换工具还是终结。
- 观察文本统一截断（ANSWER_SNIPPET），控制回传 token 消耗。
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# 检索结果喂回 LLM 时的答案截断长度（控制 token 消耗）
ANSWER_SNIPPET = 200

# 观察摘要最多携带的 QA 条数（再多时截断，防 token 失控）
SUMMARY_MAX_ITEMS = 10


@dataclass
class RunContext:
    """一次运行（一个 turn）的私有状态：工具把结构化执行结果写进来，循环引擎据此做终结判定。"""
    question: str = ""
    history: list = field(default_factory=list)
    chunks: list = field(default_factory=list)   # 检索证据（Document 列表）
    rewritten: str = ""                          # 检索用的规范查询
    clarification: str = ""                      # 澄清问题文本
    reject_reason: str = ""                      # 拒答原因
    record_entries: list = field(default_factory=list)  # 档案查询命中的条目（Batch C）
    record_queried: bool = False                 # 本轮是否已查询过档案
    proposal: dict = None                        # 动作类审批（propose_record_write / propose_medication_reminder 产出）
    record_provider: dict = None                 # per-request 档案/用药提醒工具回调（查询/建审批）
    record_memory: list = field(default_factory=list)  # 用户健康档案摘要（Batch D 记忆体系：决策与生成注入）


@dataclass
class ToolResult:
    """工具执行结果：summary 作为观察文本（ToolMessage）反馈给 LLM；status 供日志与调试。"""
    status: str      # "ok" | "error"
    summary: str


@dataclass
class Tool:
    """工具定义（无状态）。build(ctx) 生成绑定实例：显式参数签名的函数，执行结果写 ctx、返回观察文本。

    terminal=True 的工具执行成功后循环立即终结；action 为对应的终结动作名，
    valid(ctx) 校验载荷有效性（如澄清问题非空），无效则不终结、继续循环。
    """
    name: str
    description: str                                  # 喂给 LLM 的工具说明（docstring）
    terminal: bool                                    # True = 执行成功且载荷有效后循环立即终结（clarify/reject/propose）
    build: Callable[[RunContext], Callable]           # build(ctx) -> fn(**显式签名参数) -> str
    action: str = ""                                  # 终结动作名（terminal 工具必填）
    valid: Callable[[RunContext], bool] = None        # 载荷有效性校验（None = 恒有效）


class ToolRegistry:
    """工具注册表 + 统一执行管道。"""

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool):
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def is_terminal(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool and tool.terminal)

    def bind(self, names: List[str], ctx: RunContext) -> Dict[str, Callable]:
        """为一次运行绑定 langchain 工具实例（name -> 工具），每次运行新实例防并发串扰。"""
        from langchain_core.tools import tool as lc_tool

        bound = {}
        for name in names:
            t = self._tools.get(name)
            if t is None:
                logger.warning(f"绑定未知工具 '{name}'，跳过")
                continue
            fn = t.build(ctx)
            fn.__name__ = t.name
            fn.__doc__ = t.description
            bound[name] = lc_tool(fn)
        return bound

    def execute(self, name: str, args: dict, bound: Dict[str, Callable],
                ctx: RunContext) -> ToolResult:
        """统一执行管道：未知工具 / 执行异常均转为错误观察反馈给 LLM（由 LLM 决定下一步）。"""
        if name not in self._tools:
            logger.warning(f"调用未知工具 '{name}'，反馈错误观察")
            return ToolResult("error", "错误：调用了不存在的工具，请从可用工具中选择。")
        try:
            observation = bound[name].invoke(args or {})
            return ToolResult("ok", str(observation))
        except Exception as e:
            logger.warning(f"工具 '{name}' 执行异常({e})，反馈错误观察")
            return ToolResult("error", f"错误：工具执行失败({e})，请换一种方式重试。")


def summarize_chunks(chunks, limit: int = SUMMARY_MAX_ITEMS,
                     snippet: int = ANSWER_SNIPPET) -> str:
    """压缩检索结果为文本摘要（问题+答案截断+科室+质量分+精排分+ID），控制回传 token。
    精排分为交叉编码器 sigmoid 分数（0~1，越大越相关），供决策 LLM 判断检索充分性。"""
    lines = []
    for i, c in enumerate(chunks[:limit]):
        answer = (c.metadata.get("answer", "") or "")[:snippet]
        rs = c.metadata.get("rerank_score")
        lines.append(
            f"[{i + 1}] 问题: {c.page_content}\n"
            f"回答(节选): {answer}\n"
            f"科室: {c.metadata.get('label', '')} | 质量分: {c.metadata.get('score', 0)} | "
            f"精排分: {rs if rs is not None else '-'} | "
            f"ID: {c.metadata.get('chunk_id', '')}"
        )
    return "\n\n".join(lines)
