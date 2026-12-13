"""问答请求模型。"""

from pydantic import BaseModel


class AskIn(BaseModel):
    question: str
    # 多轮对话：可选会话 id，后端据此加载本人历史（不属于该用户则视为无历史）
    conversation_id: str | None = None
    # 功能入口：统一为 unified（问询/档案/用药提醒单入口，模型按消息自行路由）；
    # 旧前端传 inquiry/record 亦兼容（引擎回退统一模板）
    feature: str = "unified"
    # 幂等键（可选，Batch 4）：客户端生成的唯一 run_id，重复提交返回 409 防重放；
    # 不传则由后端生成，无幂等保护
    run_id: str | None = None