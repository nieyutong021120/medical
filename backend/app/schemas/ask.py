"""问答请求模型。"""

from pydantic import BaseModel


class AskIn(BaseModel):
    question: str
    # 多轮对话：可选会话 id，后端据此加载本人历史（不属于该用户则视为无历史）
    conversation_id: str | None = None
    # 功能入口（前端功能选项）：inquiry 健康问询；record 健康档案管理；其余功能上线后接入
    feature: str = "inquiry"