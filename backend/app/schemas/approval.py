"""审批决策请求模型。"""

from pydantic import BaseModel


class DecideIn(BaseModel):
    decision: str  # approve | reject（路由层校验取值）
