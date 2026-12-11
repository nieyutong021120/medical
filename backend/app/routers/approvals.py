"""审批接口（Batch C 审批协议）：待处理列表 + 决策（幂等/过期/跨用户隔离）。"""

from fastapi import APIRouter, Depends, HTTPException

from ..schemas.approval import DecideIn
from ..services import record_service
from .deps import current_user

router = APIRouter(prefix="/api/approvals", tags=["approvals"])

_DECISIONS = {"approve", "reject"}


@router.get("/pending")
def pending(_user: dict = Depends(current_user)):
    """当前用户待处理审批列表（读取时惰性过期，超时项自动置 expired）。"""
    return {"approvals": record_service.list_pending(_user["id"])}


@router.post("/{approval_id}/decide")
def decide(approval_id: str, body: DecideIn, _user: dict = Depends(current_user)):
    """审批决策：approve 同事务写入执行结果；重复决策 409（幂等），过期 409，越权/不存在 404。"""
    decision = body.decision.strip()
    if decision not in _DECISIONS:
        raise HTTPException(status_code=400, detail="decision 必须是 approve 或 reject")
    status, approval, records = record_service.decide(_user["id"], approval_id, decision)
    if status == "not_found":
        raise HTTPException(status_code=404, detail="审批不存在")
    if status in ("conflict", "expired"):
        raise HTTPException(status_code=409,
                            detail="该审批已处理" if status == "conflict" else "该审批已过期")
    return {"approval": approval, "records": records}
