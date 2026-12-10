"""线程查询与事件重放接口（均需登录）。

P0 用途：刷新页面后按线程重建任务视图（状态+事件流）、
按 run_id + seq 游标拉取某次执行的事件（断点重放的数据源，重连逻辑后续批次接入前端）。
"""

from fastapi import APIRouter, Depends, HTTPException

from ..services import thread_service
from .deps import current_user

router = APIRouter(prefix="/api/threads", tags=["threads"])


@router.get("/{thread_id}")
def get_thread(thread_id: str, _user: dict = Depends(current_user)):
    thread = thread_service.get_thread(_user["id"], thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="线程不存在")
    return {**thread, "events": thread_service.list_events(_user["id"], thread_id)}


@router.get("/{thread_id}/runs/{run_id}/events")
def get_run_events(thread_id: str, run_id: str, after: int = 0,
                   _user: dict = Depends(current_user)):
    """断点重放：某次执行 seq > after 之后的事件，按 seq 升序。"""
    events = thread_service.list_events(_user["id"], thread_id, after_seq=after, run_id=run_id)
    if events is None:
        raise HTTPException(status_code=404, detail="线程不存在")
    return {"events": events}
