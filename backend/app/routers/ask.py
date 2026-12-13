"""问答接口：一次性 / SSE 流式（均需登录）。P0 起接入线程事件流：
每轮问答打开/推进一个线程（threads 表状态机），执行过程事件落 events 表，
SSE 粗粒度事件（tool/meta/done）带 id: 行（线程内 seq，断点重放游标）。
前端旧解析器只认 event:/data: 行，id: 行对其无影响，向后兼容。
"""

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..schemas.ask import AskIn
from ..services import (cache_service, conversation_service, rag_service,
                        record_service, thread_service)
from .deps import current_user

logger = logging.getLogger("medical-backend")

router = APIRouter(prefix="/api", tags=["ask"])

# 打包成标准格式，帧和帧之间按空行分隔
def _sse(event: str, data, seq=None) -> str:
    """SSE 帧：粗粒度事件带 id: 行（seq 为 events 表线程内序号），delta 细粒度帧不带。"""
    head = f"id: {seq}\n" if seq is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/ask")
def ask(body: AskIn, request: Request, _user: dict = Depends(current_user)):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")
    client_run_id = (body.run_id or "").strip() or None
    if client_run_id and not cache_service.claim_run(_user["id"], client_run_id):
        raise HTTPException(status_code=409, detail="该请求已处理（run_id 重复）")
    system = rag_service.get_system(request.app)
    history = (conversation_service.build_history(_user["id"], body.conversation_id, question)
               if body.conversation_id else [])

    thread = thread_service.get_or_create_thread(_user["id"], body.conversation_id or None,
                                                 type_=body.feature)
    thread_id = thread["id"]
    prior = thread_service.prior_clarification(thread)
    run_id = client_run_id or thread_service.uid()
    turn = thread_service.begin_turn(_user["id"], thread_id, run_id, question)
    # 统一决策空间：档案/用药提醒工具回调 per-request 构造（查询/建审批），由工具层注入决策循环；
    # memory 为按问题过滤压缩后的档案摘要（记忆体系），随每轮注入决策与生成
    provider = record_service.make_provider(_user["id"], thread_id, run_id, turn)
    memory = record_service.build_memory(_user["id"], question)

    def sink(ev):
        thread_service.record_event(thread_id, run_id, turn,
                                    ev["kind"], text=ev.get("text"), payload=ev.get("payload"))

    try:
        result = system.ask_with_sources(question, history=history,
                                         event_sink=sink, prior_clarification=prior,
                                         feature=body.feature, record_provider=provider,
                                         memory=memory)
    except Exception as e:  # LLM/检索异常统一转为 500，前端展示错误气泡
        logger.exception("问答失败")
        if client_run_id:
            cache_service.release_run(_user["id"], client_run_id)
        thread_service.record_event(thread_id, run_id, turn, "error", text=str(e))
        thread_service.finish_turn(_user["id"], thread_id, "failed")
        raise HTTPException(status_code=500, detail=str(e))

    thread_service.record_event(thread_id, run_id, turn, "assistant_message", text=result["answer"])
    if result["route"] == "clarify":
        thread_service.finish_turn(_user["id"], thread_id, "waiting_input",
                                   snapshot={"clarification": result["answer"]})
    elif result["route"] in ("record_proposal", "medication_proposal"):
        # 档案写入/用药提醒申请已生成：线程挂起等待审批（approval_decided 后由审批接口迁回 completed）
        thread_service.finish_turn(_user["id"], thread_id, "awaiting_approval",
                                   snapshot={"approval_id": result["approval"]["id"]})
    else:
        thread_service.finish_turn(_user["id"], thread_id, "completed")
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "department": result["department"],
        "related_diseases": result["related_diseases"],
        "route": result["route"],
        "rewritten_query": result["rewritten_query"],
        "approval": result.get("approval"),
        "disclaimer": rag_service.DISCLAIMER,
    }


@router.post("/ask/stream")
def ask_stream(body: AskIn, request: Request, _user: dict = Depends(current_user)):
    """SSE 流式问答：[tool(Agent工具轨迹,可选)] -> meta(溯源/科室/疾病) -> delta(回答文本) -> done"""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")
    client_run_id = (body.run_id or "").strip() or None
    if client_run_id and not cache_service.claim_run(_user["id"], client_run_id):
        raise HTTPException(status_code=409, detail="该请求已处理（run_id 重复）")
    system = rag_service.get_system(request.app)
    history = (conversation_service.build_history(_user["id"], body.conversation_id, question)
               if body.conversation_id else [])

    def gen():
        # 线程打开放在生成器内：客户端未消费时不产生轮次，避免状态卡在 running
        thread = thread_service.get_or_create_thread(_user["id"], body.conversation_id or None,
                                                     type_=body.feature)
        thread_id = thread["id"]
        prior = thread_service.prior_clarification(thread)
        run_id = client_run_id or thread_service.uid()
        turn = thread_service.begin_turn(_user["id"], thread_id, run_id, question)
        route = None
        approval = None
        answer_parts = []
        provider = record_service.make_provider(_user["id"], thread_id, run_id, turn)
        memory = record_service.build_memory(_user["id"], question)

        def sink(ev):
            # 工具事件经 yield 由下方记录（含 id 行），此处只落决策/终结类事件，避免双写
            # yield 实时传送给前端进行展示
            if ev["kind"] == "tool_call":
                return
            thread_service.record_event(thread_id, run_id, turn,
                                        ev["kind"], text=ev.get("text"), payload=ev.get("payload"))

        try:
            for piece in system.ask_stream(question, history=history, prior_clarification=prior,
                                           feature=body.feature, event_sink=sink,
                                           record_provider=provider, memory=memory):
                if isinstance(piece, dict):
                    event = piece.pop("_event", "meta")
                    if event == "meta":
                        route = piece.get("route")
                        approval = piece.get("approval")
                        seq = thread_service.record_event(
                            thread_id, run_id, turn, "meta", payload=piece)["seq"]
                        yield _sse("meta", {**piece, "disclaimer": rag_service.DISCLAIMER}, seq)
                    else:
                        seq = thread_service.record_event(
                            thread_id, run_id, turn, "tool_call",
                            payload={"name": piece.get("name"), "args": piece.get("args")})["seq"]
                        yield _sse(event, piece, seq)
                else:
                    answer_parts.append(piece)
                    yield _sse("delta", {"text": piece})  # 文本增量不带seq
            # 正常收尾：回答全文落事件，线程迁移终态
            answer = "".join(answer_parts)
            if route == "clarify":
                thread_service.record_event(thread_id, run_id, turn, "clarify", text=answer)
                thread_service.finish_turn(_user["id"], thread_id, "waiting_input",
                                           snapshot={"clarification": answer})
            elif route in ("record_proposal", "medication_proposal") and approval:
                # 档案写入/用药提醒申请：挂起等待审批，决策后由审批接口迁回 completed
                thread_service.finish_turn(_user["id"], thread_id, "awaiting_approval",
                                           snapshot={"approval_id": approval["id"]})
            else:
                thread_service.finish_turn(_user["id"], thread_id, "completed")
            seq = thread_service.record_event(
                thread_id, run_id, turn, "assistant_message", text=answer)["seq"]
            yield _sse("done", {}, seq)
        except GeneratorExit:
            # 客户端断开：本轮中断，留 audit 事件并置失败（生成解耦由后续批次处理）
            if client_run_id:
                cache_service.release_run(_user["id"], client_run_id)
            thread_service.record_event(thread_id, run_id, turn, "system", text="客户端断开连接")
            thread_service.finish_turn(_user["id"], thread_id, "failed")
            raise
        except Exception as e:
            logger.exception("流式问答失败")
            if client_run_id:
                cache_service.release_run(_user["id"], client_run_id)
            thread_service.record_event(thread_id, run_id, turn, "error", text=str(e))
            thread_service.finish_turn(_user["id"], thread_id, "failed")
            yield _sse("error", {"detail": str(e)})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",  # 告诉浏览器这是SSE流
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # 禁止任何一层缓存缓冲
    )
