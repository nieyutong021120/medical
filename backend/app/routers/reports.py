"""体检报告分析接口：multipart 上传（文本型 PDF）+ 可选补充说明，非流式一次性返回解读卡。

与 /api/ask 同款线程生命周期：threads.type_="report"，执行过程事件落 events 表
（report_parsed 记录文件元数据与哈希，不存原始文件；decision/tool_call/terminate 同问询）。
"""

import hashlib
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from ..services import conversation_service, rag_service, thread_service
from .deps import current_user

logger = logging.getLogger("medical-backend")

router = APIRouter(prefix="/api/reports", tags=["reports"])

MAX_FILE_BYTES = 10 * 1024 * 1024


@router.post("/analyze")
def analyze_report(
    request: Request,
    file: UploadFile = File(...),
    description: str = Form(""),
    conversation_id: str = Form(""),
    _user: dict = Depends(current_user),
):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="仅支持 PDF 文件（第一版支持文本型 PDF，扫描件暂不支持）")
    raw = file.file.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(status_code=400, detail="文件超过 10MB 限制")
    if not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="文件内容不是有效的 PDF")

    system = rag_service.get_system(request.app)
    try:
        text = rag_service.parse_report_pdf(raw)
    except Exception as e:
        logger.exception("报告文本提取失败")
        raise HTTPException(status_code=422, detail=f"报告文本提取失败：{e}")
    if not (text and text.strip()):
        raise HTTPException(
            status_code=422,
            detail="未能从报告中提取到文本（可能为扫描件图片型 PDF，第一版暂不支持，请上传电子版报告）",
        )

    label = f"[报告] {filename}" + (f"\n{description.strip()}" if description.strip() else "")
    history = (conversation_service.build_history(_user["id"], conversation_id, label)
               if conversation_id else [])
    thread = thread_service.get_or_create_thread(_user["id"], conversation_id or None, type_="report")
    thread_id = thread["id"]
    prior = thread_service.prior_clarification(thread)
    run_id = thread_service.uid()
    turn = thread_service.begin_turn(_user["id"], thread_id, run_id, label)

    def sink(ev):
        thread_service.record_event(thread_id, run_id, turn,
                                    ev["kind"], text=ev.get("text"), payload=ev.get("payload"))

    # 解析产物元数据落审计流（不存原始文件，隐私考虑）
    thread_service.record_event(thread_id, run_id, turn, "report_parsed", payload={
        "filename": filename,
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest()[:16],
        "chars": len(text),
        "description": description.strip() or None,
    })

    try:
        result = system.analyze_report(text, description, history=history,
                                       event_sink=sink, prior_clarification=prior)
    except Exception as e:
        logger.exception("报告分析失败")
        thread_service.record_event(thread_id, run_id, turn, "error", text=str(e))
        thread_service.finish_turn(_user["id"], thread_id, "failed")
        raise HTTPException(status_code=500, detail=str(e))

    thread_service.record_event(thread_id, run_id, turn, "assistant_message", text=result["answer"])
    if result["route"] == "clarify":
        thread_service.finish_turn(_user["id"], thread_id, "waiting_input",
                                   snapshot={"clarification": result["answer"]})
    else:
        thread_service.finish_turn(_user["id"], thread_id, "completed")
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "department": result["department"],
        "related_diseases": result["related_diseases"],
        "route": result["route"],
        "rewritten_query": result["rewritten_query"],
        "items": result["items"],
        "filename": filename,
        "disclaimer": rag_service.DISCLAIMER,
    }
