"""
医疗智能助手RAG系统 - 主程序（改自 hr_compliance_rag/main.py）

流程：功能决策循环(LLM 决策 -> Harness 执行 -> 观察反馈 -> 继续/终结)
        -> [作答] 置信度闸门 -> 生成 -> [追问] 直接回复 -> [拒答] 拒答话术
      统一决策空间（Batch D）：问询/档案/用药提醒单入口合一，模型按消息自行路由。
导诊科室与相关疾病为检索副产品：top-k 的 label 按 rrf_score 加权投票、
related_diseases 聚合去重，零额外模型调用。
"""

import os
import sys
import logging
import pickle
from collections import defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from config import DEFAULT_CONFIG, MedicalConfig
from kb_modules import (
    IngestionModule,
    IndexingModule,
    RetrievalModule,
    DialogueModule,
    GenerationModule,
)
from kb_modules.harness import ToolRegistry
from kb_modules.agent_loop import (
    AgentLoop, FEATURE_SPECS, register_unified_tools,
    MEDICATION_PROPOSAL_TEXT, RECORD_GUIDE_ANSWER, RECORD_PROPOSAL_TEXT, format_record_answer,
)
from kb_modules.department_router import DepartmentRouter
from kb_modules.qdrant_store import DepartmentQdrantStore
from kb_modules.qdrant_retrieval import QdrantRetrievalModule

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

REJECT_ANSWER_SKELETON = (
    "这类请求超出了我的服务范围{reason}。我可以解答症状咨询、疾病知识、"
    "用药常识、就医科室推荐等健康问题，试着问我一个健康相关的问题吧。"
)
NO_MATCH_ANSWER = "抱歉，没有检索到相关的参考问答。请尝试换一种描述，或补充症状细节。"
FALLBACK_CLARIFY = "抱歉，我还没能完全理解你的问题，可以再补充一些症状细节吗？（如症状部位、持续时间、伴随症状）"


def _reject_answer(reason: str) -> str:
    """拒答话术：固定骨架 + LLM 给的简短原因（已截断 30 字），无原因时用通用文案。"""
    r = (reason or "").strip()[:30]
    return REJECT_ANSWER_SKELETON.format(reason=f"（{r}）" if r else "")


def _generate_guarded(generate_fn, *args, **kwargs):
    """生成兜底：LLM 偶发返回空/过短回答时重试一次，仍失败返回 None（由调用方回退固定话术）。"""
    answer = generate_fn(*args, **kwargs)
    if answer and len(answer.strip()) >= 20:
        return answer
    logger.warning("生成回答为空或过短，重试一次")
    answer = generate_fn(*args, **kwargs)
    if answer and len(answer.strip()) >= 20:
        return answer
    logger.warning("生成重试仍为空或过短，回退固定话术")
    return None


def _sources_from_chunks(chunks):
    """检索证据 → 结构化 sources（前端渲染溯源卡片）。"""
    return [{
        "id": c.metadata.get("chunk_id", ""),
        "question": c.page_content,
        "answer": c.metadata.get("answer", ""),
        "label": c.metadata.get("label", ""),
        "score": c.metadata.get("score", 0),
        "related_diseases": c.metadata.get("related_diseases", ""),
    } for c in chunks]


class MedicalSystem:
    """医疗智能助手系统"""

    def __init__(self, config: MedicalConfig = None):
        self.config = config or DEFAULT_CONFIG
        self.ingestion: IngestionModule = None
        self.indexing: IndexingModule = None
        self.retrieval: RetrievalModule = None
        self.qdrant_store: DepartmentQdrantStore = None
        self.dialogue: DialogueModule = None
        self.generation: GenerationModule = None
        self.harness: ToolRegistry = None
        self.loop: AgentLoop = None

        required_data = (self.config.clean_data_path
                         if self.config.vector_backend == "qdrant"
                         else self.config.data_path)
        if not Path(required_data).exists():
            raise FileNotFoundError(f"数据文件不存在: {required_data}")
        if not os.getenv("API_KEY"):
            raise ValueError("请设置 API_KEY 环境变量")

    def initialize_system(self):
        print("正在初始化医疗RAG系统...")
        self.ingestion = IngestionModule(
            self.config.clean_data_path if self.config.vector_backend == "qdrant"
            else self.config.data_path
        )
        if self.config.vector_backend == "qdrant":
            self.indexing = None
            self.qdrant_store = DepartmentQdrantStore(
                path=self.config.qdrant_path,
                model_name=self.config.embedding_model,
                retriever_k=self.config.retriever_k,
            )
        else:
            self.indexing = IndexingModule(
                model_name=self.config.embedding_model,
                index_save_path=self.config.index_save_path,
            )
        self.dialogue = DialogueModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
        )
        self.generation = GenerationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        print("系统初始化完成！")

    def build_knowledge_base(self):
        print("\n正在构建知识库...")
        if self.config.vector_backend == "qdrant":
            self._build_qdrant_knowledge_base()
        else:
            self.ingestion.load_documents()

            vectorstore = self.indexing.load_index()
            if vectorstore is None:
                print("未找到已保存的向量索引，开始构建新索引（17.8万条，耗时较长）...")
                vectorstore = self.indexing.build_vector_index(self.ingestion.documents)
                self.indexing.save_index()

            bm25 = self.indexing.load_bm25_index()
            if bm25 is None:
                print("未找到BM25缓存，开始构建...")
                bm25 = self.indexing.build_bm25_index(
                    self.ingestion.get_bm25_documents(), k=self.config.retriever_k
                )
                self.indexing.save_index()

            self.retrieval = RetrievalModule(vectorstore, bm25, retriever_k=self.config.retriever_k)

        # 循环与工具（Batch A / Batch D）：Harness 工具注册表 + 决策-执行-反馈循环引擎。
        # 统一决策空间（问询/档案/用药提醒单入口合一），模型按消息自行路由；
        # 档案与用药提醒工具回调（查询/建审批）由后端 per-request 注入
        self.harness = ToolRegistry()
        register_unified_tools(self.harness, self.retrieval, default_top_k=self.config.top_k)
        self.loop = AgentLoop(
            self.harness,
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
        )

        stats = self.ingestion.get_statistics()
        print("\n知识库统计:")
        print(f"   QA对总数: {stats['total_qa']}")
        print(f"   科室数: {len(stats['departments'])}")
        print(f"   平均答案长度: {stats['avg_answer_len']} 字")
        print("知识库构建完成！")

    # ------------------------------------------------------------------ #
    def _load_dept_bm25(self):
        """qdrant 后端：加载分科室 BM25 + 全库兜底 BM25（build_qdrant.py 产物）。"""
        by_dept = {}
        for dept in self.qdrant_store.departments:
            p = self.qdrant_store.bm25_path(dept)
            if not p.exists():
                logger.warning(f"科室 BM25 缺失（该科室可能无数据）: {dept}")
                continue
            with open(p, "rb") as f:
                by_dept[dept] = pickle.load(f)
        full_path = self.qdrant_store.bm25_full_path()
        if not full_path.exists():
            raise RuntimeError(
                f"全库 BM25 索引缺失: {full_path}。"
                f"请先运行 python medical_rag/scripts/build_qdrant.py"
            )
        with open(full_path, "rb") as f:
            bm25_full = pickle.load(f)
        return by_dept, bm25_full

    def _build_qdrant_knowledge_base(self):
        print("正在加载知识库（Qdrant 分科室 + 科室路由）...")
        self.ingestion.load_clean_documents()
        self.qdrant_store.load()
        bm25_by_dept, bm25_full = self._load_dept_bm25()
        router = DepartmentRouter(model_name=self.config.llm_model)
        self.retrieval = QdrantRetrievalModule(
            self.qdrant_store, bm25_by_dept, bm25_full, router,
            retriever_k=self.config.retriever_k,
            rrf_confidence_threshold=self.config.rrf_confidence_threshold,
            dist_confidence_threshold=self.config.qdrant_dist_confidence_threshold,
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _vote_department(chunks) -> str:
        """top-k 科室按 rrf_score 加权投票"""
        votes = defaultdict(float)
        for c in chunks:
            votes[c.metadata.get("label", "其他")] += c.metadata.get("rrf_score", 0.0)
        return max(votes, key=votes.get) if votes else ""

    @staticmethod
    def _collect_diseases(chunks, limit: int = 6):
        seen, out = set(), []
        for c in chunks:
            dis = (c.metadata.get("related_diseases") or "").strip()
            if dis and dis not in seen:
                seen.add(dis)
                out.append(dis)
            if len(out) >= limit:
                break
        return out

    def _evidence_confident(self, chunks) -> bool:
        """检索置信度闸门（双信号 OR）：两路共识(rrf) 或 向量语义足够近(dist) 即放行。
        单信号盲区：rrf 对高频话题误杀（两路各推正确文档、共识分低，如"感冒"）；
        dist 对关键词形态无区分度（扫参：证据正确/错误距离中位 0.470/0.466）。
        OR 组合扫参（300Q×5 形态）：整体正确率 75.5%→82.6%，误杀 10.1%→2.9%，漏网 6.2%→10.9%。"""
        if not chunks:
            return False
        meta = chunks[0].metadata
        if meta.get("rrf_score", 0.0) >= self.config.rrf_confidence_threshold:
            return True
        dist = meta.get("vector_top1_dist")
        # qdrant 后端相似度为 1-cos 量纲，与 FAISS L2² 量纲不同，各自独立阈值
        dist_thr = (self.config.qdrant_dist_confidence_threshold
                    if self.config.vector_backend == "qdrant"
                    else self.config.dist_confidence_threshold)
        return dist is not None and dist <= dist_thr

    @staticmethod
    def _emit(sink, kind: str, text: str = None, **payload):
        """事件回调：sink 为 None（脚本/交互模式）时静默，保证评测脚本零改动。"""
        if sink is None:
            return
        sink({"kind": kind, "text": text, "payload": payload})

    def _proposal_reply(self, kind: str, question: str, entries: list, fallback: str) -> str:
        """提案类路由（档案写入/用药提醒）的确认引导回复：LLM 生成，失败/过短回退固定文案。"""
        for _ in range(2):
            try:
                reply = self.generation.generate_proposal_reply(kind, question, entries)
            except Exception as e:
                logger.warning("提案回复生成失败: %s", e)
                reply = ""
            if reply and len(reply.strip()) >= 8:
                return reply.strip()
        return fallback

    def _run_feature_loop(self, feature: str, question: str, history=None,
                          sink=None, prior_clarification=None, record_provider=None,
                          memory=None):
        """
        功能决策-执行循环（生成器）：
          途中 yield {"_event":"tool",…}（工具轨迹，供 SSE 透传；sink 已落库）
          末尾 yield {"_event":"prep", route, chunks, rewritten, clarification, reject_reason,
                      proposal, record_entries}
        feature：功能名（前端固定传 unified；旧值 inquiry/record 回退统一模板，兼容旧前端）。
        终结映射：answer→route="agent"（闸门+生成）| clarify→追问 | reject→拒答话术 |
          answer_proposal→record_proposal/medication_proposal（按 action_type 区分，
          提案随审批卡 + 检索证据并行作答）| record_answer/record_guide→档案作答/引导。
        调用次数预算：快速=2（决策+生成），澄清=1，拒答=1，换词二次检索作答=3，
          提案并行检索=3（提案+检索+作答）。
        sink：事件回调（decision/tool_call/terminate 落线程事件流）。
        record_provider：档案/用药提醒工具 per-request 回调（查询/建审批），由后端注入。
        memory：用户健康档案摘要（记忆体系），注入决策 prompt（上下文/检索词/防重复提议）。
        """
        spec = FEATURE_SPECS.get(feature) or FEATURE_SPECS["unified"]
        ctx_extra = {}
        if record_provider:
            ctx_extra["record_provider"] = record_provider
        if memory:
            ctx_extra["record_memory"] = memory
        result = None
        for ev in self.loop.run(spec, question, history,
                                prior_clarification=prior_clarification, sink=sink,
                                ctx_extra=ctx_extra or None):
            if ev.get("_event") == "loop_result":
                result = ev
            else:
                yield ev  # tool 事件原样透传
        if result is None:
            # 防御：循环引擎必然产出 loop_result，此分支仅兜底
            logger.warning("循环引擎未产出结果，兜底澄清")
            result = {"action": "clarify", "chunks": [], "rewritten": question,
                      "clarification": "", "reject_reason": ""}
        action = result["action"]
        if action == "answer":
            yield {"_event": "prep", "route": "agent", "chunks": result["chunks"],
                   "rewritten": result["rewritten"], "clarification": "",
                   "reject_reason": ""}
            return
        if action == "clarify":
            yield {"_event": "prep", "route": "clarify", "chunks": [],
                   "rewritten": question,
                   "clarification": result["clarification"] or FALLBACK_CLARIFY,
                   "reject_reason": ""}
            return
        if action == "answer_proposal":
            # Batch D2：动作类提案 + 检索作答并行。提案随 approval 走确认卡（审批由后端
            # approvals 表承载），检索证据（可能有/无）随 chunks 走正常回答生成。
            # 按提案 action_type 区分档案写入 / 用药提醒路由（前端据此渲染卡片文案）。
            proposal = result.get("proposal") or {}
            route = ("medication_proposal"
                     if proposal.get("action_type") == "medication_reminder"
                     else "record_proposal")
            yield {"_event": "prep", "route": route, "chunks": result["chunks"],
                   "rewritten": result["rewritten"], "clarification": "", "reject_reason": "",
                   "proposal": proposal}
            return
        if action == "record_answer":
            yield {"_event": "prep", "route": "record_answer", "chunks": [],
                   "rewritten": question, "clarification": "", "reject_reason": "",
                   "record_entries": result.get("record_entries") or []}
            return
        if action == "record_guide":
            yield {"_event": "prep", "route": "record_guide", "chunks": [],
                   "rewritten": question, "clarification": "", "reject_reason": ""}
            return
        # reject：越界/能力边界拒答
        logger.info(f"功能 '{feature}' 决策拒答: {result['reject_reason'] or '（无原因）'}")
        yield {"_event": "prep", "route": "out_of_scope", "chunks": [],
               "rewritten": question, "clarification": "",
               "reject_reason": result["reject_reason"]}

    def ask_with_sources(self, question: str, history=None, event_sink=None,
                         prior_clarification=None, feature: str = "inquiry",
                         record_provider=None, memory=None) -> dict:
        """后端 API 用：返回 {route, answer, sources, department, related_diseases, rewritten_query, approval}
        event_sink：事件回调（后端写线程事件流）；prior_clarification：上一轮追问内容；
        feature：功能名（前端固定传 unified，对应功能模板与 threads.type）；
        record_provider：档案/用药提醒工具 per-request 回调；
        memory：用户健康档案摘要（记忆体系，注入决策与生成）。"""
        if not all([self.retrieval, self.generation, self.dialogue]):
            raise ValueError("请先构建知识库")

        # 旧：route, chunks, rewritten = self._retrieve(question, history)（无 Agent 分流）
        prep = None
        for ev in self._run_feature_loop(feature, question, history, sink=event_sink,
                                         prior_clarification=prior_clarification,
                                         record_provider=record_provider, memory=memory):
            if ev.get("_event") == "prep":
                prep = ev  # 非流式接口丢弃 tool 轨迹事件（事件已由 sink 记录）
        route, chunks, rewritten = prep["route"], prep["chunks"], prep["rewritten"]
        self._emit(event_sink, "meta", route=route, rewritten_query=rewritten)
        if route == 'out_of_scope':
            answer = _reject_answer(prep["reject_reason"])
            return {"route": route, "answer": answer, "sources": [],
                    "department": "", "related_diseases": [], "rewritten_query": question}
        if route == 'clarify':
            self._emit(event_sink, "clarify", text=prep["clarification"])
            return {"route": route, "answer": prep["clarification"], "sources": [],
                    "department": "", "related_diseases": [], "rewritten_query": question}
        if route in ('record_proposal', 'medication_proposal'):
            # Batch D2：提案类路由并行走检索作答——检索证据过置信度闸门则生成基于检索的
            # 实质回复（附 sources/科室/相关疾病）；检索无证据时回退确认引导话术。
            # 两种情况下审批卡均随 approval 字段返回（前端按 action_type 渲染）。
            kind = "medication" if route == "medication_proposal" else "record"
            entries = (prep["proposal"] or {}).get("items") or []
            chunks = prep.get("chunks") or []
            answer, sources = None, []
            department, related_diseases = "", []
            if chunks and self._evidence_confident(chunks):
                answer = _generate_guarded(self.generation.generate_answer,
                                           question, chunks, history, memory=memory,
                                           proposal=prep["proposal"])
                if answer is not None:
                    sources = _sources_from_chunks(chunks)
                    department = self._vote_department(chunks)
                    related_diseases = self._collect_diseases(chunks)
            if answer is None:
                answer = self._proposal_reply(kind, question, entries,
                                              MEDICATION_PROPOSAL_TEXT if kind == "medication"
                                              else RECORD_PROPOSAL_TEXT)
            self._emit(event_sink, "proposal", text=answer,
                       approval_id=prep["proposal"].get("id"))
            return {"route": route, "answer": answer, "sources": sources,
                    "department": department, "related_diseases": related_diseases,
                    "rewritten_query": prep.get("rewritten") or question,
                    "approval": prep["proposal"]}
        if route == 'record_answer':
            return {"route": route, "answer": format_record_answer(prep["record_entries"]),
                    "sources": [], "department": "", "related_diseases": [],
                    "rewritten_query": question}
        if route == 'record_guide':
            return {"route": route, "answer": RECORD_GUIDE_ANSWER, "sources": [],
                    "department": "", "related_diseases": [], "rewritten_query": question}
        if not self._evidence_confident(chunks):
            return {"route": "no_match", "answer": NO_MATCH_ANSWER, "sources": [],
                    "department": "", "related_diseases": [], "rewritten_query": rewritten}

        # 旧：answer = self.generation.generate_answer(question, chunks)（单轮）
        answer = _generate_guarded(self.generation.generate_answer, question, chunks,
                                   history, memory=memory)
        if answer is None:
            return {"route": route, "answer": NO_MATCH_ANSWER, "sources": [],
                    "department": "", "related_diseases": [], "rewritten_query": rewritten}
        sources = _sources_from_chunks(chunks)
        return {
            "route": route,
            "answer": answer,
            "sources": sources,
            "department": self._vote_department(chunks),
            "related_diseases": self._collect_diseases(chunks),
            "rewritten_query": rewritten,
        }

    def ask_stream(self, question: str, history=None, prior_clarification=None,
                   feature: str = "inquiry", event_sink=None, record_provider=None,
                   memory=None):
        """SSE 用：途中可 yield {"_event":"tool",…}，随后 yield meta(dict)，再逐段 yield 回答文本(str)
        prior_clarification：上一轮追问内容，注入循环引擎决策；feature：功能名（固定 unified）；
        record_provider：档案/用药提醒工具 per-request 回调（审批信息随 meta.approval 返回）；
        memory：用户健康档案摘要（记忆体系）。
        事件写库：tool 事件由后端从 yield 的片段记录；event_sink 只落 decision/terminate 类
        事件（后端过滤 tool_call 避免双写）。"""
        if not all([self.retrieval, self.generation, self.dialogue]):
            raise ValueError("请先构建知识库")

        # 旧：route, chunks, rewritten = self._retrieve(question, history)（无 Agent 分流）
        prep = None
        for ev in self._run_feature_loop(feature, question, history, sink=event_sink,
                                         prior_clarification=prior_clarification,
                                         record_provider=record_provider, memory=memory):
            if ev.get("_event") == "prep":
                prep = ev
            else:
                yield ev  # tool 事件透传给后端 SSE
        route, chunks, rewritten = prep["route"], prep["chunks"], prep["rewritten"]
        if route == 'out_of_scope':
            yield {"route": route, "sources": [], "department": "", "related_diseases": [],
                   "rewritten_query": question}
            yield _reject_answer(prep["reject_reason"])
            return
        if route == 'clarify':
            yield {"route": route, "sources": [], "department": "", "related_diseases": [],
                   "rewritten_query": question}
            yield prep["clarification"]
            return
        if route in ('record_proposal', 'medication_proposal'):
            # Batch D2：提案类路由并行走检索作答（证据过闸门→检索作答；否则回退引导话术），
            # 审批卡随 meta.approval 下发，回答随 delta 下发
            kind = "medication" if route == "medication_proposal" else "record"
            entries = (prep["proposal"] or {}).get("items") or []
            chunks = prep.get("chunks") or []
            answer, sources = None, []
            department, related_diseases = "", []
            if chunks and self._evidence_confident(chunks):
                answer = _generate_guarded(self.generation.generate_answer,
                                           question, chunks, history, memory=memory,
                                           proposal=prep["proposal"])
                if answer is not None:
                    sources = _sources_from_chunks(chunks)
                    department = self._vote_department(chunks)
                    related_diseases = self._collect_diseases(chunks)
            if answer is None:
                answer = self._proposal_reply(kind, question, entries,
                                              MEDICATION_PROPOSAL_TEXT if kind == "medication"
                                              else RECORD_PROPOSAL_TEXT)
            yield {"route": route, "sources": sources, "department": department,
                   "related_diseases": related_diseases,
                   "rewritten_query": prep.get("rewritten") or question,
                   "approval": prep["proposal"]}
            yield answer
            return
        if route == 'record_answer':
            yield {"route": route, "sources": [], "department": "", "related_diseases": [],
                   "rewritten_query": question}
            yield format_record_answer(prep["record_entries"])
            return
        if route == 'record_guide':
            yield {"route": route, "sources": [], "department": "", "related_diseases": [],
                   "rewritten_query": question}
            yield RECORD_GUIDE_ANSWER
            return
        if not self._evidence_confident(chunks):
            yield {"route": "no_match", "sources": [], "department": "", "related_diseases": [],
                   "rewritten_query": rewritten}
            yield NO_MATCH_ANSWER
            return

        sources = _sources_from_chunks(chunks)
        yield {
            "route": route,
            "sources": sources,
            "department": self._vote_department(chunks),
            "related_diseases": self._collect_diseases(chunks),
            "rewritten_query": rewritten,
        }
        # 旧：yield from self.generation.generate_answer_stream(question, chunks)（单轮）
        pieces = []
        for piece in self.generation.generate_answer_stream(question, chunks, history,
                                                            memory=memory):
            pieces.append(piece)
            yield piece
        if not "".join(pieces).strip():
            # LLM 偶发空流：退回一次性生成重试一次，仍失败用固定话术兜底
            fallback = _generate_guarded(self.generation.generate_answer, question, chunks,
                                         history, memory=memory)
            yield fallback if fallback is not None else NO_MATCH_ANSWER

    # ------------------------------------------------------------------ #
    def run_interactive(self):
        print("=" * 60)
        print("医疗智能助手（Huatuo-Lite RAG）")
        print("=" * 60)
        self.initialize_system()
        self.build_knowledge_base()
        print("交互式问答 (输入'退出'结束):")
        history = []
        while True:
            try:
                user_input = input("\n您的问题: ").strip()
                if user_input.lower() in ['退出', 'quit', 'exit', '']:
                    break
                # 旧：result = self.ask_with_sources(user_input)（每轮无历史，Agent 追问形同失忆）
                result = self.ask_with_sources(user_input, history or None)
                print(f"\n[意图: {result['route']} | 建议科室: {result['department']}]")
                print(result["answer"])
                if result["related_diseases"]:
                    print("相关疾病:", "、".join(result["related_diseases"]))
                history.append({"role": "user", "text": user_input})
                history.append({"role": "assistant", "text": result["answer"]})
                history = history[-10:]  # 只保留最近 5 轮，控制 prompt 长度
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"处理问题时出错: {e}")


def main():
    try:
        MedicalSystem().run_interactive()
    except Exception as e:
        logger.error(f"系统运行出错: {e}")
        print(f"系统错误: {e}")


if __name__ == "__main__":
    main()