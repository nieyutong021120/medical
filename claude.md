# 华佗医疗智能助手 — 项目全景分析

> 我通读了前端、后端、RAG 引擎、数据管线与评测脚本，下面是按 RAG 知识检索、Agent 任务编排、业务路由、前后端通信四个维度做的总结。

---

## 一、项目定位与功能

这是一个**基于 Huatuo-Lite 开源医疗问答库（约 17.8 万条真实医患问答）的 RAG 医疗问答系统**，不是普通聊天机器人，而是"**检索证据驱动 + Agent 决策编排 + 人机审批**"的完整应用：

| 功能 | 实现要点 |
|---|---|
| 智能医疗问答 | 先检索后生成，SSE 真流式；回答附参考 QA 溯源、建议科室、相关疾病 |
| 统一决策 Agent | 单入口"健康咨询"，模型按消息自行路由 6 类行为：问询/档案登记/档案查询/用药提醒/澄清/拒答 |
| 建档与用药提醒 | "提议 → 确认卡 → 用户审批 → 落库"链路，LLM 不能直接写数据 |
| 分科室检索 | LLM 先判科室，只在对应科室库内混合检索；16 个科室 collection |
| 数据治理 | 入库前清洗：字段清洗、标签标准化、精确去重、科室内近似去重、稳定 ID |
| 多轮与记忆 | 会话历史注入 + 用户健康档案摘要注入决策与生成，支持指代消解和个性化 |
| 用户体系 | 注册/登录 + JWT，全部业务接口按用户隔离；会话/消息持久化 |
| 可观测与评测 | 线程事件流（审计/断点重放）+ 81 题端到端评测 + 56 项确定性服务测试 |

---

## 二、技术栈

| 层 | 技术 |
|---|---|
| 前端 | Next.js 15（App Router，`output:'export'` 静态导出）、React 19、Tailwind CSS v4、anime.js |
| 后端 | FastAPI + uvicorn、Pydantic、PyJWT（HS256，7 天）、SQLAlchemy（SQLite 开发 / PostgreSQL 生产，PG 走连接池）、Redis（可选：会话最近消息缓存 + run_id 幂等键，缺席自动降级） |
| RAG 框架 | LangChain 模块化骨架（`ChatOpenAI`、`ChatPromptTemplate`、`HuggingFaceEmbeddings`、`BM25Retriever`） |
| 向量库 | Qdrant 本地嵌入式（免 Docker），16 个科室 collection，余弦距离 |
| 检索 | bge-small-zh-v1.5（问题嵌入）+ jieba 倒排 BM25 + RRF 融合 + bge-reranker-base 交叉编码器精排 |
| 生成 | deepseek-flash-2（OpenAI 兼容端点，temperature 0.2，关闭 thinking） |
| 数据 | Huatuo-Lite `format_data.jsonl` → 清洗产物 `format_data_clean.jsonl` + 问题向量 npz |

**一个值得注意的工程选择**：RAG 引擎 `medical_rag/` 完全不依赖 FastAPI，后端通过 `importlib` 动态加载（`backend/app/services/rag_service.py:20`），因此评测脚本可以直接调用生产入口，不被 HTTP 层截断。

---

## 三、核心结构设计

三层 + 两条离线管线：

```
浏览器 (Next.js 静态站)
   │ HTTP / SSE + JWT
   ▼
FastAPI 后端 (backend/)      鉴权 / 会话 / 线程状态机 / 审批协议 / 事件落库
   │ importlib 动态加载        （Batch 4：Redis 会话缓存 + run_id 幂等键，可选降级）
   ▼
medical_rag 引擎              Agent 决策循环 → 检索 → 精排 → 生成
   │
   ▼
format_data_clean.jsonl + Qdrant 分科室库 + BM25 pkl + SQLite/PostgreSQL + Redis
```

两个关键分层思想：

1. **执行过程与展示分离**：`messages` 表是"用户看到的文本"，`threads` / `events` 表是"Agent 怎么执行的"（状态机、工具轨迹、`seq` 游标、断点重放）。
2. **引擎不含医学业务**：工具只做机械动作（检索、查档案、建审批），医学逻辑集中在决策 prompt、生成 prompt 与确定性安全话术里，新增功能 = 新增 `FeatureSpec` + 注册工具，循环引擎零改动。

目录职责非常清晰：

| 目录/文件 | 职责 |
|---|---|
| `app/` + `components/medical/` | Next.js 外壳与医疗 UI 组件 |
| `lib/` | 前端 API / SSE / JWT / 会话客户端 |
| `backend/app/routers/` | HTTP 路由层（health/auth/ask/conversations/approvals/threads） |
| `backend/app/services/` | 业务层（RAG 引导、线程、审批、会话、认证、Redis 缓存编排） |
| `backend/app/db/database.py` | SQLAlchemy 数据访问层：8 张表全部 SQL（SQLite/PostgreSQL 双方言，DATABASE_URL 切换） |
| `backend/app/db/redis_client.py` | Redis 客户端（可选）：JSON 读写 + SET NX 幂等锁；redis 包懒加载、连接失败一次探测后 fail-open |
| `medical_rag/main.py` | 系统组装、route 收尾、生成兜底 |
| `medical_rag/kb_modules/` | 检索/生成/Agent/工具/科室路由等模块 |
| `data/` + `medical_rag/scripts/` | 离线清洗、建库、评测 |
| `docs/` | 架构梳理 + 面试问答 |

---

## 四、RAG 知识检索

### 4.1 离线链路（数据 → 索引）

**清洗管线**（`data/clean_pipeline.py`）五步：

1. 字段清洗：去 HTML/URL/控制字符；
2. 标签标准化：16 科室枚举外的标签归"其他"；
3. 精确去重：同 `source_id` 或同 `(question, answer)` 保留 score 最高；
4. **科室内近似去重**：问题向量余弦 ≥0.95 聚簇，簇内保留高分。关键设计是**只在科室内聚类**——"发烧"在内科和儿科是两个专业的合法问答，跨科室合并会误删；
5. 稳定 ID：按最终顺序生成 `c0000000` 起，可复现、支持幂等 upsert。

**建库**（`medical_rag/scripts/build_qdrant.py`）：

- 16 个科室各一个 collection（`medqa_00`~`medqa_15`），中文科室名经 `dept_index.json` 映射；
- Qdrant 点 ID = `uuid5(chunk_id)`，重复写入即覆盖；
- BM25 用 `question + answer` 建语料（药名/症状词可能只在答案里出现）；
- 自研 `InvertedBM25Retriever`（`indexing.py:23`）：把 BM25 的"文档→词"结构转成"词→postings 倒排"，用 numpy 向量化打分，号称与 `rank_bm25` 逐位一致，在线查询成本从全库扫描降为只扫命中词的文档；
- 产物：16 个科室内 BM25 + 1 个全库兜底 BM25（共 17 个 pkl）。

### 4.2 在线检索链路

`hybrid_search()`（`medical_rag/kb_modules/qdrant_retrieval.py:61`）：

```
查询
 ├─ 科室判定：LLM 分类（temperature=0、16 科室枚举约束、LRU 4096 缓存、异常回退"其他"）
 ├─ 向量路：只嵌入 question → 科室 collection top-10（question-to-question 语义匹配）
 ├─ BM25 路：科室倒排索引 top-10（question+answer 关键词匹配）
 ├─ RRF 融合：按 chunk_id 去重，rrf = Σ 1/(60+rank)
 │           再质量加权 final = rrf × (1 + 0.05 × (score - 4))
 ├─ 候选池：融合后取前 10
 └─ 精排：bge-reranker-base 对 (query, 候选问题) 打分 sigmoid → top-5
```

这里有一个**代码与文档不一致**需要指出：README 和 `docs/整体架构梳理.md` 仍写着"置信度闸门 + 未过闸门回退全库"，但当前代码（`qdrant_retrieval.py:1-10`）已经**移除硬阈值闸门**，改为把精排分数交给决策 LLM，由 LLM 综合内容相关性和精排分决定"换词重搜 / 追问 / 作答"。全库兜底代码（`search_all`、`bm25_full`）仍保留但生产链路未调用。建议尽快同步 README，否则会误导后续开发与面试表达。

### 4.3 生成与约束

`GenerationModule`（`generation.py`）的 prompt 注入四块：检索参考（≤3000 字）+ 历史 + 档案记忆 + 提案提示。安全约束是**代码级兜底**而非只靠模型自觉：

- 禁止确定性诊断与处方剂量；
- 不得由用药反推疾病；
- 急症固定句式"立即就医或拨打 120"，不允许改写；
- 结尾固定就诊建议句；
- `DISCLAIMER` 由代码确定性追加；
- 生成空/过短重试一次，仍失败回退固定话术（`main.py:56`）。

### 4.4 检索副产物（零额外 LLM 调用）

- **建议科室**：top-k 的 `label` 按 `rrf_score` 加权投票；
- **相关疾病**：聚合 `related_diseases` 去重取 6；
- **溯源 sources**：结构化返回，前端渲染卡片。

---

## 五、Agent 任务编排

这是项目最有设计感的部分，核心在 `agent_loop.py` + `harness.py`。

### 5.1 统一决策空间

`UNIFIED_SPEC`（`agent_loop.py:93`）定义了一个功能模板：决策 prompt + 6 个工具 + 3 轮预算 + 兜底动作。6 个工具分两类：

| 工具 | 类型 | 作用 |
|---|---|---|
| `search_medical_qa` | 非终结 | 检索知识库，写回 `ctx.chunks` |
| `query_record` | 非终结 | 按关键词查用户档案，写回 `ctx.record_entries` |
| `propose_record_write` | 非终结 | 创建档案写入审批，写回 `ctx.proposal` |
| `propose_medication_reminder` | 非终结 | 创建用药提醒审批 |
| `ask_clarification` | **终结** | 追问，`valid` 校验问题非空 |
| `reject` | **终结** | 拒答 |

提案类工具**故意设计为非终结**：提案后观察文本引导模型继续检索，循环自然结束时由兜底动作 `answer_proposal` 把"审批卡 + 检索作答"并行交付。这是很好的产品判断——用户既拿到知识，又看到待确认卡片。

### 5.2 循环机制

`AgentLoop.run()`（`agent_loop.py:339`）是一个生成器：

- **每轮 = 1 次 LLM 调用**：SystemMessage（决策 prompt）+ HumanMessage（档案摘要 + 上轮追问背景 + 历史 + 当前问题）；
- LLM 调工具 → yield `tool` 事件 → `ToolRegistry.execute()` 统一执行 → 观察文本截断后作为 ToolMessage 回填；
- LLM 不再调工具 = 宣告终结；终结型工具成功且载荷有效也立即终结；
- 最多 3 轮，超预算按 `_unified_fallback` 兜底。

兜底优先级（`agent_loop.py:81`）：

```
有提案 → answer_proposal（卡片+作答）
有检索证据 → answer
有档案查询结果 → record_answer
查了没命中 → record_guide
什么都没有 → clarify
```

### 5.3 Harness 与并发隔离

`harness.py` 的设计很干净：

- 注册表只存**无状态工具定义**（`Tool.build` 工厂）；
- 每次运行 `bind(names, ctx)` 生成绑定的 LangChain 工具，闭包持有本次 `RunContext`；
- 工具把结构化结果写进 `RunContext`，循环引擎据此判定终结动作；
- 未知工具/参数异常/执行异常全部转成**错误观察文本**反馈给 LLM，而不是抛异常中断。

这保证了多请求并发时状态不串扰，同时让 LLM 有机会自我纠错。

### 5.4 记忆体系

每轮后端取 `record_service.build_memory()` 按问题过滤压缩后的档案作为 `memory`（Batch 1：类别关键词 + 词面重叠 + 时间过滤，item 分组 + 截断 + 预算封顶）：

- 决策侧注入 `_user_content()`：理解"这个药"、构造检索词、防重复提议；
- 生成侧注入 `_memory_block()`：个性化作答；
- 但"档案里有什么"类问题仍强制走 `query_record`，不允许仅凭摘要回答——这是很关键的可信度设计。

### 5.5 审批协议

```
propose_* 工具 → record_provider 闭包 → approvals 表（pending，24h TTL）
      ↓ SSE meta.approval
前端 ApprovalCard → POST /api/approvals/{id}/decide
      ↓
db.decide_approval：幂等 409 + 同事务写 records / medication_reminders + 线程 completed
```

审批是**动作类操作的通用前置**，且 `make_provider` 每请求独立闭包，核心引擎不直接触碰数据库。

---

## 六、业务路由

项目里"路由"有三层含义，设计上是分开的：

### 6.1 HTTP 路由（FastAPI）

| 路由文件 | 接口 |
|---|---|
| `auth.py` | 注册 / 登录 / me |
| `ask.py` | `/api/ask` 一次性、`/api/ask/stream` SSE |
| `conversations.py` | 会话 CRUD + 消息追加 + 反馈 |
| `approvals.py` | 待办列表 + 审批决策 |
| `threads.py` | 线程状态 + 事件重放 |
| `health.py` | 公开健康检查 + 知识库统计 |

`main.py` 只做组装，业务逻辑不入口文件。

### 6.2 业务意图路由（Agent route 收尾）

决策循环的终结动作映射为 7 种 route（`main.py:210`）：

| route | 含义 | 产出 |
|---|---|---|
| `agent` | 健康问询 | 检索证据 → 流式生成，附 sources/科室/疾病 |
| `clarify` | 信息不足 | 追问，线程 `waiting_input`，下轮注入 `prior_clarification` |
| `out_of_scope` | 越界/要诊断处方 | 固定骨架 + LLM 简短原因 |
| `record_proposal` | 档案写入提案 | 审批卡 + 并行检索作答 |
| `medication_proposal` | 用药提醒提案 | 审批卡 + 并行检索作答 |
| `record_answer` | 档案查询命中 | 确定性拼装，零 LLM |
| `record_guide` | 档案未命中 | 引导话术 |
| `no_match` | 无证据兜底 | 固定话术 |

### 6.3 科室路由（检索层）

独立于业务路由：`DepartmentRouter.classify()` 用 LLM 做 16 分类，temperature=0、枚举约束、LRU 缓存、异常回退"其他"。它是**检索前置**，不参与用户可见的业务决策。

### 6.4 线程状态机

`thread_service` 管理一轮问答的执行生命周期：

```
running → waiting_input   （澄清挂起，保留快照）
running → awaiting_approval（提案挂起，保留 approval_id）
running → completed / failed
waiting_input → running   （用户补充后恢复，注入上轮追问）
awaiting_approval → completed（审批决策后）
```

线程与消息解耦，`events` 表带 `seq` 唯一索引，支持 `?after=` 断点重放。

---

## 七、前后端通信

### 7.1 通信契约

- **前端静态导出**：`output:'export'`，`NEXT_PUBLIC_API_URL` 构建期固化，改地址必须重新 build；
- **鉴权**：JWT 存 `localStorage`，所有业务请求带 `Authorization: Bearer`；401 时 `lib/auth.js` 清 token 并广播 `medical:unauthorized`，主组件退回登录页；
- **跨域**：后端 CORS 只放行 `FRONTEND_URL` 白名单，不依赖 Cookie 同站限制；
- **REST + SSE 双通道**：一次性 `/api/ask` 作为 SSE 不可用时的兜底，主链路走 `/api/ask/stream`；
- **幂等键**：请求体可选带 `run_id`（Batch 4），后端 Redis SET NX 占锁（24h TTL），重复提交返回 409 防重放；执行失败自动释放允许同键重试；前端暂未接入（旧客户端不传则无幂等保护）。

### 7.2 SSE 事件协议

后端 `_sse()`（`ask.py:22`）定义帧格式，前端 `askBackendStream`（`medicalApi.js:46`）手写解析：

```
event: tool   → 工具轨迹（transient，仅显示状态）
event: meta   → route / sources / department / related_diseases / approval / disclaimer
event: delta  → {"text": "增量"}
event: done   → 结束
event: error  → 错误
```

粗粒度事件带 `id: seq`（线程内序号），delta 不带；前端旧解析器只认 `event:` / `data:` 行，因此 `id:` 行向后兼容。解析按 `\n\n` 切块，再用 `TextDecoder` 流式解码。

### 7.3 前端状态机与体验

`MedicalAssistant.jsx` 的 `send()`（199 行）体现了几处成熟处理：

- **乐观渲染**：本地临时 id 先渲染，落库后 `swapMsgId` 替换为后端真实 id；
- **流式渲染**：meta 先到即插入助手消息（带 sources/科室/审批卡），delta 逐段 patch 文本；
- **工具状态**：`onTool` 把工具名映射成"正在检索知识库…/正在查询健康档案…"等 transient 文案；
- **错误分类**：429 限流、`TypeError` 网络不可达、普通问答失败三类提示；
- **撤销删除**：删除会话后 toast 提供"撤销"，并用旧消息重建；
- **审批卡**：`ApprovalCard` 按 `action_type` 区分档案/用药提醒，409 时标记"已失效"。

---

## 八、总体评价

### 设计亮点

1. **检索链路完整且可解释**：清洗 → 分科室 → 双路召回 → RRF → 精排 → 生成，每一环都有明确职责，且评测脚本走生产入口。
2. **Agent 编排是"受控"的**：工具声明 `terminal/action/valid`，引擎零医学逻辑；LLM 自由文本永远不能直接当医学回答，必须经过检索证据生成。
3. **动作类操作有审批边界**：档案写入和用药提醒都不能由模型直接落库，形成"提议—确认—执行"闭环，这是医疗场景非常必要的设计。
4. **执行与展示分离**：`threads/events` 让工具轨迹、状态机、断点重放成为一等公民，而不是塞进消息表。
5. **并发隔离做得到位**：工具注册表无状态、`RunContext` per-run、provider 闭包 per-request。

### 需要留意的问题

1. **文档滞后**：README 与架构文档仍描述"置信度闸门"和"17 个分科室 collection"，但代码已移除闸门，实际是 16 个科室 collection + 1 个全库 BM25。建议同步，避免误导。
2. **Qdrant 单进程锁**：本地嵌入式库同一时刻只能一个进程打开，建库与后端不能并行，部署时需要明确流程约束。
3. **中断/重连未闭环**：后端已提供 `threads/{id}/runs/{run_id}/events?after=` 断点重放接口，但前端尚未接入重连逻辑，`GeneratorExit` 时线程直接置 `failed`。
4. **科室路由多一次 LLM 调用**：虽然热点问题有缓存，但每次新问题都会增加一次分类延迟；当前移除全库兜底后，科室误判的召回风险需要靠精排和 LLM 充分性判断兜住。
5. **SSE 解析健壮性**：`JSON.parse(data)` 未包 try/catch，若某帧 data 不完整会直接抛错进入 error 分支（当前后端保证格式，风险较低）。

整体看，这是一个**结构分层清晰、检索与 Agent 编排有真实工程深度**的项目，尤其"分科室混合检索 + 精排 + 受控工具循环 + 审批协议"这套组合，比常见的"LangChain 拼一个 RAG demo"成熟很多。
