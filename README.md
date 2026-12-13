# 华佗医疗智能助手

基于 **Huatuo-Lite 开源医疗问答库（177,703 条真实问答）** 的 RAG 医疗问答系统：Next.js 前端 + FastAPI 后端 + Qdrant 分科室向量库/BM25 混合检索 + LLM 生成（OpenAI 兼容协议）。回答附参考问答溯源、建议科室与相关疾病提示。

> 演示项目：回答仅供健康参考，不能替代执业医师的面诊、诊断与治疗建议。如有不适请及时到正规医疗机构就诊。

## 功能特性

- **智能医疗问答**：SSE 真流式输出；先检索后作答，回答基于知识库真实医生问答生成；支持多轮对话（历史注入 + 档案记忆个性化）
- **统一决策 Agent**：侧边栏单入口，模型按消息自行路由（健康问询 / 档案登记 / 档案查询 / 用药提醒 / 澄清反问 / 越界拒答 6 个决策选项）；档案与用药提醒走"提议 → 确认卡 → 落库"审批链路；流式期间展示工具轨迹
- **入库前数据清洗**：字段清洗 → 科室标签标准化 → 精确去重 → 科室内近似去重（向量余弦聚类）→ 稳定 ID，一键 `data/clean_pipeline.py`
- **分科室检索**：检索前先由 LLM 判定科室（16 科室，带缓存），只在对应科室库内混合检索；闸门未过自动回退全库检索兜底
- **质量分层检索**：Qdrant 向量（bge-small-zh-v1.5，仅嵌入问题）+ jieba-BM25（问题+答案，倒排索引）→ RRF 融合 → 按数据集 score(4/5) 加权 → 置信度闸门（双信号 OR）
- **智能导诊**：对 top-k 检索结果按 rrf 分数加权投票，给出建议科室（16 个科室标签）
- **相关疾病提示**：聚合检索结果的 related_diseases 字段，去重取前 6
- **相似病例展示**：每条回答附参考 QA 卡片，点击打开抽屉查看医生原始回答
- **知识库概览**：总量/科室分布/平均回答长度统计（来自后端实测），score=5 样例可搜索、按科室筛选
- **用户认证**：注册/登录 + JWT（HS256，7 天有效，localStorage 存储），全部业务接口需登录
- **会话管理**：后端 SQLAlchemy 持久化（SQLite 默认 / PostgreSQL 可选）+ Redis 最近消息缓存（可选，缺席自动回源）+ 按用户 id 隔离；多会话、删除可撤销、消息反馈

## 技术栈

| 层 | 技术 |
| --- | --- |
| 前端 | Next.js 15（App Router，`output: 'export'` 静态导出）、React 19、Tailwind CSS v4、anime.js 4 |
| 后端 | FastAPI + uvicorn，SSE 流式接口，JWT（PyJWT）用户认证，SQLAlchemy（SQLite/PostgreSQL）用户与会话存储，Redis 会话缓存 + run_id 幂等键（可选） |
| RAG | LangChain 模块骨架：ingestion / qdrant_store / qdrant_retrieval / department_router / agent_loop / generation |
| 检索 | Qdrant（本地嵌入式，17 个分科室 collection）+ 倒排 BM25（分科室 + 全库兜底），RRF 融合 + score 加权 + 科室路由 + 置信度闸门 |
| 模型 | 嵌入 BAAI/bge-small-zh-v1.5（本地 HF 缓存，离线加载）；生成 deepseek-flash-2（OpenAI 兼容端点，`API_BASE_URL` 可配，默认 `https://api.llm.ustc.edu.cn/v1`，temperature 0.2） |
| 数据 | 清洗产物 `Huatuo-Lite/format_data_clean.jsonl`（question / answer / score / label / related_diseases + 稳定 chunk_id） |

## 快速开始

> **仓库不含大体积文件**：Qdrant 库 `medical_rag/qdrant_db/`、清洗产物 `Huatuo-Lite/format_data_clean.jsonl` 与数据集 `Huatuo-Lite/format_data.jsonl`（约 132MB，开源可下载）均已在 `.gitignore` 中排除。克隆后需按下面步骤自行准备数据并构建。

### 1. 准备数据集与 Python 依赖

从 HuggingFace 下载 [FreedomIntelligence/Huatuo26M-Lite](https://huggingface.co/datasets/FreedomIntelligence/Huatuo26M-Lite) 的 `format_data.jsonl`，放到 `Huatuo-Lite/format_data.jsonl`（仓库已保留该目录的 `README.md` 与 `my_dataset.py`）。国内网络可用镜像 `hf-mirror.com`，或直接运行 `python data/download_data.py`。

```bash
# Python 依赖（建议 conda/venv 独立环境）
pip install -r medical_rag/requirements.txt   # RAG 引擎
pip install -r backend/requirements.txt       # FastAPI 后端（fastapi/uvicorn/PyJWT/dotenv/SQLAlchemy/psycopg/redis）
```

### 2. 数据清洗 + 构建分科室向量库（首次必须，CPU 嵌入 17.8 万条约需数十分钟）

```bash
python data/clean_pipeline.py                 # 清洗：字段清洗/标签标准化/去重/稳定ID + 问题向量缓存
python medical_rag/scripts/build_qdrant.py    # 分科室 Qdrant collection + 分科室/全库倒排 BM25
```

产物：`Huatuo-Lite/format_data_clean.jsonl` + `clean_embeddings.npz`（清洗），`medical_rag/qdrant_db/`（Qdrant 库 + BM25 pkl）。之后启动直接加载，不再重建。（示例命令中的 `python` 替换为你的环境解释器，如 `D:/miniconda/envs/all-in-rag/python.exe`。注意：qdrant_db 同一时刻只允许一个进程打开，构建期间不要启动后端。）

### 3. 启动后端（仓库根目录）

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- 先复制 `medical_rag/.env.example` 为 `medical_rag/.env`，填入 `API_KEY`（OpenAI 兼容端点的密钥）与 `API_BASE_URL`（默认 `https://api.llm.ustc.edu.cn/v1`，代码有同名默认值兜底）；override=True 为唯一权威来源。
- 前端地址从 `backend/.env` 的 `FRONTEND_URL` 读取（用作 CORS 跨域白名单，默认 `http://localhost:3000`）；同文件还须配置 `JWT_SECRET`（JWT 签名密钥，缺失则启动报错）。模板见 `backend/.env.example`。监听 host/port 由 uvicorn 命令行控制。

### 4. 启动前端

```bash
npm install
npm run dev
```

打开 <http://localhost:3000>。前端 API 基址由根 `.env` 的 `NEXT_PUBLIC_API_URL` 配置（默认 `http://localhost:8000`，模板见 `.env.example`）；后端未启动时展示样例数据并给出错误气泡。

> **部署注意**：前端为静态导出（`output: 'export'`），`NEXT_PUBLIC_API_URL` 在 **构建期** 注入，改地址后须重新 `npm run build`。身份走 JWT（Authorization 头），不再受 Cookie 同站限制；只需把前端地址设为后端 `backend/.env` 的 `FRONTEND_URL`（CORS 白名单），并配置 `JWT_SECRET`。

### 生产构建

```bash
# 先在根 .env 设好 NEXT_PUBLIC_API_URL（指向部署后的后端地址），再构建
npm run build      # 静态产物输出到 out/，用任意静态服务器托管
```

注意：不要在 dev 服务器运行时执行 build——两者共享 `.next` 缓存会冲突。

## API 一览

| 接口 | 说明 |
| --- | --- |
| `GET /api/health` | 就绪状态 + 知识库统计（总量/科室分布/平均分等），公开 |
| `POST /api/auth/register` | 注册 `{username, password}` → `{token, user}`（用户名 2-32 字符，密码 ≥6 位） |
| `POST /api/auth/login` | 登录 `{username, password}` → `{token, user}` |
| `GET /api/auth/me` | 校验 token，返回当前用户（需 `Authorization: Bearer`） |
| `POST /api/ask` | 一次性问答 `{question, conversation_id?}` → `{answer, sources, department, related_diseases, route, rewritten_query, approval?}`（需登录；带 conversation_id 时加载本人会话历史做多轮） |
| `POST /api/ask/stream` | SSE 流式：`tool`（Agent 工具轨迹）→ `meta`（溯源/科室/疾病/改写查询/审批卡）→ `delta`（文本增量）→ `done` / `error`（需登录；多轮同上；澄清追问时 `meta.route="clarify"`、无溯源） |
| `GET /api/approvals/pending`、`POST /api/approvals/{id}/decide` | 档案写入/用药提醒审批卡：查询待办、approve/reject 决策 |
| `/api/conversations*`、`/api/messages*` | 会话与消息 CRUD（按 JWT 用户 id 隔离，id 由后端生成；需登录） |

## 项目结构

```
app/                        Next.js 外壳：layout / page / globals.css（唯一 CSS 入口）
components/medical/         前端组件：MedicalAssistant 主外壳、AuthPanel（登录/注册）、ChatPanel、
                            ChatMessage（流式）、KnowledgePanel、SourceDrawer、Sidebar、Icons
data/medicalKnowledge.js    内容层：助手信息、科室卡片、热门问题、score=5 样例、兜底统计
data/download_data.py       服务器步骤1：HF 镜像下载全量 format_data.jsonl
data/clean_pipeline.py      服务器步骤2：入库前清洗（字段清洗/标签标准化/去重/稳定ID/向量缓存）
lib/config.js               前端 API 基址（NEXT_PUBLIC_API_URL，构建期注入）
lib/auth.js                 JWT 客户端：token 存取（localStorage）+ 注册/登录/me + 401 广播
lib/medicalApi.js           后端客户端：health / ask / SSE 流式解析（带 Bearer 头）
lib/medicalStore.js         会话 CRUD 客户端（带 Bearer 头）
.env / .env.example         前端配置（NEXT_PUBLIC_API_URL）
backend/                    FastAPI 后端（分层结构，入口 backend.app.main:app）
  app/main.py               只做组装：创建 app、挂中间件、include 路由、lifespan
  app/core/                 config.py（Settings/环境加载）、logging.py（setup_logging）
  app/db/database.py        SQLAlchemy 连接/init_db + 用户与会话 CRUD（默认 backend/data/medical_assistant.db，DATABASE_URL 切 PG）
  app/db/redis_client.py    Redis 客户端（可选，缺席降级）：JSON 读写 + SET NX 幂等锁
  app/schemas/              Pydantic 模型：auth / ask / conversation
  app/services/             业务逻辑：rag_service（RAG 引导）、auth_service（JWT）、conversation_service、
                            record_service（审批协议）、thread_service（线程状态机）、cache_service（会话缓存 + 幂等键编排）
  app/routers/              APIRouter：health / auth / ask / conversations / approvals / threads + deps
  requirements.txt          后端运行依赖（RAG 依赖另见 medical_rag/requirements.txt）
backend/.env / .env.example 后端配置（FRONTEND_URL CORS 白名单、JWT_SECRET）
medical_rag/                RAG 引擎（不依赖 FastAPI，后端 importlib 动态加载）
  config.py                 MedicalConfig（数据/库路径、模型、top_k、闸门阈值）
  main.py                   MedicalSystem：统一决策循环 → 检索 → 闸门 → 生成（含流式）
  kb_modules/               ingestion / qdrant_store / qdrant_retrieval / department_router /
                            indexing（倒排BM25）/ retrieval（RRF融合）/ agent_loop / harness / generation
  scripts/build_qdrant.py   离线构建器（读清洗产物，写 qdrant_db 分科室库 + BM25 pkl）
  scripts/eval_unified_e2e.py  统一决策循环端到端评测（81 题七类行为）
  scripts/eval_generation.py   生成侧同模型 A/B 盲评（60 题基线）
  qdrant_db/                分科室 Qdrant 库 + BM25 产物（本地构建，不入库）
Huatuo-Lite/                数据集目录（README.md / my_dataset.py 入库；
                            format_data.jsonl 约 132MB 需自行下载，不入库；
                            format_data_clean.jsonl / clean_embeddings.npz 清洗产物，不入库）
```

## 检索与生成机制

1. **入库前清洗**（`data/clean_pipeline.py`）：字段清洗（去 HTML/URL/控制字符）→ 科室标签标准化（非法标签归"其他"）→ 精确去重（同 source_id 或同问题+答案）→ 科室内近似去重（问题向量余弦 ≥0.95 聚簇，簇内保留 score 最高者；跨科室不合并——同一问题在不同科室是不同专业的合法问答）→ 稳定 ID（c0000000 起）。
2. **科室路由**：检索前 LLM 判定科室（16 科室枚举约束 + LRU 缓存），只在该科室 collection/BM25 内召回。
3. **双路召回**：向量路只嵌入问题（question-to-question 语义匹配）；BM25 路索引问题+答案（药名/症状词可能只出现在答案里），采用倒排索引 InvertedBM25Retriever（numpy 向量化打分，分数与原 rank_bm25 逐位一致）。各取 top-10。
4. **RRF 融合**：按 chunk_id 去重，`rrf = Σ 1/(60+rank)`。
5. **质量加权**：`final = rrf * (1 + 0.05 * (score - 4))`，score=5 的医生优质回答获得约 5% 提升。
6. **置信度闸门**（双信号 OR）：top-1 rrf 共识分 ≥0.028 **或** 向量最近邻 1-cos 距离 ≤0.28 即放行；不过闸门回退全库检索重排（路由误判不杀召回），最终仍不过则固定话术。
7. **导诊与疾病**：top-5 结果按 final 分数对 label 加权投票得建议科室；related_diseases 聚合去重取前 6——零额外 LLM 调用。
8. **生成约束**：提示词禁止给出确定性诊断与处方剂量；急症症状优先提示拨打 120；上下文最多 3000 字符，每条参考带【参考i】科室|评分标记；结尾固定就诊建议句。

## 已知限制

- 数据集为历史开源问答，非权威临床指南；score=4 占 87%，存在少量噪声回答
- 答案偏短（平均百余字），不适合深度科普；急诊科样本极少，不做急症分诊
- 生成端点为本地部署的 OpenAI 兼容服务，限速取决于部署配置
- 置信度闸门的 1-cos 距离阈值（0.28）为迁移临时值，待评测扫参标定
- 科室路由依赖 LLM 判定，误判时靠全库兜底保护召回，但会多一次全库检索开销

## 声明

本项目为演示用途，所有回答不构成医疗建议；具体诊疗请以正规医疗机构执业医师意见为准。
