# 项目 Memory 架构分析

## 1. 项目当前的 Memory 架构

项目采用三类记忆：

```text
用户请求
 ├─ 会话记忆：conversation_service.build_history()
 ├─ 用户长期记忆：records 表 → memory 参数
 └─ 知识库记忆：Qdrant + BM25 → 检索证据
```

### ① 会话记忆：短期对话上下文

对话消息持久化在数据库中，每次请求通过 `build_history()` 取回近期历史：

- 默认保留最近 4 轮；
- 总长度限制约 1500 字符；
- 按完整的“用户问题 + 助手回答”进行裁剪；
- 过滤错误消息，并处理当前问题重复落库问题；
- 历史以 `HumanMessage / AIMessage` 形式注入 Agent 和生成 Prompt。

这属于典型的 **Sliding Window Memory（滑动窗口记忆）**，主要解决多轮对话中的指代理解，例如“这个药”“那我呢”。

### ② 用户长期记忆：结构化健康档案

用户确认后的疾病史、用药、过敏史等信息持久化到 `records` 表。每轮请求通过：

```python
memory = record_service.build_memory(user_id, question)
```

按问题过滤压缩档案（类别关键词 + 词面重叠 + 时间，item 分组 + 截断封顶），并注入两个位置：

- `AgentLoop`：辅助意图判断、指代消解、检索词构造、防止重复提案；
- `GenerationModule`：用于个性化回答。

档案写入采用：

```text
propose_record_write
        ↓
用户确认
        ↓
approvals 表
        ↓
事务写入 records
```

因此它是 **结构化长期记忆 + Human-in-the-loop 审批机制**，LLM 不能直接修改用户档案。

### ③ 知识库记忆：外部事实记忆

医疗知识不直接依赖模型记忆，而是通过 Qdrant 向量库、BM25 倒排索引、RRF 融合和 Reranker 精排获得外部知识证据，再交给生成模型回答。这部分本质上是 **RAG External Memory（检索增强外部记忆）**，用于降低模型幻觉。

Qdrant 保存的是医疗知识，不是用户个人记忆；用户健康档案保存在关系型数据库中。

## 2. 使用的主要技术

| 记忆类型 | 技术实现 |
|---|---|
| 短期记忆 | SQLAlchemy 持久化会话（SQLite/PostgreSQL）+ Redis 最近消息缓存（cache-aside，缺席自动回源）+ Sliding Window |
| 长期记忆 | 结构化 `records` 表 + 用户 ID 隔离 |
| 语义知识记忆 | Qdrant 向量检索 |
| 关键词记忆 | BM25 倒排索引 |
| Agent 上下文 | `RunContext` 运行级状态 |
| 记忆注入 | Prompt Memory Injection |
| 写入控制 | Approval Workflow + 事务写入 |
| 执行状态 | Thread 状态机 + Events 事件流 |

`RunContext` 是一次请求的临时工作记忆，保存当前问题、历史消息、检索结果、档案命中、澄清问题和提案结果。通过工具闭包绑定 `RunContext`，实现 **Per-request State Isolation（请求级状态隔离）**，避免并发请求之间发生内存串扰。

## 3. 当前设计的优势

### ① 记忆职责清晰

短期对话、长期档案和医疗知识分别存储，避免把所有内容都塞入 Prompt，属于较清晰的 **分层记忆架构**。

### ② 有效控制上下文长度

通过历史轮数、字符数、检索摘要数量和 Prompt 长度限制，降低 Token 消耗、上下文超限、LLM 延迟和无关历史干扰。

### ③ 用户档案不会被模型直接篡改

档案写入必须经过“LLM 提案 → 用户确认 → 审批状态变更 → 数据库事务写入”，同时支持过期、幂等和重复记录检查，适合医疗场景的高风险数据操作。

### ④ 医疗结论与个人记忆分离

档案只能提供用户背景，医学结论仍然必须来自检索证据，避免模型根据“用户正在服药”直接推断其疾病。

### ⑤ 并发请求状态隔离

全局工具注册表保存无状态定义，每次请求重新绑定工具和 `RunContext`，能够减少共享变量造成的并发污染。

### ⑥ 具备可审计性

会话消息、线程状态、工具事件和审批事件分别保存，能够进行工具调用追踪、任务状态恢复、SSE 断点重放和医疗操作审计。

## 4. 当前存在的问题与改进方案

### 问题一：长期记忆每轮全量加载

当前每轮调用 `db.query_records(user_id, None)`，将用户全部档案加载到内存并注入 Prompt，可能造成 Prompt 变长、Token 消耗增加、无关档案干扰和敏感信息暴露范围扩大。

改进方式：只加载当前主题相关档案；按 `item`、关键词和时间过滤；增加 `importance`、`last_used_at`、`status` 字段；将记忆分为核心档案和可选档案；对历史档案做摘要压缩；对大型档案引入独立的 Memory Retriever。

推荐流程：

```text
当前问题 → Memory Retriever → 相关档案 Top-K → 注入 Agent 和 Generator
```

### 问题二：当前 Memory 主要是关键词匹配，不是语义记忆

`query_records()` 使用 `item LIKE ? OR value LIKE ?`，对明确关键词有效，但对同义词、隐含表达和复杂关系支持有限。

改进方式：对档案条目生成 Embedding；使用 Qdrant 或 pgvector 保存用户级记忆向量；采用关键词检索 + 向量检索的 Hybrid Retrieval；对疾病、药物、症状建立实体关系；使用 Reranker 对候选记忆重新排序。

### 问题三：记忆缺少版本和冲突处理

用户状态发生变化时，系统需要区分新增事实、否定事实和旧记录失效，否则可能同时保留冲突信息。

改进方式：增加 `memory_id`、`version`、`status`、`valid_from`、`valid_to`、`source`、`confidence` 和 `updated_at` 字段，采用 **Event Sourcing 或版本化记忆**。

### 问题四：记忆真实性过度依赖用户输入

可能存在用户输入错误、药名拼写错误、过时健康状态、代他人描述和记录来源不明确等问题。

改进方式：记录 `source=user / doctor / imported`；增加时间和置信度；对药品名、疾病名做标准化；对高风险条目要求二次确认；对长期未更新内容提示重新确认。

### 问题五：SQLite 不适合高并发写入

WAL 能改善读写并发，但 SQLite 仍存在单写者限制、写事务排队、高并发锁竞争、事件表膨胀和横向扩容困难等问题。

改进方式：生产环境迁移到 PostgreSQL；使用连接池和事务隔离；对 `user_id`、`conversation_id`、`thread_id`、`created_at` 建索引；事件表按时间或租户分区；审计事件异步写入消息队列；使用 Redis 缓存会话热数据；读写分离，查询使用只读副本。

> 状态（2026-12-13，Batch 3/4 已落地）：数据访问层已重写为 SQLAlchemy（SQLite 开发 / PostgreSQL 生产双方言，`DATABASE_URL` 切换，PG 内置连接池 `DATABASE_POOL_SIZE`/`DATABASE_POOL_OVERFLOW` + `pool_pre_ping`），`scripts/migrate_db.py` 一次性数据迁移。Batch 4：Redis 会话最近消息缓存（`conversation_id → 最近 20 条`，cache-aside + 写路径失效，归属校验防越权）+ `run_id` 幂等键（SET NX，重复提交 409，Redis 缺席 fail-open 降级）；memory 快照不做缓存（词面过滤毫秒级、失效难管）。剩余：事件表分区、MQ 异步审计、会话分布式锁、事件异步批量落库。

## 5. 高并发场景下的问题与方案

### 当前瓶颈

```text
并发请求
  ↓
每轮查询完整档案
  ↓
SQLite 读写
  ↓
LLM 多轮 Tool Calling
  ↓
事件逐条落库
```

主要瓶颈包括 SQLite 写锁、每轮全量读取用户档案、多次 LLM 调用、SSE 长连接、事件同步落库以及本地嵌入式 Qdrant 的进程访问限制。

### 推荐架构

```text
API Gateway
    ↓
FastAPI Stateless Workers
    ├─ Redis：会话缓存、短期 Memory、幂等键
    ├─ PostgreSQL：用户档案、审批、会话、事件
    ├─ Qdrant Cluster：知识库与语义记忆
    ├─ MQ：事件、审计、异步任务
    └─ LLM Gateway：限流、重试、熔断、负载均衡
```

具体措施：

- Agent Worker 无状态化；
- `RunContext` 只存在于当前请求；
- 会话历史放入 Redis（已落地：最近消息缓存，见问题五状态），数据库作为持久化源；
- 采用 `user_id + conversation_id` 作为缓存键；
- 对重复请求使用幂等键（已落地：可选 `run_id`，Redis SET NX 占锁 + 24h TTL）；
- 对同一会话使用分布式锁，避免消息乱序；
- 工具调用设置超时、重试和熔断；
- 将事件写入 MQ 后异步批量落库；
- SSE 采用独立连接层或异步 Worker；
- 限制单用户并发 Agent 数，防止 LLM 请求打爆系统。

## 6. 海量数据场景下的问题与方案

### 用户档案海量增长

问题包括 `LIKE '%keyword%'` 难以利用普通 B-Tree 索引、每用户全量加载不适合大档案、Prompt 无法容纳全部记忆以及历史事件表持续膨胀。

解决方案：使用 PostgreSQL `GIN + pg_trgm` 或全文检索；对结构化字段建立联合索引；档案按用户或租户分区；使用冷热数据分层；历史事件归档到对象存储或 ClickHouse；只返回 Memory Top-K；对长期记忆进行周期性摘要和压缩。

### 医疗知识库海量增长

问题包括单机 Qdrant 内存和磁盘压力增大、向量检索延迟上升、BM25 索引构建成本提高以及更新期间影响在线服务。

解决方案：迁移 Qdrant Server/Cluster；按科室、租户或数据版本分 collection；使用 payload index、分片和副本；采用批量 upsert 和异步索引更新；使用 blue-green index 或版本化 collection；对热门查询增加缓存；对低频历史数据进行冷热分层；在线检索只返回候选 Top-K，再进行精排。

## 7. 总结

项目采用“**会话滑动窗口 + 结构化健康档案 + RAG 外部知识库**”的分层 Memory 架构：通过 SQLAlchemy（SQLite/PostgreSQL）持久化会话和用户档案，使用 Qdrant、BM25 和 Reranker 管理医疗知识，通过 Prompt Memory Injection 注入 Agent 与生成模块，并利用 `RunContext` 实现请求级状态隔离。会话最近消息已接 Redis 缓存（缺席降级直连数据库）。当前方案适合中小规模部署；面向高并发和海量数据，可进一步演进为向量化长期记忆、Qdrant 集群、消息队列异步审计和分层索引架构。
