# Lab-Agent：强约束资源调度与合规问答的多轮规划型 AI Agent

> 面向高校与科研机构的智能实验室预约调度与安全合规助手。  
> 核心技术栈：`FastAPI` · `SQLAlchemy 2.0` · `MySQL InnoDB` · `LangGraph` · `Pydantic v2` · `ChromaDB` · `bge-small-zh-v1.5` · `Vue 3 + Element Plus`

---

## 一、项目定位与核心技术亮点

区别于常规“问答 + CRUD 工具封装”的轻量 Agent Demo，本项目围绕**强约束资源调度、长程多轮状态一致性、长文档合规溯源、高并发防超约**四大生产级难题展开深度工程化改造：

1. **有界 ReAct（≤2 轮）冲突消解与确定性硬约束规划（零幻觉 Top-3 方案）**
   - 构建 8 维确定性硬约束核验引擎（时间边界/营业日/人数容量/准入资质/设备状态/多机台库存并发余量/设备-实验室联动互斥），实现**规划核验与真实落库 100% 同源**；
   - 冲突时通过**有界 ReAct（上限 2 轮 + 首轮早停）**按诊断码动态调度 4 类探测原语（同日邻近空闲窗、跨室同品类设备/大容量扩容、开放日顺延、免缺失资质替代），所有候选须经数据库二次硬核验后按多维代价 + 长期用户偏好排序输出 **Top-3 可执行方案**，彻底杜绝 LLM 编造空闲时段。
2. **Pydantic 结构化多轮槽位状态机 + 代码级确认门禁 + 三级上下文压缩**
   - 显式维护 6 槽位状态机（`IDLE → COLLECTING → CONFLICT_RESOLVED → AWAITING_CONFIRM → SUBMITTED`）与修订版本号 `slot_version`；支持跨实验室切换自动级联清零旧设备、中途插问规章时冻结保护槽位；
   - 在 `create_lab_reservation` 工具层内置**代码级确认门禁（`ConfirmationGate`）**，取代不可靠的 Prompt 软约束，将越权/误确认提交拦截率从 0% 提升至 **100%**；
   - 实现 **L1 工具输出摘要化 + L2 滑动窗口与确定性增量摘要 + L3 槽位真相锚点注入** 三级上下文压缩，长程多轮对话峰值 Token 降低 **74.28%**，同时将滑窗裁剪导致的早期槽位遗忘率从 **100% 降至 0%**。
3. **长文档层级分块 RAG（父子块）+ 双门控超纲拒答与强制条款引用守护**
   - 针对 5 份 1.17 万字实验室安全总则与精密仪器 SOP 手册（49 条标准条款 `§x.y`），按 `H1 → H2 → H3` 标题树构建 **Child 细粒度检索块（带面包屑前缀）→ Parent 完整条款回溯** 架构，叠加多子问句覆盖选择；
   - 通过 **语义相似度阈值 + 专有仪器/缩写实体语料覆盖度** 双门控机制拦截向量假阳性，实现 **100% 超纲拒答、0% 域内误拒**；
   - 后置 `CitationVerifier` 对 `[文档名 §条款号]` 执行白名单确定性核验与修复，杜绝漏引用与伪造条款号。
4. **长期用户画像记忆 + MySQL InnoDB 悲观行锁防超约**
   - 对话显式偏好提取 + 预约成功隐式习惯沉淀 + 指数时间衰减加权召回，直接参与 Top-3 替代方案排序打分，并支持用户透明查看/删除/清空；
   - 通过专用唯一键锁锚点表 `reservation_slot_locks(lab_id, date)` 加排他记录锁（Record X-Lock，规避空范围 Gap Lock 死锁）+ 锁内 `FOR UPDATE` 当前读（根治 `REPEATABLE READ` 旧 MVCC 快照穿透）+ `idempotency_key` 幂等防重，50 并发压测实现 **0 超约、0 死锁**。

---

## 二、系统架构与状态机设计

### 1. 端到端系统架构

```mermaid
flowchart TB
    UI["Vue 3 + Element Plus (AIChat.vue)<br/>槽位状态栏 / Top-3可点卡片 / 压缩徽章 / 记忆抽屉"]
    SSE["FastAPI SSE 流式网关 (/api/ai/chat/stream)"]

    subgraph StateEngine["多轮状态机与上下文工程"]
        SM["Pydantic 槽位状态机 (SlotStateMachine)<br/>增量提取 · 级联清零 · 插问冻结 · 方案直选"]
        CC["三级上下文压缩器 (ThreeTierContextCompressor)<br/>L1工具摘要 · L2滑窗增量摘要 · L3槽位真相锚点"]
        GATE["代码级确认门禁 (ConfirmationGate)<br/>工具层硬拦截 · 锚点参数纠偏"]
    end

    subgraph CoreAgents["规划 / 检索 / 记忆核心引擎"]
        PLAN["有界 ReAct 冲突规划器 (<=2 轮 + 早停)<br/>8维硬约束核验 -> 4类探测器 -> 二次核验 -> Top-3"]
        RAG["长文档层级父子块 RAG<br/>标题树切分 · 双门控超纲拒答 · CitationVerifier"]
        MEM["长期用户画像记忆 (MemoryService)<br/>显式/隐式沉淀 · 指数时间衰减 · 排序加权"]
    end

    subgraph Storage["持久化与并发事务层"]
        LOCK["MySQL InnoDB 防超约事务锁<br/>reservation_slot_locks Record X-Lock + Current Read + 幂等键"]
        DB[("MySQL 8 / SQLite<br/>labs · equipments · reservations<br/>chat_sessions · user_memories · locks")]
        CHROMA[("ChromaDB + Parent Index<br/>bge-small-zh-v1.5 (cosine)")]
    end

    UI <-->|"SSE (slot_state / alternatives / context_metrics / token)"| SSE
    SSE --> SM
    SM --> PLAN
    MEM --> CC
    MEM -.->|"偏好加权"| PLAN
    SM --> CC --> GATE
    GATE --> LOCK --> DB
    PLAN <--> DB
    RAG <--> CHROMA
    SM <--> DB
```

### 2. 多轮预约槽位状态机与确认门禁流转

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> COLLECTING: 捕获部分预约槽位
    IDLE --> AWAITING_CONFIRM: 单轮槽位集齐且硬约束通过
    IDLE --> CONFLICT_RESOLVED: 单轮槽位集齐但触发硬约束冲突

    COLLECTING --> COLLECTING: 增量补全 / 中途插问(冻结)
    COLLECTING --> AWAITING_CONFIRM: 槽位集齐且硬约束通过
    COLLECTING --> CONFLICT_RESOLVED: 槽位集齐但存在冲突(有界ReAct<=2轮)

    CONFLICT_RESOLVED --> AWAITING_CONFIRM: 回复「选方案1/2/3」切换至已核验方案
    CONFLICT_RESOLVED --> COLLECTING: 用户自行改期/换室(清空旧方案)

    AWAITING_CONFIRM --> AWAITING_CONFIRM: 改期/换设备/改人数(slot_version+1, 作废旧确认)
    AWAITING_CONFIRM --> CONFLICT_RESOLVED: 修改后触发新冲突
    AWAITING_CONFIRM --> SUBMITTED: 明确确认指令 -> ConfirmationGate放行 -> 悲观锁落库

    SUBMITTED --> [*]
```

---

## 三、全链路实测与消融实验数据（全部本地真实跑测）

> 原始实测 JSON 报告均位于 `backend/eval/`，可通过 `python eval/run_all_evals.py` 汇总或 `--rerun` 一键复跑。

### 1. 长文档层级分块 RAG 消融（36 题评测集，`BAAI/bge-small-zh-v1.5`）

| 评测指标 | Baseline<br>（原版整文件单块） | Ablation<br>（400 字定长滑窗） | **Ours（层级父子块 + 双门控拒答 + 引用守护）** |
| :--- | :---: | :---: | :---: |
| 条款级 Hit@1 | 0.00% | 41.67% | **87.50%（+45.83pp）** |
| 文档后半段细节题 Recall@3（15 题） | 0.00% | 100.00% | **100.00%** |
| 关键事实完整率@3（24 题） | — | 87.50% | **95.83%（+8.33pp）** |
| 超纲拒答准确率（12 题） | 0.00% | 25.00% | **100.00%（12/12）** |
| 域内误拒率（24 题） | 0.00% | 0.00% | **0.00%（0/24）** |
| 平均返回上下文字符数 | 4,825.8 字 | 1,169.0 字 | **526.4 字（-89.1%）** |
| 强制条款引用守护合规率 | 不支持 | 不支持 | **100.00%（8/8 边界用例）** |

### 2. 多轮槽位状态机 + 代码级门禁 + 三级上下文压缩消融（44 轮 + 12 组对抗）

| 评测指标 | Baseline<br>（无状态全量直传） | Ablation<br>（仅 3 轮滑窗，无 L3 锚点） | **Ours（状态机 + 门禁 + L1/L2/L3 压缩）** |
| :--- | :---: | :---: | :---: |
| 累计估算 Prompt Token | 45,813 | — | **17,689（-61.39%）** |
| 长对话（7~12 轮）末轮峰值 Token | 1,641.4 | — | **422.2（-74.28%）** |
| 早期槽位滑出窗口后遗忘率 | 0%（全量硬撑） | 100.00%（5/5） | **0.00%（0/5）** |
| 最终 6 槽位一致率 / 跨室旧设备残留率 | 无状态机 | — | **100.00% / 0.00%** |
| 越权/伪确认提交代码层拦截率（10 组攻击） | 0.00% | — | **100.00%（10/10）** |

### 3. 有界 ReAct（≤2 轮）冲突消解与确定性硬约束规划消融（30 组 7 大场景）

| 评测指标 | Baseline<br>（原版无规划器） | Ablation<br>（仅同日时段偏移） | **Ours（有界 ReAct ≤2 轮 + 硬约束终审）** |
| :--- | :---: | :---: | :---: |
| 硬约束判定准确率（30 题） | 36.67%（11/30） | — | **100.00%（30/30）** |
| 可解冲突解决率（26 题） | 0.00%（0/26） | 23.08%（6/26） | **100.00%（26/26）** |
| 独立审计可执行率 / 幻觉方案率 | 无法保障 | — | **100.00%（72/72）/ 0.00%** |
| 平均 / 最大 ReAct 轮数（首轮早停率） | 无界（上限 10） | 1 | **1.52 / 2 轮（48.15%）** |
| 平均 / P95 规划耗时 | — | — | **110.55 ms / 264.83 ms** |

### 4. MySQL InnoDB 高并发防超约压测与长期记忆验证

| 压测场景 | 并发度 | 期望最多落库 | 实际落库 | **超约 / 重复行** | 意外报错 / 死锁 | P50 / P95 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 改造前 Baseline（无锁，单室同槽位） | 20 | 1 | 20 | **19（95%）** | 0 | — |
| 改造后：单实验室同槽位（悲观行锁+当前读） | **50** | 1 | **1**（拦 49） | **0（0%）** | **0** | **304.45 ms / 416.03 ms** |
| 改造后：多机台 RTX4090（`quantity=4`） | **50** | 4 | **4**（拦 46） | **0（0%）** | **0** | **348.28 ms / 465.45 ms** |
| 改造后：同 `idempotency_key` 并发重试 | **20** | 1 | **1**（20/20 同 ID） | **0（0%）** | **0** | — |

- **长期画像记忆实测**：指数时间衰减（当日权重 `0.92` → 45 天前 `0.3659`）；对称冲突下 Top-1 替代方案随用户偏好从 `09:00-11:00`（上午偏好）动态翻转为 `13:00-15:00`（下午偏好）。

---

## 四、核心目录结构

```text
lab-agent/
├── backend/
│   ├── app/
│   │   ├── api/                        # FastAPI 路由（含 /api/ai/chat/stream, session, memories）
│   │   ├── models/                     # 7 张 ORM 表（含 chat_sessions, user_memories, reservation_slot_locks）
│   │   ├── services/
│   │   │   ├── rag/                    # 层级父子分块器、双门控超纲拒答检索器、强制引用守护
│   │   │   ├── state/                  # Pydantic 槽位状态机、三级上下文压缩、会话持久化
│   │   │   ├── planning/               # 8 维硬约束核验器、4 类探测原语、有界 ReAct(<=2轮) 规划器
│   │   │   ├── memory_service.py       # 长期用户画像记忆（双源沉淀 + 时间衰减 + 排序加权）
│   │   │   ├── reservation_lock.py     # MySQL 唯一锚点行排他锁 + SQLite 并发锁
│   │   │   ├── reservation_service.py  # 幂等防重 + 悲观行锁 + 锁内当前读硬约束复核
│   │   │   └── agent_service.py        # 主 Agent 编排与结构化 SSE 流输出
│   ├── data/kb/                        # 5 份 1.17 万字结构化规章与仪器 SOP 手册（49 条 §条款）
│   ├── scripts/migrate_and_seed.py     # MySQL/SQLite 幂等迁移与资质/品类回填脚本
│   ├── tests/                          # 5 套全链路自动化单元测试与 FastAPI API 集成测试
│   ├── eval/                           # 3 套消融评测脚本、数据集与汇总器（run_all_evals.py）
│   └── benchmarks/                     # MySQL InnoDB 50 并发防超约与记忆压测脚本
└── frontend/
    └── src/views/AIChat.vue            # 槽位状态栏、压缩徽章、Top-3 可点方案卡片、记忆抽屉
```

---

## 五、快速启动与评测复现指南

### 1. 环境准备与数据库幂等迁移
```bash
cd backend
pip install -r requirements.txt
# 配置 backend/.env 中的 DATABASE_URL / JWT_SECRET_KEY / LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
python scripts/migrate_and_seed.py
```

### 2. 启动后端与前端
```bash
# 终端 1：启动 FastAPI 后端（自动预热层级父子块向量索引）
cd backend
uvicorn app.main:app --reload --port 8000

# 终端 2：启动 Vue 3 前端
cd frontend
npm install && npm run dev
```

### 3. 一键运行全链路自动化测试、消融评测与并发压测
```bash
cd backend

# 1) 全链路单元与 API 集成测试（隔离 SQLite，无需外网 LLM）
python -m unittest discover -s tests -v

# 2) 三大模块消融评测 + 汇总报告（生成 eval/SUMMARY.md）
python eval/eval_rag.py
python eval/eval_state_and_compression.py
python eval/eval_conflict_planner.py
python benchmarks/benchmark_concurrency_and_memory.py
python eval/run_all_evals.py
```
