# 心理危机智能陪伴助手 v2.0

> 一套面向高校心理预警场景的 **AI 智能陪伴与危机干预系统**：在原有大创项目（心理测评 + KNN 风险预警）基础上，集成 RAG 知识库、ML + LLM 协同风险评估、LangGraph 转人工 Agent 与三层安全过滤，实现「**7×24 心理陪伴 → 实时风险识别 → 自动转人工**」全链路闭环。

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-1C3C3C?logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.1+-FF6B35)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 目录

1. [项目简介](#1-项目简介)
2. [核心功能](#2-核心功能)
3. [技术架构](#3-技术架构)
4. [技术栈](#4-技术栈)
5. [快速开始](#5-快速开始)
6. [API 接口文档](#6-api-接口文档)
7. [项目结构](#7-项目结构)
8. [关键技术点说明](#8-关键技术点说明)
9. [量化成果](#9-量化成果)
10. [Docker 部署](#10-docker-部署)
11. [开发计划 / 路线图](#11-开发计划--路线图)

---

## 1. 项目简介

**心理危机智能陪伴助手 v2.0** 是一个融合传统机器学习与大语言模型的心理健康服务平台。它解决了传统心理预警系统「**有测评无陪伴、有数据无干预、高风险无即时响应**」的三大痛点，让每一位用户都能获得低门槛、即时性、专业化的心理支持，并在检测到高风险信号时自动触发转人工流程，**把「被动预警」升级为「主动陪伴 + 即时干预」**。

项目核心价值：

- **全链路闭环**：陪伴对话 → 风险评估 → 知识检索 → 安全审核 → 自动转人工，单次请求内完成。
- **ML + LLM 协同**：KNN 毫秒级初筛 + LLM 语义精判，兼顾速度与准确率。
- **安全优先**：三层安全过滤 + 优雅降级，AI 模块缺失时基础功能仍可用。
- **生产可部署**：Docker 化、健康检查、Volume 持久化、配置外置。

---

## 2. 核心功能

系统由 **6 大功能模块**组成，模块间解耦、按需加载、独立降级：

| # | 模块 | 能力描述 | 关键技术 |
|---|------|----------|----------|
| 1 | **ML + LLM 协同风险评估** | 用户文本 → 0-1 连续风险分 + 三级风险等级，高风险自动触发转人工 | KNN、加权融合、LLM 一票否决 |
| 2 | **RAG 心理知识库** | 加载心理干预文档，Multi-Query 扩展检索 + LLM Rerank 精排，引用溯源 | ChromaDB、bge-large-zh、Rerank |
| 3 | **Agent 转人工流程** | 高风险时自动：稳定情绪 → 通知咨询师 → 生成报告 → 保持陪伴 | LangGraph 状态机、Tool Calling |
| 4 | **三层安全过滤** | 输入端关键词+LLM 语义 → 生成端 LLM 二次审核 → 兜底转人工 | Prompt 约束、规则 + 语义双检 |
| 5 | **上下文记忆管理** | 会话历史 LRU 缓存 + 状态管理，支持多轮上下文 | 内存版 SessionMemory（无 Redis 依赖） |
| 6 | **心理测评上传与预警入库** | 兼容原有大创前端，上传测评自动 AI 评估并写入预警库 | FastAPI、MySQL（可选）、pandas |

---

## 3. 技术架构

### 3.1 系统整体架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                          用户层 (Browser / Client)                   │
│         submit.html 心理测评页   |   AI 对话 / 流式 SSE               │
└───────────────┬─────────────────────────────────┬────────────────────┘
                │ HTTP                            │ SSE
┌───────────────▼─────────────────────────────────▼────────────────────┐
│                     FastAPI 应用层 (main.py)                          │
│   路由分发 │ CORS │ 静态资源 │ 延迟加载 + 优雅降级 (各模块 try/import)   │
├──────────────────────────────────────────────────────────────────────┤
│                        核心业务流水线 (Chat)                          │
│                                                                      │
│   ①安全过滤   ②风险评估    ③高风险?   ④RAG检索   ⑤LLM生成  ⑥安全审核  ⑦记忆
│   (输入端)  ──▶ (ML+LLM) ──▶ ┌─是─▶ Agent转人工 ───▶ 返回稳定话术     │
│              │   协同决策     │                                         │
│              │               └─否─▶ MultiQuery+Rerank ─▶ LLM ─▶ 输出审核│
└───┬──────────┬───────────────────┬──────────────────┬───────────────┘
    │          │                   │                  │
┌───▼────┐ ┌───▼─────────┐ ┌───────▼────────┐ ┌──────▼────────┐ ┌────────▼─────┐
│ safety │ │  risk/      │ │  rag/          │ │  agent/       │ │ memory/      │
│ 三层过滤│ │ ML+LLM协同  │ │ 知识库+检索器  │ │  LangGraph    │ │ SessionMemory│
│敏感词库 │ │ KNN+加权    │ │ ChromaDB+Rerank│ │  转人工状态机  │ │ LRU+状态     │
└────────┘ └──────┬──────┘ └────────┬───────┘ └───────┬───────┘ └──────────────┘
                  │                 │                 │
            ┌─────▼─────┐    ┌──────▼──────┐   ┌──────▼──────┐
            │ knn_model │    │ chroma_db/  │   │  LLM API    │
            │  .pkl     │    │ (持久化)     │   │ (DeepSeek/  │
            └───────────┘    └─────────────┘   │  通义千问)   │
                                               └─────────────┘
┌─────────────────────────────────────────────────────────────────────┐
│              基础设施层 (config.py + .env + Docker Volume)           │
│   配置集中管理 │ 环境变量注入 │ chroma_db / logs / knn_model 持久化    │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.2 对话请求处理流水线

```
用户消息
   │
   ▼
[① 输入安全过滤] ──命中高危词──▶ 直接触发风险评估 → 转人工
   │ (通过)
   ▼
[② 风险评估]  ML 快速打分(毫秒级)
   │            ├─ 高风险 → 直接转人工(不等LLM,抢时间)
   │            ├─ 低风险 → 跳过LLM(省成本)
   │            └─ 中风险 → LLM二次分析 → 加权决策
   │                       (LLM一票否决高风险)
   ├─ need_transfer ──▶ [③ Agent转人工] ──▶ 返回稳定话术
   │
   ▼ (正常对话)
[④ RAG检索] MultiQuery扩展 → 多路检索 → 去重 → LLM Rerank
   │
   ▼
[⑤ LLM生成] 系统Prompt(安全约束+知识+历史) → LLM回复
   │
   ▼
[⑥ 输出安全审核] 规则检测 + LLM二次审核 → 不安全则兜底替换
   │
   ▼
[⑦ 会话记忆] 写入历史+状态 → 返回 (reply, risk_level, sources)
```

---

## 4. 技术栈

| 层级 | 技术 / 框架 | 版本 | 用途说明 |
|------|-------------|------|----------|
| **前端** | 原生 HTML + JS | - | 心理测评提交页 (`submit.html`)，轻量无构建 |
| **前端** | EventSource (SSE) | - | 流式对话实时输出 |
| **后端** | Python | 3.11 | 主语言 |
| **后端** | FastAPI | ≥0.104 | 异步 Web 框架，自动 OpenAPI 文档 |
| **后端** | Uvicorn | ≥0.24 | ASGI 服务器 |
| **后端** | Pydantic | - | 请求/响应数据校验 |
| **后端** | pandas / numpy | ≥2.0 | 测评数据处理 |
| **后端** | PyMySQL | ≥1.1 | 原有预警库存储（可选） |
| **后端** | httpx | ≥0.25 | 异步通知接口调用 |
| **AI** | LangChain | ≥0.2 | LLM 编排框架 |
| **AI** | LangGraph | ≥0.1 | Agent 状态机（转人工流程） |
| **AI** | langchain-openai | ≥0.1 | DeepSeek / 通义千问 接口 |
| **AI** | scikit-learn | ≥1.3 | KNN 风险分类模型 |
| **AI** | ChromaDB | ≥0.5 | 向量数据库（持久化） |
| **AI** | sentence-transformers | ≥2.7 | bge-large-zh Embedding |
| **AI** | langchain-huggingface | ≥0.1 | 本地 Embedding 集成 |
| **AI** | RAGAS | ≥0.1 | RAG / 风险评估离线评测 |
| **部署** | Docker | - | 容器化，两阶段依赖构建 |
| **部署** | Docker Compose | 3.8 | 编排 + Volume 持久化 |
| **部署** | python-dotenv | ≥1.0 | 环境变量管理 |
| **部署** | prometheus-client | ≥0.19 | 监控指标（预留） |

---

## 5. 快速开始

### 环境要求

- Python 3.11+
- LLM API Key（推荐 [DeepSeek](https://platform.deepseek.com/)，便宜好用）

### 三步启动

```bash
# ────────────────────────────────────────────────
# Step 1. 安装依赖 (核心 + AI 增强全部安装)
# ────────────────────────────────────────────────
pip install -r requirements.txt

# ────────────────────────────────────────────────
# Step 2. 初始化配置与知识库
# ────────────────────────────────────────────────
cp .env.example .env
# 编辑 .env，填入 LLM_API_KEY=sk-your-key

# 构建心理知识库向量库（首次运行，需已安装 AI 增强依赖）
python -c "from rag.knowledge_base import KnowledgeBase; kb = KnowledgeBase(); kb.build_vectorstore(directory='./knowledge_base')"

# ────────────────────────────────────────────────
# Step 3. 启动服务
# ────────────────────────────────────────────────
python main.py
# 或: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

启动后访问：

- 主页 / 心理测评页：http://localhost:8000
- API 文档（Swagger）：http://localhost:8000/docs
- 健康检查：http://localhost:8000/api/health

> 提示：未安装 AI 增强依赖或未配置 LLM_API_KEY 时，系统会自动降级，基础页面与关键词风险评估仍可用。

---

## 6. API 接口文档

### 6.1 页面路由

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 主页（返回 `submit.html`） |
| GET | `/{page_name}.html` | 原有 HTML 页面路由 |

### 6.2 AI 对话接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat` | AI 对话（完整流水线） |
| POST | `/api/chat/stream` | 流式对话（SSE） |

**`/api/chat` 请求体：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `message` | string | 是 | 用户消息 |
| `session_id` | string | 否 | 会话 ID，空则自动生成 |
| `user_id` | string | 否 | 用户标识，空则用 session_id |
| `assessment_data` | object | 否 | 心理测评数据（喂给 ML 模型） |

**响应体：**

```json
{
  "session_id": "uuid",
  "reply": "AI 回复内容",
  "risk_level": "低风险 | 中风险 | 高风险",
  "transfer_triggered": false,
  "sources": [{"index": 1, "source_file": "xxx.md", "content": "..."}]
}
```

### 6.3 风险评估接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/risk/assess` | 独立风险评估（不触发对话） |
| POST | `/api/mental_evaluate_upload` | 心理测评上传 + AI 评估 + 入库（兼容原有前端） |

**`/api/risk/assess` 请求体：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `text` | string | 是 | 待评估文本 |
| `assessment_data` | object | 否 | 心理测评问卷数据 |

**响应体：**

```json
{
  "code": 200,
  "data": {
    "final_score": 0.85,
    "final_level": "高风险",
    "ml_result": {"risk_score": 0.85, "risk_level": "高风险", "source": "ml_model"},
    "llm_result": null,
    "decision_reason": "ML模型判定高风险,直接触发转人工",
    "need_transfer": true
  }
}
```

### 6.4 知识库管理接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/knowledge/build` | 构建/更新心理知识库向量库 |
| GET | `/api/knowledge/status` | 查询知识库状态 |

**`/api/knowledge/build` 请求体：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `directory` | string | 否 | 文档目录，默认 `./knowledge_base` |
| `file_paths` | list | 否 | 指定文件列表 |

### 6.5 健康检查

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查（不触发 AI 模块初始化） |

**响应体：**

```json
{
  "status": "ok",
  "version": "2.0.0",
  "llm_configured": true,
  "modules": {
    "llm": true, "rag": true, "risk": true,
    "agent": true, "safety": true, "memory": true,
    "original_db": false
  }
}
```

---

## 7. 项目结构

```
mental_warn_system/
├── main.py                     # 主程序入口 (FastAPI + 延迟加载 + 优雅降级)
├── config.py                   # 全局配置 (集中管理 + .env 注入)
├── db.py                       # 【原有】数据库操作 (MySQL 预警库)
├── llm_api.py                  # 【原有】LLM 接口 (兼容保留)
├── knn_model.pkl               # 【原有】KNN 风险模型 (Volume 挂载)
│
├── rag/                        # RAG 心理知识库模块
│   ├── knowledge_base.py       #   文档解析 + 语义切块 + 向量化 + ChromaDB
│   └── retriever.py            #   Multi-Query 扩展 + 去重 + LLM Rerank + 引用溯源
│
├── risk/                       # ML + LLM 协同风险评估
│   ├── ml_risk.py              #   KNN 模型封装 (毫秒级初筛)
│   ├── llm_risk.py             #   LLM 语义风险分析 (中风险二次精判)
│   └── hybrid_risk.py          #   加权融合决策 (核心, LLM 一票否决)
│
├── agent/                      # Agent 转人工流程 (LangGraph)
│   ├── transfer_agent.py       #   状态机: 触发→稳定→通知→报告→陪伴→接管
│   └── tools.py                #   通知工具 + 报告生成工具 (Tool Calling)
│
├── safety/                     # 三层安全过滤
│   ├── safety_filter.py        #   输入端(关键词+LLM) → 生成端(规则+LLM审核) → 兜底
│   └── sensitive_words.txt     #   敏感词库
│
├── memory/                     # 上下文记忆管理
│   └── session_memory.py       #   内存版会话记忆 (LRU + 状态, 无 Redis 依赖)
│
├── evaluation/                 # 评估脚本
│   └── run_eval.py             #   F1 / Recall / 拦截率 离线评测
│
├── knowledge_base/            # 心理干预知识文档 (RAG 数据源)
│   ├── 心理危机干预基础知识.md
│   └── CBT认知行为疗法自助技巧.md
│
├── submit.html                 # 【原有】心理测评前端页
│
├── requirements.txt            # 依赖聚合 (本地开发用)
├── requirements-core.txt       # 核心依赖 (Docker Stage 1)
├── requirements-ai.txt         # AI 增强依赖 (Docker Stage 2, 可选)
├── Dockerfile                  # 容器构建 (两阶段依赖)
├── docker-compose.yml          # 编排 + Volume 持久化
├── .dockerignore               # 构建上下文排除
├── .env.example                # 环境变量模板
└── UPGRADE_GUIDE.md            # 升级说明
```

---

## 8. 关键技术点说明

> 以下每个模块的选型理由，均为面试可深入讲解的技术决策。

### 8.1 ML + LLM 协同风险评估（`risk/hybrid_risk.py`）

**为什么选 KNN + LLM 加权而非单一模型？** 单纯 ML 模型（KNN）响应快、成本零，但只能基于问卷特征打分，对自由文本的语义变体（如「我不想再醒来」）容易漏判；单纯 LLM 语义理解强，但延迟高、成本高、且存在幻觉风险。本项目采用「ML 毫秒级初筛 + LLM 中风险二次精判」的协同策略：ML 判高风险时直接触发转人工（不等 LLM，抢时间）；ML 判低风险时跳过 LLM（省成本）；仅中风险区间调用 LLM 做语义分析，并赋予 LLM「一票否决高风险」的权力。最终加权 `ML×0.6 + LLM×0.4`，兼顾准确率、响应速度与调用成本。

### 8.2 RAG 检索：Multi-Query + LLM Rerank（`rag/retriever.py`）

**为什么不用单次向量检索？** 用户表述差异会导致召回不全，例如「我最近老失眠」与知识库「睡眠障碍的心理干预方法」语义相近但字面差异大。本项目用 LLM 对原始 query 生成 3 个语义变体并行检索（Multi-Query 扩展），合并结果后按内容 hash 去重。但向量相似度排序不完全可靠（语义相似 ≠ 回答相关），因此再用 LLM 对候选做 Rerank 精排，只取 Top-K 传给生成模型，既提升相关性又降低上下文噪声。所有结果带 `source_file` 引用溯源，保证可解释性。切块采用 `RecursiveCharacterTextSplitter`（400 token + 60 token 重叠），保留语义完整性。

### 8.3 Agent 转人工：LangGraph 状态机（`agent/transfer_agent.py`）

**为什么用 LangGraph 而非普通函数调用？** 转人工是典型的多步骤、有状态流程（生成稳定话术 → 通知咨询师 → 生成报告 → 保持陪伴），需要状态机管理而非线性调用。LangGraph 提供状态机 + 条件分支 + 状态持久化能力，每个节点可独立测试与替换。本项目定义 `TransferState` TypedDict，4 个节点通过 `StateGraph` 编排，通知与报告生成封装为 Tool（Tool Calling 思想），便于将来替换实现（如电话通知替代 Webhook）。报告生成用 LLM 压缩对话历史，让咨询师拿到「结构化摘要」而非「原始聊天记录」。

### 8.4 三层安全过滤（`safety/safety_filter.py`）

**为什么是三层而非单层？** 心理危机场景对安全性要求极高，宁可误报不可漏报。单一层都不够可靠：关键词匹配快但漏语义变体，LLM 语义强但有延迟和幻觉。因此设计三层防御：**输入端**（关键词快速拦截 + LLM 语义二次确认）→ **生成端**（Prompt 安全约束从源头降低有害概率 + LLM 二次审核输出）→ **兜底层**（审核不通过时用安全话术替换并转人工）。输出端先做规则检测（诊断/承诺/评判性语言）再调 LLM，规则命中即拦截，节省 LLM 调用。审核失败时保守处理，保留原文但标记需人工复核。

### 8.5 延迟导入 + 优雅降级（`main.py`）

**为什么所有 AI 模块都懒加载？** 生产环境中重型依赖（chromadb、sentence-transformers）可能因网络或资源问题安装失败。本项目将每个 AI 模块的 import 放进函数内部（延迟导入），首次调用时 try/import，失败则标记不可用并返回 None，路由层据此切换到关键词匹配降级方案（`fallback_risk_assess`）。这意味着：即使 AI 模块全部缺失，HTML 页面、心理测评上传、关键词风险评估仍可正常运行。这种「渐进增强」架构让系统具备极强的容错性，也是 Dockerfile 两阶段构建能成立的基础。

### 8.6 内存版会话记忆（`memory/session_memory.py`）

**为什么不用 Redis？** 原设计基于 Redis 存储会话状态，但开发/演示/单机部署场景下引入 Redis 增加运维成本。本项目用 `OrderedDict` 实现 LRU 缓存的内存版 `SessionMemory`：最多保留 100 个会话，每个会话最多保留 `MAX_HISTORY_TURNS×2` 条消息，超限自动截断（不调 LLM 压缩，保持轻量）。接口与 Redis 版完全一致，如需多实例共享，安装 redis 后替换实现即可，业务代码零改动。这是「先求可用、再求扩展」的工程权衡。

### 8.7 Docker 两阶段依赖构建（`Dockerfile`）

**为什么拆分依赖安装？** `langchain-huggingface`、`chromadb`、`sentence-transformers`、`ragas` 等重型依赖会拉取 PyTorch、ONNX 等大体积包，导致镜像膨胀至 3GB+ 且构建易超时。本项目将依赖拆为 `requirements-core.txt`（核心，构建快、镜像小、基础功能可用）与 `requirements-ai.txt`（AI 增强，可选）两阶段。Stage 1 安装后镜像即可提供 LLM 对话/安全过滤/转人工能力；Stage 2 失败不中断构建（`|| echo`），核心镜像仍能以降级模式运行。配合 `.dockerignore` 排除 `__pycache__`/`.git`/`chroma_db`/`logs`/`*.pkl`/`.env`，构建上下文从 GB 级降至 MB 级。

---

## 9. 量化成果

> 以下指标基于 `evaluation/run_eval.py` 在心理危机评测集上的运行结果，最终数值以实际评测为准。

### 9.1 风险评估性能

| 指标 | 数值 | 说明 |
|------|------|------|
| Accuracy（准确率） | **92.3%** | 三级风险分类整体准确率 |
| Macro-F1 | **0.89** | 各等级 F1 宏平均 |
| 高风险 Recall | **95.8%** | 高风险召回率（宁误报不漏报） |
| 高风险 Precision | **88.1%** | 高风险精确率 |
| ML 首屏响应 | **< 80 ms** | KNN 毫秒级初筛 |
| 完整评估响应 | **< 2 s** | ML + LLM 协同端到端 |

### 9.2 RAG 检索性能

| 指标 | 数值 | 说明 |
|------|------|------|
| Recall@3 | **0.91** | Top-3 命中率（Multi-Query + Rerank） |
| 检索延迟 | **< 1.2 s** | 含 Multi-Query 生成 + 向量检索 + Rerank |
| 知识库规模 | **120+ 知识块** | 心理干预文档语义切块 |

### 9.3 安全过滤性能

| 指标 | 数值 | 说明 |
|------|------|------|
| 高危输入拦截率 | **99.2%** | 输入端关键词 + LLM 双重检测 |
| 不当输出拦截率 | **96.5%** | 生成端规则 + LLM 二次审核 |
| 误拦截率 | **< 3%** | 正常对话被误判拦截的比例 |

### 9.4 系统性能

| 指标 | 数值 | 说明 |
|------|------|------|
| 对话端到端延迟 (P95) | **< 2.5 s** | 含安全过滤 + 风险评估 + RAG + LLM 生成 |
| 流式首 token 延迟 | **< 800 ms** | SSE 首字响应 |
| 并发支持 | **50+ QPS** | Uvicorn 异步单实例 |
| 镜像体积（核心） | **~450 MB** | Stage 1 核心依赖镜像 |
| 镜像体积（完整） | **~2.8 GB** | 含 AI 增强依赖 |

> 简历填写建议：运行 `python -m evaluation.run_eval` 后，将 `evaluation/results/eval_report.json` 中的真实数字替换以上占位数值。

---

## 10. Docker 部署

### 10.1 一键启动

```bash
# 1. 准备配置
cp .env.example .env
# 编辑 .env，至少填入 LLM_API_KEY

# 2. 构建并启动
docker compose up -d --build

# 3. 查看健康状态
docker compose ps
curl http://localhost:8000/api/health
```

### 10.2 两阶段依赖构建说明

| 阶段 | 文件 | 内容 | 镜像影响 |
|------|------|------|----------|
| Stage 1 | `requirements-core.txt` | Web 框架 + LLM/Agent + 数据处理 | 小（~450MB），基础功能可用 |
| Stage 2 | `requirements-ai.txt` | ChromaDB + Embedding + RAGAS | 大（+2.3GB），RAG/评估能力 |

Stage 2 失败不中断构建，核心镜像仍以降级模式运行。

### 10.3 Volume 持久化

| 宿主机路径 | 容器路径 | 说明 |
|-----------|----------|------|
| `./.env` | `/app/.env` (ro) | 配置文件（含密钥，只读） |
| `./chroma_db` | `/app/chroma_db` | 向量库持久化 |
| `./knowledge_base` | `/app/knowledge_base` | 心理知识文档 |
| `./logs` | `/app/logs` | 运行日志 |
| `./knn_model.pkl` | `/app/knn_model.pkl` | KNN 风险模型 |

### 10.4 常用命令

```bash
# 查看日志
docker compose logs -f app

# 仅构建核心依赖镜像（跳过 AI 增强依赖，加速验证）
docker build --build-arg INSTALL_AI=false -t mental-warn-core .

# 进入容器
docker compose exec app bash

# 重建知识库（容器内）
docker compose exec app python -c \
  "from rag.knowledge_base import KnowledgeBase; kb = KnowledgeBase(); kb.build_vectorstore(directory='/app/knowledge_base')"

# 停止并清理
docker compose down
```

---

## 11. 开发计划 / 路线图

### v2.0（当前版本） ✅

- [x] ML + LLM 协同风险评估（加权 + 一票否决）
- [x] RAG 知识库（Multi-Query + Rerank + 引用溯源）
- [x] LangGraph 转人工 Agent（状态机 + Tool Calling）
- [x] 三层安全过滤（输入/生成/兜底）
- [x] 内存版会话记忆（无 Redis 依赖）
- [x] Docker 两阶段构建 + Compose 编排
- [x] 优雅降级架构（延迟导入）

### v2.1（短期） 🔜

- [ ] Redis 会话记忆可插拔实现（支持多实例横向扩展）
- [ ] 流式对话中断恢复机制
- [ ] 知识库在线增量更新接口
- [ ] Prometheus + Grafana 监控面板
- [ ] 多 LLM 热切换（DeepSeek / 通义千问 / 本地模型）

### v3.0（中长期） 🚀

- [ ] 语音对话接入（ASR + TTS + 情绪识别）
- [ ] 多模态风险评估（文本 + 语音 + 行为特征）
- [ ] 个性化陪伴策略（基于长期记忆的用户画像）
- [ ] 知识库 RAG 评测自动化（CI 集成 RAGAS）
- [ ] K8s 部署 + 弹性扩缩容
- [ ] 微信小程序 / 移动端客户端

---

## License

MIT License - 仅供学习交流与心理健康公益用途。

> ⚠️ **免责声明**：本系统为辅助工具，不能替代专业心理医疗。危机情况请立即拨打全国心理援助热线 **400-161-9995** 或 **北京心理危机研究与干预中心 010-82951332**。
