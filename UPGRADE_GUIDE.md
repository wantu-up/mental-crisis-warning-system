# 心理危机智能陪伴助手 v2.0 — 升级说明

## 项目结构

```
mental_warn_system/
├── config.py              # 【新】全局配置
├── main.py                 # 【升级】主程序(保留原有接口+新增AI对话)
├── requirements.txt        # 【升级】依赖列表
├── .env.example            # 【新】环境变量模板
├── docker-compose.yml      # 【新】Docker部署
├── Dockerfile              # 【新】容器构建
│
├── rag/                    # 【新】RAG心理知识库模块
│   ├── __init__.py
│   ├── knowledge_base.py   # 文档解析+切块+向量化+ChromaDB
│   └── retriever.py        # Multi-Query+去重+Rerank+引用溯源
│
├── risk/                   # 【新】ML+LLM协同风险评估
│   ├── __init__.py
│   ├── ml_risk.py          # 原有KNN模型封装
│   ├── llm_risk.py         # LLM语义风险分析
│   └── hybrid_risk.py      # 加权决策(核心)
│
├── agent/                  # 【新】Agent转人工流程(LangGraph)
│   ├── __init__.py
│   ├── transfer_agent.py   # 状态机:触发→稳定→通知→传递→保持→接管
│   └── tools.py            # 通知工具+报告生成工具(Tool Calling)
│
├── safety/                 # 【新】安全过滤模块
│   ├── __init__.py
│   ├── safety_filter.py    # 三层过滤:输入端+生成端+兜底
│   └── sensitive_words.txt # 敏感词库
│
├── memory/                 # 【新】上下文记忆管理
│   ├── __init__.py
│   └── session_memory.py   # Redis会话状态+历史压缩
│
├── evaluation/             # 【新】评估脚本
│   ├── __init__.py
│   └── run_eval.py         # F1/Recall/拦截率评估
│
├── knowledge_base/         # 【新】心理知识库文档
│   ├── README.md
│   ├── 心理危机干预基础知识.md
│   └── CBT认知行为疗法自助技巧.md
│
├── db.py                   # 【原有】数据库操作(保留)
├── llm_api.py              # 【原有】LLM接口(保留,main.py兼容)
├── knn_model.pkl           # 【原有】KNN模型(保留)
├── train_knn.py            # 【原有】模型训练(保留)
├── *.html                  # 【原有】前端页面(保留)
└── 心理测评数据集.xlsx       # 【原有】训练数据(保留)
```

## 合并步骤

### 1. 备份原项目
```bash
cp -r mental_warn_system mental_warn_system_backup
```

### 2. 复制新文件
将以下新目录和文件复制到你的项目根目录:
```
config.py
rag/
risk/
agent/
safety/
memory/
evaluation/
knowledge_base/
docker-compose.yml
Dockerfile
.env.example
```

### 3. 替换 main.py
用新的 `main.py` 替换原有的。新版本**完全兼容原有接口**:
- `/api/mental_evaluate_upload` — 原有心理测评上传(保留,升级了风险评估)
- `/{page}.html` — 原有HTML页面路由(保留)
- 新增 `/api/chat` — AI对话
- 新增 `/api/chat/stream` — 流式对话
- 新增 `/api/knowledge/build` — 知识库构建
- 新增 `/api/risk/assess` — 独立风险评估
- 新增 `/api/health` — 健康检查

### 4. 更新依赖
```bash
pip install -r requirements.txt
```

### 5. 配置环境变量
```bash
cp .env.example .env
# 编辑 .env,填入 LLM_API_KEY (DeepSeek或通义千问)
```

### 6. 启动 Redis
```bash
# 方式1: Docker
docker run -d -p 6379:6379 redis:7-alpine

# 方式2: 本地安装
redis-server
```

### 7. 构建知识库
```bash
python -c "from rag.knowledge_base import KnowledgeBase; kb = KnowledgeBase(); kb.build_vectorstore(directory='./knowledge_base')"
```

### 8. 启动服务
```bash
python main.py
# 或
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 9. 运行评估
```bash
python -m evaluation.run_eval
```

## 简历量化数据来源

运行 `python -m evaluation.run_eval` 后,结果保存在 `evaluation/results/eval_report.json`,包含:
- 风险评估 Accuracy + Macro-F1 + 各等级 P/R/F1
- RAG Recall@3
- 安全过滤拦截率

**简历上写真实跑出来的数字,不要写目标值。**
