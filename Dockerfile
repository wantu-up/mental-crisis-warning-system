# syntax=docker/dockerfile:1
# ==========================================
# 心理危机智能陪伴助手 v2.0 - Dockerfile
# ==========================================
# 两阶段依赖安装策略:
#   Stage 1: 核心依赖 (构建快, 镜像小) -> 基础功能即可用
#   Stage 2: AI 增强依赖 (体积大, 可选) -> RAG/Embedding/评估
# 设计原则: main.py 采用延迟导入 + 优雅降级,
#           即使 Stage 2 安装失败, 核心功能仍可运行。

FROM python:3.11-slim

LABEL maintainer="Mental Warn System"
LABEL version="2.0.0"
LABEL description="心理危机智能陪伴助手 - AI应用开发版"

WORKDIR /app

# ------------------------------------------
# 1. 系统依赖
#    gcc/g++ : 编译部分 Python 扩展 (如 chromadb/teortl)
#    curl    : HEALTHCHECK 探测
#    --no-install-recommends : 不装推荐包, 减小镜像体积
# ------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ------------------------------------------
# 2. 环境变量默认值 (可被 docker-compose / .env 覆盖)
# ------------------------------------------
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    DEBUG=false \
    LOG_LEVEL=INFO \
    LOG_DIR=/app/logs \
    KNOWLEDGE_BASE_DIR=/app/knowledge_base \
    CHROMA_PERSIST_DIR=/app/chroma_db \
    KNN_MODEL_PATH=/app/knn_model.pkl \
    SENSITIVE_WORDS_PATH=/app/safety/sensitive_words.txt \
    REDIS_URL= \
    MAX_HISTORY_TURNS=20 \
    ML_WEIGHT=0.6 \
    LLM_WEIGHT=0.4 \
    RISK_THRESHOLD_HIGH=0.7 \
    RISK_THRESHOLD_MEDIUM=0.4

# ------------------------------------------
# 3. Stage 1 - 核心依赖 (构建快, 基础功能可用)
#    单独成层, 代码变更时缓存命中, 无需重装
# ------------------------------------------
COPY requirements-core.txt ./
RUN pip install --no-cache-dir -r requirements-core.txt

# ------------------------------------------
# 4. Stage 2 - AI 增强依赖 (可选, 体积大)
#    失败不中断构建: 核心镜像仍可启动并降级运行
# ------------------------------------------
COPY requirements-ai.txt ./
RUN pip install --no-cache-dir -r requirements-ai.txt \
    || echo "[WARN] AI 增强依赖安装部分失败, 将以核心模式运行 (RAG/Embedding 模块自动降级)"

# ------------------------------------------
# 5. 项目代码
# ------------------------------------------
COPY . .

# 运行时目录 (向量库/日志等, 通常由 volume 覆盖挂载)
RUN mkdir -p knowledge_base chroma_db logs

# ------------------------------------------
# 6. 健康检查 (探测 /api/health, 不触发 AI 模块初始化)
# ------------------------------------------
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:${PORT}/api/health || exit 1

EXPOSE 8000

# exec 形式保证 uvicorn 能正确接收 SIGTERM (优雅退出)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
