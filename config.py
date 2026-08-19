"""
心理危机智能陪伴助手 - 全局配置
==============================
集中管理所有配置项,支持 .env 环境变量覆盖
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # ========== 基础配置 ==========
    APP_NAME: str = "心理危机智能陪伴助手"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # ========== LLM 配置 ==========
    # DeepSeek API (推荐,便宜好用)
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "deepseek-chat")

    # 备选: 通义千问
    QWEN_API_KEY: str = os.getenv("QWEN_API_KEY", "")
    QWEN_BASE_URL: str = os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    QWEN_MODEL: str = os.getenv("QWEN_MODEL", "qwen-plus")

    # ========== Embedding 配置 ==========
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh")
    # 本地 Embedding 模型路径(可选,用 HuggingFace 本地加载)
    EMBEDDING_LOCAL_PATH: str = os.getenv("EMBEDDING_LOCAL_PATH", "")

    # ========== 向量数据库 ==========
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    CHROMA_COLLECTION_NAME: str = "psychology_knowledge"

    # ========== Redis 配置 ==========
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    SESSION_TTL: int = int(os.getenv("SESSION_TTL", "3600"))  # 会话过期时间(秒)
    MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "20"))  # 最大保留对话轮数

    # ========== 风险评估配置 ==========
    # 原有 KNN 模型路径
    KNN_MODEL_PATH: str = os.getenv("KNN_MODEL_PATH", "./knn_model.pkl")
    # ML + LLM 加权: ML权重 + LLM权重 = 1.0
    ML_WEIGHT: float = float(os.getenv("ML_WEIGHT", "0.6"))
    LLM_WEIGHT: float = float(os.getenv("LLM_WEIGHT", "0.4"))
    # 风险阈值
    RISK_THRESHOLD_HIGH: float = float(os.getenv("RISK_THRESHOLD_HIGH", "0.7"))   # 高风险(转人工)
    RISK_THRESHOLD_MEDIUM: float = float(os.getenv("RISK_THRESHOLD_MEDIUM", "0.4"))  # 中风险(增加关怀)

    # ========== RAG 配置 ==========
    KNOWLEDGE_BASE_DIR: str = os.getenv("KNOWLEDGE_BASE_DIR", "./knowledge_base")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "400"))  # 切块大小(token)
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "60"))  # 切块重叠(token)
    RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))  # 初始检索数量
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "3"))  # Rerank后保留数量
    MULTI_QUERY_COUNT: int = int(os.getenv("MULTI_QUERY_COUNT", "3"))  # Multi-Query变体数量

    # ========== Agent 配置 ==========
    # 通知接口(模拟,实际对接短信/微信/邮件)
    NOTIFY_WEBHOOK_URL: str = os.getenv("NOTIFY_WEBHOOK_URL", "")
    NOTIFY_TIMEOUT: int = int(os.getenv("NOTIFY_TIMEOUT", "10"))  # 通知超时(秒)
    # 转人工时传递的上下文轮数
    TRANSFER_CONTEXT_TURNS: int = int(os.getenv("TRANSFER_CONTEXT_TURNS", "10"))

    # ========== 安全过滤配置 ==========
    # 敏感词文件路径
    SENSITIVE_WORDS_PATH: str = os.getenv("SENSITIVE_WORDS_PATH", "./safety/sensitive_words.txt")
    # 是否开启输出二次审核
    OUTPUT_REVIEW_ENABLED: bool = os.getenv("OUTPUT_REVIEW_ENABLED", "true").lower() == "true"
    # 二次审核使用的轻量模型(可以用同一个LLM,也可以用更小的)
    REVIEW_MODEL: str = os.getenv("REVIEW_MODEL", "")

    # ========== 数据库配置(原有项目) ==========
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: int = int(os.getenv("DB_PORT", "3306"))
    DB_USER: str = os.getenv("DB_USER", "root")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    DB_NAME: str = os.getenv("DB_NAME", "mental_warn")

    # ========== 日志配置 ==========
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_DIR: str = os.getenv("LOG_DIR", "./logs")


settings = Settings()
