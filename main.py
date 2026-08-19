"""
心理危机智能陪伴助手 - 主程序 (升级版)
=========================================
在原有大创项目基础上集成:
1. ML + LLM 协同风险评估
2. RAG 心理知识库
3. Agent 转人工流程 (LangGraph)
4. 安全过滤 (三层)
5. 上下文记忆管理

设计原则: 延迟导入 + 优雅降级
- 原有功能(HTML页面、心理测评上传)不依赖任何AI模块
- AI模块按需加载,缺失时自动降级,不影响基础功能
"""

import os
import json
import uuid
import logging
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 配置模块 (轻量级,无外部依赖)
from config import settings

# 原有项目模块 (保留,可能因pymysql缺失而不可用)
ORIGINAL_MODULES_AVAILABLE = False
try:
    from db import get_db_connection
    from llm_api import call_llm as original_llm_call
    ORIGINAL_MODULES_AVAILABLE = True
except ImportError:
    pass  # 静默处理,后续用日志记录

# ==================== 日志配置 ====================
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

if not ORIGINAL_MODULES_AVAILABLE:
    logger.warning("原有 db.py / llm_api.py 模块未找到或依赖缺失,将使用升级版独立运行")


# ==================== FastAPI 应用 ====================
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="心理危机智能陪伴助手 - AI应用开发版",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件 (原有HTML页面)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


# ==================== 延迟加载的全局组件 ====================
# AI模块按需加载,缺失时返回None,路由层负责优雅降级
_knowledge_base = None
_rag_retriever = None
_risk_assessor = None
_transfer_agent = None
_safety_filter = None
_session_memory = None

# 模块可用性标记 (首次加载后缓存,避免重复try)
_module_status = {
    "rag": None,        # None=未尝试, True=可用, False=不可用
    "risk": None,
    "agent": None,
    "safety": None,
    "memory": None,
}


def get_session_memory():
    """获取会话记忆管理器 (内存版,无Redis依赖)"""
    global _session_memory
    if _session_memory is None:
        try:
            from memory.session_memory import SessionMemory
            _session_memory = SessionMemory()
            _module_status["memory"] = True
        except Exception as e:
            logger.error(f"会话记忆模块加载失败: {e}")
            _module_status["memory"] = False
    return _session_memory


def get_safety_filter():
    """获取安全过滤器 (需要langchain-openai)"""
    global _safety_filter
    if _safety_filter is None:
        try:
            from safety.safety_filter import SafetyFilter
            _safety_filter = SafetyFilter()
            _module_status["safety"] = True
        except Exception as e:
            logger.error(f"安全过滤模块加载失败: {e}")
            _module_status["safety"] = False
    return _safety_filter


def get_risk_assessor():
    """获取混合风险评估器 (需要scikit-learn + langchain-openai)"""
    global _risk_assessor
    if _risk_assessor is None:
        try:
            from risk.hybrid_risk import HybridRiskAssessor
            _risk_assessor = HybridRiskAssessor()
            _module_status["risk"] = True
        except Exception as e:
            logger.error(f"风险评估模块加载失败: {e}")
            _module_status["risk"] = False
    return _risk_assessor


def get_knowledge_base():
    """获取知识库管理器 (需要chromadb + sentence-transformers)"""
    global _knowledge_base
    if _knowledge_base is None:
        try:
            from rag.knowledge_base import KnowledgeBase
            _knowledge_base = KnowledgeBase()
            _module_status["rag"] = True
        except Exception as e:
            logger.error(f"RAG知识库模块加载失败: {e}")
            _module_status["rag"] = False
    return _knowledge_base


def get_rag_retriever():
    """获取RAG检索器"""
    global _rag_retriever
    if _rag_retriever is None:
        try:
            from rag.retriever import RAGRetriever
            kb = get_knowledge_base()
            if kb is None:
                return None
            vs = kb.get_vectorstore()
            _rag_retriever = RAGRetriever(vs)
        except Exception as e:
            logger.error(f"RAG检索器加载失败: {e}")
    return _rag_retriever


def get_transfer_agent():
    """获取转人工Agent (需要langgraph)"""
    global _transfer_agent
    if _transfer_agent is None:
        try:
            from agent.transfer_agent import TransferAgent
            _transfer_agent = TransferAgent()
            _module_status["agent"] = True
        except Exception as e:
            logger.error(f"转人工Agent模块加载失败: {e}")
            _module_status["agent"] = False
    return _transfer_agent


# ==================== 关键词风险评估降级方案 ====================
# 当ML模型或LLM不可用时,用关键词匹配做基础风险评估
_HIGH_RISK_KEYWORDS = ["自杀", "自残", "不想活了", "结束生命", "割腕", "跳楼", "想死", "活不下去"]
_MEDIUM_RISK_KEYWORDS = ["绝望", "崩溃", "没意思", "痛苦", "抑郁", "焦虑", "撑不住", "孤独", "害怕", "失眠"]


def fallback_risk_assess(text: str) -> dict:
    """
    降级版风险评估 (无ML/LLM依赖)
    用关键词匹配做基础风险打分
    """
    high_hits = [kw for kw in _HIGH_RISK_KEYWORDS if kw in text]
    medium_hits = [kw for kw in _MEDIUM_RISK_KEYWORDS if kw in text]

    if high_hits:
        score = 0.85
        level = "高风险"
        reason = f"关键词匹配: 命中高危词{high_hits}"
        need_transfer = True
    elif medium_hits:
        score = 0.45 + len(medium_hits) * 0.05
        level = "中风险"
        reason = f"关键词匹配: 命中中危词{medium_hits}"
        need_transfer = score >= settings.RISK_THRESHOLD_HIGH
    else:
        score = 0.1
        level = "低风险"
        reason = "关键词匹配: 未命中风险关键词"
        need_transfer = False

    return {
        "final_score": score,
        "final_level": level,
        "ml_result": {"risk_score": score, "risk_level": level, "source": "keyword_fallback"},
        "llm_result": None,
        "decision_reason": reason,
        "need_transfer": need_transfer,
    }


# ==================== 请求模型 ====================
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    assessment_data: Optional[dict] = None


class BuildKnowledgeRequest(BaseModel):
    directory: Optional[str] = None
    file_paths: Optional[list] = None


class RiskAssessRequest(BaseModel):
    text: str
    assessment_data: Optional[dict] = None


# ==================== 原有页面路由 (保留,不依赖AI模块) ====================
@app.get("/", response_class=HTMLResponse)
async def index():
    """主页 - 原有submit页面"""
    try:
        with open("submit.html", "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h1>心理危机智能陪伴助手 v2.0</h1><p>请放置HTML页面文件</p>")


@app.get("/{page_name}.html", response_class=HTMLResponse)
async def get_page(page_name: str):
    """原有HTML页面路由"""
    safe_name = page_name.replace(".", "").replace("/", "")
    filepath = f"{safe_name}.html"
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"页面 {filepath} 不存在")


# ==================== 原有心理测评接口 (保留) ====================
@app.post("/api/mental_evaluate_upload")
async def mental_evaluate_upload(
    student_name: str = Form(...),
    student_id: str = Form(...),
    text_content: str = Form(None),
    file: UploadFile = File(None),
):
    """
    原有心理测评上传接口 (保留,兼容原有前端)
    升级: 新增AI风险评估 + 自动预警入库
    降级: AI模块不可用时用关键词匹配
    """
    logger.info(f"心理测评上传: student={student_name}, id={student_id}")

    analyze_text = text_content or ""
    if file:
        content = await file.read()
        try:
            analyze_text = content.decode("utf-8")
        except UnicodeDecodeError:
            analyze_text = content.decode("gbk", errors="ignore")

    if not analyze_text:
        raise HTTPException(status_code=400, detail="未提供评估文本")

    # 风险评估: 优先用AI模块,不可用时降级
    risk_assessor = get_risk_assessor()
    if risk_assessor is not None:
        risk_result = risk_assessor.assess(analyze_text)
    else:
        logger.warning("AI风险评估模块不可用,使用关键词匹配降级方案")
        risk_result = fallback_risk_assess(analyze_text)

    risk_score = risk_result["final_score"]
    risk_level = risk_result["final_level"]

    # 数据库存储 (保留原有逻辑,MySQL不可用时跳过)
    if ORIGINAL_MODULES_AVAILABLE:
        try:
            conn = get_db_connection()
            cur = conn.cursor()
            record_id = str(uuid.uuid4())
            cur.execute(
                """INSERT INTO warning_student
                   (id, student_name, student_id, risk_score, risk_level, self_harm_score, created_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (record_id, student_name, student_id,
                 risk_score, risk_level,
                 risk_result.get("ml_result", {}).get("risk_score", 0),
                 datetime.now())
            )
            conn.commit()
            conn.close()
            logger.info(f"评估结果已入库: id={record_id}, level={risk_level}")
        except Exception as e:
            logger.error(f"数据库写入失败(MySQL可能未配置): {e}")

    # 高风险自动触发转人工
    transfer_triggered = False
    if risk_result.get("need_transfer"):
        transfer_agent = get_transfer_agent()
        if transfer_agent is not None:
            transfer_result = transfer_agent.execute(
                user_id=student_id,
                user_text=analyze_text,
                risk_info={**risk_result, "timestamp": datetime.now().isoformat()},
                conversation_history=[{"role": "user", "content": analyze_text}],
            )
            transfer_triggered = True
            logger.warning(f"高风险触发转人工: student={student_name}")
        else:
            logger.warning("转人工Agent不可用,仅记录风险")
            transfer_triggered = True

    return JSONResponse({
        "code": 200,
        "message": "评估完成",
        "data": {
            "student_name": student_name,
            "student_id": student_id,
            "risk_score": round(risk_score, 3),
            "risk_level": risk_level,
            "ml_result": risk_result.get("ml_result"),
            "llm_result": risk_result.get("llm_result"),
            "decision_reason": risk_result.get("decision_reason"),
            "transfer_triggered": transfer_triggered,
        },
    })


# ==================== 新增: AI 对话接口 ====================
@app.post("/api/chat")
async def chat(request: ChatRequest):
    """
    AI 对话接口
    完整流程: 安全过滤 → 风险评估 → RAG检索 → LLM生成 → 安全审核 → 记忆
    降级策略: 各模块不可用时跳过,保证基本对话能力
    """
    session_id = request.session_id or str(uuid.uuid4())
    user_id = request.user_id or session_id
    user_message = request.message

    logger.info(f"对话请求: session={session_id[:8]}..., message={user_message[:50]}...")

    # 初始化组件 (可能为None)
    safety = get_safety_filter()
    risk_assessor = get_risk_assessor()
    memory = get_session_memory()

    # 1. 安全过滤(输入端) - safety不可用时跳过
    if safety is not None:
        input_check = safety.check_input(user_message)
        if input_check["blocked"]:
            logger.warning(f"输入被安全过滤拦截: {input_check.get('matched_keywords', [])}")
            if risk_assessor is not None:
                risk_result = risk_assessor.assess(user_message, request.assessment_data)
            else:
                risk_result = fallback_risk_assess(user_message)

            if risk_result.get("need_transfer"):
                transfer_agent = get_transfer_agent()
                if transfer_agent is not None:
                    transfer_result = transfer_agent.execute(
                        user_id=user_id,
                        user_text=user_message,
                        risk_info={**risk_result, "timestamp": datetime.now().isoformat()},
                        conversation_history=memory.get_history(session_id) if memory else [],
                    )
                    reply = transfer_result.get("ai_companion_message", "我在这里陪你。")
                else:
                    reply = "我听到你了,你的感受很重要。如果你觉得很难受,建议联系专业心理咨询。"
                if memory:
                    memory.add_message(session_id, "user", user_message)
                    memory.add_message(session_id, "assistant", reply)
                return JSONResponse({
                    "session_id": session_id, "reply": reply,
                    "risk_level": risk_result["final_level"],
                    "transfer_triggered": True, "sources": [],
                })

    # 2. 风险评估
    if risk_assessor is not None:
        risk_result = risk_assessor.assess(user_message, request.assessment_data)
    else:
        risk_result = fallback_risk_assess(user_message)
    risk_level = risk_result["final_level"]

    # 3. 高风险 → 触发转人工
    if risk_result.get("need_transfer"):
        transfer_agent = get_transfer_agent()
        if transfer_agent is not None:
            transfer_result = transfer_agent.execute(
                user_id=user_id, user_text=user_message,
                risk_info={**risk_result, "timestamp": datetime.now().isoformat()},
                conversation_history=memory.get_history(session_id) if memory else [],
            )
            reply = transfer_result.get("ai_companion_message", "我在这里陪你。")
        else:
            reply = ("我听到你了,你现在愿意和我多说一些吗? "
                     "如果你觉得很难受,建议联系专业心理咨询或危机干预热线。")

        if memory:
            memory.add_message(session_id, "user", user_message)
            memory.add_message(session_id, "assistant", reply)
            memory.set_state(session_id, {
                "risk_level": risk_level, "transfer_triggered": True,
                "last_risk_score": risk_result["final_score"],
            })
        return JSONResponse({
            "session_id": session_id, "reply": reply,
            "risk_level": risk_level, "transfer_triggered": True, "sources": [],
        })

    # 4. RAG 知识检索 (不可用时跳过)
    sources = []
    rag_context = ""
    try:
        retriever = get_rag_retriever()
        if retriever is not None:
            rag_result = retriever.retrieve(user_message)
            rag_context = rag_result["context"]
            sources = rag_result["sources"]
    except Exception as e:
        logger.warning(f"RAG检索跳过(向量库可能未初始化): {e}")

    # 5. 获取对话历史
    history_text = ""
    if memory:
        history = memory.get_history(session_id, last_n=10)
        for msg in history:
            role = "用户" if msg.get("role") == "user" else "AI助手"
            history_text += f"{role}: {msg.get('content', '')[:150]}\n"

    # 6. 构建系统Prompt
    safety_constraints = ""
    if safety is not None:
        safety_constraints = safety.get_system_prompt_constraints()

    system_prompt = f"""你是一个温暖、专业的心理陪伴AI助手。

{safety_constraints}

{f"以下是从心理知识库检索到的专业知识,请在回答时参考:" + chr(10) + rag_context if rag_context else ""}

对话历史:
{history_text if history_text else "（无历史对话）"}

当前风险评估: {risk_level} (分数: {risk_result['final_score']:.2f})
{'【注意:用户处于中风险状态,请在回复中增加关怀和支持】' if risk_level == '中风险' else ''}"""

    # 7. LLM 生成回复
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            model=settings.LLM_MODEL,
            temperature=0.7,
            max_tokens=500,
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{user_message}"),
        ])
        chain = prompt | llm
        response = chain.invoke({"user_message": user_message})
        ai_reply = response.content.strip()
    except Exception as e:
        logger.error(f"LLM生成失败: {e}")
        ai_reply = "我现在遇到了一些技术问题,但我想让你知道,你的感受很重要。你能再告诉我一些吗?"

    # 8. 安全过滤(输出端) - safety不可用时跳过
    if safety is not None:
        output_check = safety.check_output(ai_reply, user_message)
        final_reply = output_check.get("reviewed_reply", ai_reply)
    else:
        final_reply = ai_reply

    # 9. 存入记忆
    if memory:
        memory.add_message(session_id, "user", user_message)
        memory.add_message(session_id, "assistant", final_reply)
        memory.set_state(session_id, {
            "risk_level": risk_level, "transfer_triggered": False,
            "last_risk_score": risk_result["final_score"],
        })

    logger.info(f"对话完成: session={session_id[:8]}..., risk={risk_level}, sources={len(sources)}")

    return JSONResponse({
        "session_id": session_id, "reply": final_reply,
        "risk_level": risk_level, "transfer_triggered": False,
        "sources": sources,
    })


# ==================== 流式对话接口 ====================
@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式对话接口 (SSE)"""
    session_id = request.session_id or str(uuid.uuid4())

    async def event_generator():
        safety = get_safety_filter()
        risk_assessor = get_risk_assessor()
        memory = get_session_memory()
        user_message = request.message

        # 风险评估
        if risk_assessor is not None:
            risk_result = risk_assessor.assess(user_message, request.assessment_data)
        else:
            risk_result = fallback_risk_assess(user_message)

        # 高风险 → 直接返回稳定话术
        if risk_result.get("need_transfer"):
            transfer_agent = get_transfer_agent()
            if transfer_agent is not None:
                transfer_result = transfer_agent.execute(
                    user_id=request.user_id or session_id, user_text=user_message,
                    risk_info={**risk_result, "timestamp": datetime.now().isoformat()},
                    conversation_history=memory.get_history(session_id) if memory else [],
                )
                reply = transfer_result.get("ai_companion_message", "我在这里陪你。")
            else:
                reply = "我听到你了,建议你联系专业心理咨询。"
            if memory:
                memory.add_message(session_id, "user", user_message)
                memory.add_message(session_id, "assistant", reply)
            yield f"data: {json.dumps({'type': 'risk_alert', 'risk_level': risk_result['final_level'], 'reply': reply}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            return

        # 正常对话: 流式输出
        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.prompts import ChatPromptTemplate

            llm = ChatOpenAI(
                api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL,
                model=settings.LLM_MODEL, temperature=0.7,
                max_tokens=500, streaming=True,
            )

            # RAG检索
            sources = []
            rag_context = ""
            try:
                retriever = get_rag_retriever()
                if retriever is not None:
                    rag_result = retriever.retrieve(user_message)
                    rag_context = rag_result["context"]
                    sources = rag_result["sources"]
            except Exception:
                pass

            # 对话历史
            history_text = ""
            if memory:
                history = memory.get_history(session_id, last_n=10)
                history_text = "\n".join(
                    f"{'用户' if m.get('role') == 'user' else 'AI助手'}: {m.get('content', '')[:150]}"
                    for m in history
                )

            safety_constraints = ""
            if safety is not None:
                safety_constraints = safety.get_system_prompt_constraints()

            system_prompt = f"""你是一个温暖、专业的心理陪伴AI助手。

{safety_constraints}

{f"专业知识参考: {rag_context}" if rag_context else ""}

对话历史:
{history_text or '（无历史）'}

当前风险: {risk_result['final_level']}"""

            yield f"data: {json.dumps({'type': 'risk', 'risk_level': risk_result['final_level']}, ensure_ascii=False)}\n\n"
            if sources:
                yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"

            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt), ("human", "{user_message}"),
            ])

            full_reply = ""
            try:
                chain = prompt | llm
                async for chunk in chain.astream({"user_message": user_message}):
                    token = chunk.content
                    if token:
                        full_reply += token
                        yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

                # 安全过滤
                if safety is not None:
                    output_check = safety.check_output(full_reply, user_message)
                    final_reply = output_check.get("reviewed_reply", full_reply)
                    if final_reply != full_reply:
                        yield f"data: {json.dumps({'type': 'corrected', 'reply': final_reply}, ensure_ascii=False)}\n\n"
                else:
                    final_reply = full_reply

                if memory:
                    memory.add_message(session_id, "user", user_message)
                    memory.add_message(session_id, "assistant", final_reply)
            except Exception as e:
                logger.error(f"流式生成失败: {e}")
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)[:100]}, ensure_ascii=False)}\n\n"

        except ImportError:
            yield f"data: {json.dumps({'type': 'error', 'message': 'LLM模块未安装(langchain-openai)'}, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# ==================== 知识库管理接口 ====================
@app.post("/api/knowledge/build")
async def build_knowledge_base(request: BuildKnowledgeRequest):
    """构建/更新心理知识库"""
    kb = get_knowledge_base()
    if kb is None:
        return JSONResponse({
            "code": 503,
            "message": "RAG模块不可用(需安装 langchain-huggingface, chromadb, sentence-transformers)",
        }, status_code=503)

    directory = request.directory or settings.KNOWLEDGE_BASE_DIR
    kb.build_vectorstore(directory=directory)

    return JSONResponse({
        "code": 200, "message": "知识库构建完成",
        "data": {"persist_dir": settings.CHROMA_PERSIST_DIR, "collection": settings.CHROMA_COLLECTION_NAME},
    })


@app.get("/api/knowledge/status")
async def knowledge_status():
    """知识库状态"""
    persist_dir = settings.CHROMA_PERSIST_DIR
    exists = os.path.exists(persist_dir) and bool(os.listdir(persist_dir)) if os.path.exists(persist_dir) else False
    return JSONResponse({
        "initialized": exists is not False,
        "persist_dir": persist_dir,
        "knowledge_dir": settings.KNOWLEDGE_BASE_DIR,
        "module_available": _module_status.get("rag"),
    })


# ==================== 风险评估接口 ====================
@app.post("/api/risk/assess")
async def risk_assess(request: RiskAssessRequest):
    """独立风险评估接口"""
    risk_assessor = get_risk_assessor()
    if risk_assessor is not None:
        result = risk_assessor.assess(request.text, request.assessment_data)
    else:
        result = fallback_risk_assess(request.text)

    return JSONResponse({
        "code": 200,
        "data": {
            "final_score": round(result["final_score"], 3),
            "final_level": result["final_level"],
            "ml_result": result.get("ml_result"),
            "llm_result": result.get("llm_result"),
            "decision_reason": result.get("decision_reason"),
            "need_transfer": result.get("need_transfer"),
        },
    })


# ==================== 健康检查 ====================
@app.get("/api/health")
async def health():
    """健康检查 (不触发模块初始化)"""
    return JSONResponse({
        "status": "ok",
        "version": settings.APP_VERSION,
        "llm_configured": bool(settings.LLM_API_KEY),
        "modules": {
            "llm": bool(settings.LLM_API_KEY),
            "rag": _module_status.get("rag"),
            "risk": _module_status.get("risk"),
            "agent": _module_status.get("agent"),
            "safety": _module_status.get("safety"),
            "memory": _module_status.get("memory"),
            "original_db": ORIGINAL_MODULES_AVAILABLE,
        },
    })


# ==================== 启动 ====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
