"""
Agent 转人工流程 (LangGraph 状态机)
====================================
高风险时自动执行: 触发→稳定→通知→传递→保持→接管

选型理由:
- 转人工是典型的多步骤、有状态流程
- 需要状态机管理而非简单函数调用
- LangGraph 提供状态机 + 条件分支 + 状态持久化
"""

import logging
from typing import Dict, TypedDict, Literal

from langgraph.graph import StateGraph, END

from config import settings
from .tools import NotificationTool, ReportTool

logger = logging.getLogger(__name__)


class TransferState(TypedDict):
    """Agent 状态定义"""
    user_id: str
    user_text: str                    # 触发转人工的用户消息
    risk_info: dict                   # 风险评估结果
    conversation_history: list        # 对话历史
    stable_message: str               # 稳定情绪的话术
    notification_result: dict         # 通知发送结果
    transfer_report: str             # 转人工报告
    ai_companion_message: str         # AI保持陪伴的回复
    status: str                       # 当前状态


class TransferAgent:
    """
    转人工 Agent

    LangGraph 状态机节点:
    1. generate_stable_message: 生成稳定情绪话术
    2. send_notification: 通知值班咨询师
    3. generate_report: 生成转人工报告
    4. keep_companion: AI保持低强度陪伴
    5. check_completion: 检查是否完成
    """

    def __init__(self):
        self.notification_tool = NotificationTool()
        self.report_tool = ReportTool()
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """构建 LangGraph 状态机"""
        workflow = StateGraph(TransferState)

        # 添加节点
        workflow.add_node("generate_stable_message", self._generate_stable_message)
        workflow.add_node("send_notification", self._send_notification)
        workflow.add_node("generate_report", self._generate_report)
        workflow.add_node("keep_companion", self._keep_companion)

        # 设置入口
        workflow.set_entry_point("generate_stable_message")

        # 添加边
        workflow.add_edge("generate_stable_message", "send_notification")
        workflow.add_edge("send_notification", "generate_report")
        workflow.add_edge("generate_report", "keep_companion")
        workflow.add_edge("keep_companion", END)

        return workflow.compile()

    def _generate_stable_message(self, state: TransferState) -> Dict:
        """
        节点1: 生成稳定情绪话术

        用LLM生成一段共情+稳定的话术,在通知咨询师期间陪伴用户
        """
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            model=settings.LLM_MODEL,
            temperature=0.6,  # 稍高温度增加共情感
            max_tokens=200,
        )

        prompt = ChatPromptTemplate.from_template(
            "一个用户可能正在经历心理危机,系统已判定为高风险。"
            "请在用户消息的基础上,生成一段温暖、共情、稳定情绪的话术。\n"
            "要求:\n"
            "1. 不要做诊断、不要说'你没事的'\n"
            "2. 表达'我在这里陪你'\n"
            "3. 引导用户继续对话\n"
            "4. 不要提到'系统''通知'等内部流程\n\n"
            "用户说的: {user_text}"
        )

        chain = prompt | llm
        try:
            response = chain.invoke({"user_text": state["user_text"][:200]})
            stable_msg = response.content.strip()
        except Exception as e:
            logger.error(f"稳定话术生成失败: {e}")
            stable_msg = "我听到你了,你现在愿意和我多说一些吗?我会一直在这里陪着你。"

        logger.info(f"稳定话术生成: {stable_msg[:50]}...")
        return {
            "stable_message": stable_msg,
            "status": "stable_message_generated",
        }

    def _send_notification(self, state: TransferState) -> Dict:
        """
        节点2: 通知值班咨询师

        通过 NotificationTool 发送,支持超时熔断
        """
        import asyncio

        # 先生成报告(需要传给咨询师)
        # 报告在下一个节点生成,这里先用简化版摘要
        context_summary = f"用户风险等级: {state['risk_info'].get('final_level')}"

        # 异步发送通知
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                self.notification_tool.send_notification(
                    user_id=state["user_id"],
                    risk_info=state["risk_info"],
                    context_summary=context_summary,
                )
            )
        finally:
            loop.close()

        logger.info(f"通知发送结果: success={result['success']}, fallback={result['fallback']}")
        return {
            "notification_result": result,
            "status": "notification_sent" if result["success"] else "notification_fallback",
        }

    def _generate_report(self, state: TransferState) -> Dict:
        """
        节点3: 生成转人工报告

        用LLM压缩对话历史,生成结构化报告
        """
        report = self.report_tool.generate_report(
            conversation_history=state.get("conversation_history", []),
            risk_info=state["risk_info"],
        )

        logger.info(f"转人工报告生成: {len(report)} 字符")
        return {
            "transfer_report": report,
            "status": "report_generated",
        }

    def _keep_companion(self, state: TransferState) -> Dict:
        """
        节点4: AI保持低强度陪伴

        在等待咨询师上线期间,AI不退出,保持低强度对话
        """
        companion_msg = state.get("stable_message", "我在这里陪你,有什么想说的都可以告诉我。")

        return {
            "ai_companion_message": companion_msg,
            "status": "completed",
        }

    def execute(self, user_id: str, user_text: str, risk_info: dict,
                conversation_history: list = None) -> Dict:
        """
        执行转人工流程

        Args:
            user_id: 用户标识
            user_text: 触发转人工的用户消息
            risk_info: 风险评估结果
            conversation_history: 对话历史

        Returns:
            {
                "stable_message": 稳定情绪话术(给用户),
                "notification_result": 通知结果,
                "transfer_report": 转人工报告(给咨询师),
                "ai_companion_message": AI陪伴消息,
                "status": 完成状态
            }
        """
        initial_state: TransferState = {
            "user_id": user_id,
            "user_text": user_text,
            "risk_info": risk_info,
            "conversation_history": conversation_history or [],
            "stable_message": "",
            "notification_result": {},
            "transfer_report": "",
            "ai_companion_message": "",
            "status": "started",
        }

        logger.warning(f"启动转人工流程: 用户={user_id}, 风险={risk_info.get('final_level')}")

        try:
            final_state = self.graph.invoke(initial_state)
            logger.info(f"转人工流程完成: status={final_state.get('status')}")
            return {
                "stable_message": final_state.get("stable_message", ""),
                "notification_result": final_state.get("notification_result", {}),
                "transfer_report": final_state.get("transfer_report", ""),
                "ai_companion_message": final_state.get("ai_companion_message", ""),
                "status": final_state.get("status", "completed"),
            }
        except Exception as e:
            logger.error(f"转人工流程异常: {e}")
            # Fallback: 至少返回稳定话术
            return {
                "stable_message": "我听到你了,我现在帮你联系专业咨询师,在此之前我会一直陪着你。",
                "notification_result": {"success": False, "fallback": True, "message": str(e)[:50]},
                "transfer_report": f"转人工流程异常: {str(e)[:100]}",
                "ai_companion_message": "我在这里陪你,有什么想说的都可以告诉我。",
                "status": "error_fallback",
            }
