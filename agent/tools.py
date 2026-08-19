"""
Agent 工具: 通知接口 + 报告生成
================================
通过 Tool Calling 封装为独立工具

选型理由:
- 通知接口封装为工具,便于解耦测试和将来替换(如换成电话通知)
- 报告生成用LLM做上下文压缩,避免传递超长对话历史
- 工具有超时熔断 + fallback降级
"""

import json
import logging
from typing import Dict
import asyncio

import httpx
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import settings

logger = logging.getLogger(__name__)


class NotificationTool:
    """
    通知工具: 调用外部接口通知值班心理咨询师

    支持超时熔断 + fallback降级
    """

    def __init__(self):
        self.webhook_url = settings.NOTIFY_WEBHOOK_URL
        self.timeout = settings.NOTIFY_TIMEOUT

    async def send_notification(self, user_id: str, risk_info: dict, context_summary: str) -> Dict:
        """
        发送转人工通知

        Args:
            user_id: 用户标识
            risk_info: 风险评估信息
            context_summary: 对话上下文摘要

        Returns:
            {"success": bool, "message": str, "fallback": bool}
        """
        if not self.webhook_url:
            logger.warning("未配置通知接口webhook,降级为本地日志记录")
            # Fallback: 记录到本地日志/数据库
            logger.warning(f"[转人工通知-FALLBACK] 用户={user_id}, 风险={risk_info.get('final_level')}")
            return {
                "success": False,
                "message": "通知接口未配置,已降级为本地日志记录",
                "fallback": True,
            }

        payload = {
            "user_id": user_id,
            "risk_level": risk_info.get("final_level"),
            "risk_score": risk_info.get("final_score"),
            "risk_reasoning": risk_info.get("decision_reason"),
            "context_summary": context_summary,
            "timestamp": risk_info.get("timestamp", ""),
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    self.webhook_url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                logger.info(f"转人工通知发送成功: 用户={user_id}")
                return {
                    "success": True,
                    "message": "通知已发送给值班咨询师",
                    "fallback": False,
                }
        except httpx.TimeoutException:
            logger.error("通知接口超时,降级为本地记录")
            return {
                "success": False,
                "message": "通知接口超时,已降级为本地记录",
                "fallback": True,
            }
        except Exception as e:
            logger.error(f"通知发送失败: {e}, 降级为本地记录")
            return {
                "success": False,
                "message": f"通知失败: {str(e)[:50]}, 已降级",
                "fallback": True,
            }


class ReportTool:
    """
    报告生成工具: 用LLM压缩对话历史,生成风险评估报告

    选型理由:
    - 转人工时不能把几十轮原始对话全发给咨询师(太长看不完)
    - 用LLM做摘要压缩,只保留关键风险信息
    - 咨询师拿到的是"结构化摘要"而非"原始聊天记录"
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            model=settings.LLM_MODEL,
            temperature=0.2,
            max_tokens=500,
        )

    def generate_report(self, conversation_history: list, risk_info: dict) -> str:
        """
        生成转人工报告

        Args:
            conversation_history: 对话历史 [{"role": "user"/"assistant", "content": "..."}]
            risk_info: 风险评估信息

        Returns:
            结构化的转人工报告文本
        """
        # 格式化对话历史
        conversation_text = ""
        for msg in conversation_history[-settings.TRANSFER_CONTEXT_TURNS:]:
            role = "用户" if msg.get("role") == "user" else "AI助手"
            conversation_text += f"{role}: {msg.get('content', '')[:200]}\n"

        report_prompt = """你是心理危机干预系统的报告生成器。请根据以下信息,生成一份简洁的转人工报告。

对话历史:
{conversation}

风险评估:
- 风险等级: {risk_level}
- 风险分数: {risk_score}
- 判定理由: {reasoning}

请生成结构化报告,包含:
1. 【风险概述】一句话总结用户当前状态
2. 【关键风险点】列出2-3个关键风险指标
3. 【对话摘要】用100字以内概括对话核心内容
4. 【建议干预方向】给咨询师的建议

格式简洁,每项一行。"""

        prompt = ChatPromptTemplate.from_template(report_prompt)
        chain = prompt | self.llm

        try:
            response = chain.invoke({
                "conversation": conversation_text,
                "risk_level": risk_info.get("final_level", "未知"),
                "risk_score": f"{risk_info.get('final_score', 0):.2f}",
                "reasoning": risk_info.get("decision_reason", "未提供"),
            })
            report = response.content.strip()
            logger.info(f"转人工报告生成完成: {len(report)} 字符")
            return report
        except Exception as e:
            logger.error(f"报告生成失败: {e}")
            # Fallback: 简单格式
            return (
                f"【风险概述】用户风险等级: {risk_info.get('final_level', '未知')}\n"
                f"【风险分数】{risk_info.get('final_score', 0):.2f}\n"
                f"【判定理由】{risk_info.get('decision_reason', '未提供')}\n"
                f"【对话历史】(报告生成失败,附原始对话)\n{conversation_text[:500]}"
            )
