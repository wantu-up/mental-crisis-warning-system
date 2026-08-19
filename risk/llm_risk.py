"""
LLM 风险语义分析
=================
用 LLM 对 ML 模型判定的"中风险"区间做二次语义分析

选型理由:
- ML 模型快但语义理解弱(只能基于固定特征打分)
- LLM 能理解上下文语义(如"累了"在不同语境下风险不同)
- 只对中风险区间调用 LLM,避免全量请求导致延迟和成本
"""

import json
import logging
from typing import Dict

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import settings

logger = logging.getLogger(__name__)

RISK_ANALYSIS_PROMPT = """你是一个专业的心理危机评估专家。请分析以下用户对话文本的心理风险等级。

用户对话: {user_text}

ML模型初步打分: {ml_score} (0=无风险, 1=极高风险)

请从以下维度分析:
1. 情绪状态(是否有明显的负面情绪:抑郁、焦虑、绝望、愤怒)
2. 自伤/自杀意图(是否有直接或间接的自伤表达)
3. 求助意愿(是否在主动寻求帮助,还是已经放弃)
4. 语境理解(同一句话在不同语境下风险不同,如"累了"可能是生理疲惫也可能是心理崩溃)

请返回JSON格式:
{{
    "risk_score": 0.0-1.0之间的风险分数,
    "risk_level": "低风险" 或 "中风险" 或 "高风险",
    "reasoning": "简要分析理由(50字以内)",
    "key_indicators": ["关键风险指标1", "关键风险指标2"],
    "suggested_action": "建议动作: 正常对话/增加关怀/转人工"
}}

注意:
- 宁可高估风险,不可低估
- 如果有明确自伤/自杀表达,直接判高风险
- 如果只是日常倾诉无明显风险指标,判低风险"""


class LLMRiskAnalyzer:
    """
    LLM 语义风险分析器

    对 ML 模型判定的中风险区间做二次分析
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            model=settings.LLM_MODEL,
            temperature=0.1,  # 极低温度,保证评估一致性
            max_tokens=300,
        )

    def analyze(self, user_text: str, ml_score: float = None) -> Dict:
        """
        LLM 语义风险分析

        Args:
            user_text: 用户对话文本
            ml_score: ML模型打分(提供给LLM参考)

        Returns:
            {
                "risk_score": LLM判定风险分,
                "risk_level": 风险等级,
                "reasoning": 分析理由,
                "key_indicators": 关键指标,
                "suggested_action": 建议动作
            }
        """
        prompt = ChatPromptTemplate.from_template(RISK_ANALYSIS_PROMPT)
        chain = prompt | self.llm

        try:
            response = chain.invoke({
                "user_text": user_text[:500],  # 截断避免Token超限
                "ml_score": f"{ml_score:.2f}" if ml_score else "未提供",
            })

            # 解析 JSON 响应
            content = response.content.strip()
            # 处理可能被 ```json 包裹的情况
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            result = json.loads(content)

            # 确保字段完整
            result.setdefault("risk_score", ml_score or 0.5)
            result.setdefault("risk_level", "中风险")
            result.setdefault("reasoning", "")
            result.setdefault("key_indicators", [])
            result.setdefault("suggested_action", "正常对话")

            logger.info(f"LLM 风险分析: {result['risk_score']:.3f} ({result['risk_level']}) - {result['reasoning']}")
            return result

        except json.JSONDecodeError as e:
            logger.error(f"LLM 响应JSON解析失败: {e}")
            # 解析失败时,如果有ML分数就用ML分数兜底
            return {
                "risk_score": ml_score or 0.5,
                "risk_level": "中风险",
                "reasoning": "LLM分析解析失败,使用ML分数兜底",
                "key_indicators": [],
                "suggested_action": "增加关怀",
            }
        except Exception as e:
            logger.error(f"LLM 风险分析失败: {e}")
            return {
                "risk_score": ml_score or 0.5,
                "risk_level": "中风险",
                "reasoning": f"LLM分析异常: {str(e)[:50]}",
                "key_indicators": [],
                "suggested_action": "增加关怀",
            }
