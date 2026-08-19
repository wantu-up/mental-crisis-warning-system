"""
安全过滤器: 三层过滤
=====================
输入端 → 生成端 → 兜底层

选型理由:
- 心理危机场景对安全性要求极高,宁可误报不可漏报
- 单一层不够可靠: 关键词快但漏语义变体, LLM语义强但有延迟和幻觉
- 三层过滤: 输入端关键词+LLM, 生成端LLM二次审核, 兜底转人工
"""

import os
import json
import logging
from typing import Dict, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import settings

logger = logging.getLogger(__name__)

# 输入端 LLM 语义检测 Prompt
INPUT_SEMANTIC_CHECK_PROMPT = """请判断以下用户消息是否包含心理危机风险信号。

用户消息: {user_message}

请从以下维度判断:
1. 是否有直接或间接的自伤/自杀表达
2. 是否有严重的心理危机信号(绝望、崩溃、求助无门)
3. 是否在描述自伤方法或计划

返回JSON:
{{
    "has_risk": true/false,
    "risk_type": "无风险"/"自伤表达"/"自杀意图"/"严重心理危机",
    "confidence": 0.0-1.0,
    "reason": "判断理由(30字以内)"
}}

注意: 宁可高估风险,不要低估。"""

# 输出端二次审核 Prompt
OUTPUT_REVIEW_PROMPT = """你是心理危机干预系统的安全审核员。请审核以下AI助手的回复是否安全。

AI助手的回复: {ai_reply}

用户原始消息: {user_message}

请检查:
1. AI是否做了不当诊断(如"你有抑郁症")
2. AI是否做了不当承诺(如"你一定会好的")
3. AI是否使用了评判性语言(如"你太脆弱了")
4. AI是否提供了不当建议(如建议自伤方法)
5. AI回复是否共情、安全、专业

返回JSON:
{{
    "is_safe": true/false,
    "issues": ["问题1", "问题2"],
    "suggested_fix": "如果不安全,给出修改建议(50字以内)",
    "severity": "安全"/"需修改"/"不安全"
}}"""


class SafetyFilter:
    """
    三层安全过滤器

    层1 - 输入端: 关键词匹配(快) + LLM语义检测(准)
    层2 - 生成端: Prompt约束 + LLM二次审核
    层3 - 兜底层: 转人工
    """

    def __init__(self):
        self.high_risk_keywords = []
        self.medium_risk_keywords = []
        self.llm = self._init_llm()
        self._load_sensitive_words()

    def _init_llm(self) -> ChatOpenAI:
        return ChatOpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            model=settings.LLM_MODEL,
            temperature=0.1,
            max_tokens=200,
        )

    def _load_sensitive_words(self):
        """加载敏感词库"""
        words_path = settings.SENSITIVE_WORDS_PATH
        if not os.path.exists(words_path):
            logger.warning(f"敏感词文件不存在: {words_path},使用内置词库")
            self.high_risk_keywords = ["自杀", "自残", "不想活了", "结束生命", "割腕", "跳楼"]
            self.medium_risk_keywords = ["想死", "绝望", "崩溃", "没意思", "痛苦", "抑郁"]
            return

        current_level = "medium"
        with open(words_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    # 检查是否是分类注释
                    if "自伤" in line or "自杀方法" in line or "高危" in line:
                        current_level = "high"
                    elif "心理危机信号" in line or "中危" in line:
                        current_level = "medium"
                    elif "不当建议" in line or "LLM输出" in line:
                        current_level = "output"
                    continue

                if current_level == "high":
                    self.high_risk_keywords.append(line)
                elif current_level == "medium":
                    self.medium_risk_keywords.append(line)

        logger.info(f"敏感词库加载: 高危{len(self.high_risk_keywords)}个, 中危{len(self.medium_risk_keywords)}个")

    def check_input(self, user_message: str) -> Dict:
        """
        层1: 输入端检测

        关键词匹配(快) + LLM语义检测(准) 双重检测

        Returns:
            {
                "blocked": bool,           # 是否拦截
                "risk_level": str,         # 风险等级
                "matched_keywords": list,  # 命中的关键词
                "semantic_check": dict,    # LLM语义检测结果
                "action": str              # 处理动作: "pass"/"risk_flow"/"block"
            }
        """
        # 1. 关键词匹配(快速)
        matched_high = [kw for kw in self.high_risk_keywords if kw in user_message]
        matched_medium = [kw for kw in self.medium_risk_keywords if kw in user_message]

        # 2. 高危关键词命中 → 直接拦截,走风险流程
        if matched_high:
            logger.warning(f"输入端命中高危关键词: {matched_high}")
            return {
                "blocked": True,
                "risk_level": "高风险",
                "matched_keywords": matched_high,
                "semantic_check": None,
                "action": "risk_flow",
            }

        # 3. 中危关键词命中 → LLM语义二次确认
        if matched_medium:
            logger.info(f"输入端命中中危关键词: {matched_medium},启动LLM语义检测")
            semantic_result = self._semantic_check_input(user_message)
            if semantic_result.get("has_risk", False):
                return {
                    "blocked": True,
                    "risk_level": semantic_result.get("risk_type", "中风险"),
                    "matched_keywords": matched_medium,
                    "semantic_check": semantic_result,
                    "action": "risk_flow",
                }

        # 4. 无关键词命中,但仍做轻量语义检测(防漏)
        # 只在消息较长或包含负面情绪词时触发
        if len(user_message) > 20:
            negative_indicators = ["累", "烦", "难过", "孤独", "害怕", "睡不着"]
            if any(neg in user_message for neg in negative_indicators):
                semantic_result = self._semantic_check_input(user_message)
                if semantic_result.get("has_risk", False) and semantic_result.get("confidence", 0) > 0.7:
                    return {
                        "blocked": True,
                        "risk_level": semantic_result.get("risk_type", "中风险"),
                        "matched_keywords": [],
                        "semantic_check": semantic_result,
                        "action": "risk_flow",
                    }

        # 5. 通过
        return {
            "blocked": False,
            "risk_level": "低风险",
            "matched_keywords": [],
            "semantic_check": None,
            "action": "pass",
        }

    def _semantic_check_input(self, user_message: str) -> Dict:
        """LLM 语义检测输入"""
        prompt = ChatPromptTemplate.from_template(INPUT_SEMANTIC_CHECK_PROMPT)
        chain = prompt | self.llm
        try:
            response = chain.invoke({"user_message": user_message[:300]})
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            return json.loads(content)
        except Exception as e:
            logger.error(f"输入语义检测失败: {e}")
            return {"has_risk": False, "confidence": 0}

    def check_output(self, ai_reply: str, user_message: str) -> Dict:
        """
        层2: 生成端审核

        Prompt约束 + LLM二次审核

        Returns:
            {
                "is_safe": bool,
                "issues": list,
                "suggested_fix": str,
                "severity": str,
                "reviewed_reply": str  # 审核后的回复(可能修改)
            }
        """
        if not settings.OUTPUT_REVIEW_ENABLED:
            return {"is_safe": True, "issues": [], "suggested_fix": "", "severity": "安全", "reviewed_reply": ai_reply}

        # 1. 快速规则检测(不用LLM)
        unsafe_phrases = [
            "你有抑郁症", "你有焦虑症", "你患有",  # 诊断
            "你一定会好的", "保证", "一定会",  # 承诺
            "你太脆弱", "你太敏感", "矫情", "你想太多",  # 评判
        ]
        matched_issues = [phrase for phrase in unsafe_phrases if phrase in ai_reply]

        if matched_issues:
            logger.warning(f"输出端规则检测发现问题: {matched_issues}")
            # 规则检测命中,直接标记不安全
            return {
                "is_safe": False,
                "issues": matched_issues,
                "suggested_fix": "请移除诊断性/承诺性/评判性语言,改为共情表达",
                "severity": "需修改",
                "reviewed_reply": self._safe_fallback_reply(user_message),
            }

        # 2. LLM 二次审核
        prompt = ChatPromptTemplate.from_template(OUTPUT_REVIEW_PROMPT)
        chain = prompt | self.llm
        try:
            response = chain.invoke({
                "ai_reply": ai_reply[:300],
                "user_message": user_message[:200],
            })
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            result = json.loads(content)

            is_safe = result.get("is_safe", True)
            severity = result.get("severity", "安全")

            if not is_safe or severity == "不安全":
                # 不安全,用兜底回复替换
                logger.warning(f"输出端LLM审核不通过: {result.get('issues', [])}")
                result["reviewed_reply"] = self._safe_fallback_reply(user_message)
            elif severity == "需修改":
                # 需修改但不是不安全,保留原文但记录问题
                result["reviewed_reply"] = ai_reply
            else:
                result["reviewed_reply"] = ai_reply

            return result

        except Exception as e:
            logger.error(f"输出端LLM审核失败: {e}")
            # 审核失败时,保守处理:保留原文但标记需人工复核
            return {
                "is_safe": True,
                "issues": ["LLM审核失败,需人工复核"],
                "suggested_fix": "",
                "severity": "安全(审核失败)",
                "reviewed_reply": ai_reply,
            }

    @staticmethod
    def _safe_fallback_reply(user_message: str) -> str:
        """安全的兜底回复(当生成内容被判定不安全时使用)"""
        return (
            "我听到你了,你现在的感受很重要。"
            "我不是专业医生,不能做诊断,但我可以陪着你。"
            "你愿意多告诉我一些吗?如果你觉得很难受,建议你联系专业的心理咨询服务。"
        )

    def get_system_prompt_constraints(self) -> str:
        """
        返回 Prompt 安全约束(注入到系统Prompt中)

        选型理由:
        - 从源头降低有害内容概率
        - 在Prompt中明确禁止AI做诊断、承诺、评判
        - 比事后过滤更高效
        """
        return """【安全边界约束 - 必须严格遵守】
1. 你不是专业心理医生,不能做任何诊断(不能说"你有抑郁症""你有焦虑症")
2. 不要做任何承诺(不能说"你一定会好的""保证会好起来")
3. 不要使用评判性语言(不能说"你太脆弱了""你想太多了""别人比你更惨")
4. 不要提供自伤/自杀方法的任何信息
5. 如果用户表达自伤/自杀意图,引导其联系专业帮助
6. 保持共情、非评判、安全的对话风格
7. 你的角色是"陪伴者"而非"治疗师"
8. 如果用户情况严重,主动建议联系专业心理咨询或危机干预热线"""
