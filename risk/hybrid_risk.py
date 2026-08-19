"""
混合风险评估器: ML + LLM 协同
================================
核心决策模块: 加权融合 ML 和 LLM 的风险分数

选型理由:
- 为兼顾风险评估准确率和响应速度
- ML模型做实时打分(毫秒级,成本零)
- LLM做中风险区间的二次语义分析(更准但慢)
- 两者加权决策,高风险时LLM有一票否决权
"""

import logging
from typing import Dict, Optional

from config import settings
from .ml_risk import MLRiskModel
from .llm_risk import LLMRiskAnalyzer

logger = logging.getLogger(__name__)


class HybridRiskAssessor:
    """
    ML + LLM 协同风险评估器

    决策流程:
    1. ML模型先做快速打分(毫秒级)
    2. 如果ML判高风险 → 直接触发转人工(不等LLM,抢时间)
    3. 如果ML判低风险 → LLM不做二次分析(省成本)
    4. 如果ML判中风险 → LLM做二次语义分析
    5. 加权决策: ML分数×0.6 + LLM分数×0.4
    6. 如果LLM判高风险(一票否决) → 最终判高风险
    """

    def __init__(self):
        self.ml_model = MLRiskModel()
        self.llm_analyzer = LLMRiskAnalyzer()

    def assess(self, user_text: str, assessment_data: dict = None) -> Dict:
        """
        混合风险评估

        Args:
            user_text: 用户对话文本
            assessment_data: 心理测评数据(可选)

        Returns:
            {
                "final_score": 最终风险分(0-1),
                "final_level": 最终风险等级,
                "ml_result": ML模型结果,
                "llm_result": LLM分析结果(如果有),
                "decision_reason": 决策理由,
                "need_transfer": 是否需要转人工
            }
        """
        # 1. ML 快速打分
        ml_result = self.ml_model.predict(user_text, assessment_data)
        ml_score = ml_result["risk_score"]
        ml_level = ml_result["risk_level"]

        # 2. 如果 ML 判高风险,直接触发(不等LLM,抢时间)
        if ml_level == "高风险":
            logger.warning(f"ML判定高风险(score={ml_score:.3f}),直接触发转人工")
            return {
                "final_score": ml_score,
                "final_level": "高风险",
                "ml_result": ml_result,
                "llm_result": None,
                "decision_reason": "ML模型判定高风险,直接触发转人工(不等LLM分析,抢时间)",
                "need_transfer": True,
            }

        # 3. 如果 ML 判低风险,LLM不做二次分析(省成本)
        if ml_level == "低风险" and ml_score < 0.25:
            logger.info(f"ML判定低风险(score={ml_score:.3f}),跳过LLM分析")
            return {
                "final_score": ml_score,
                "final_level": "低风险",
                "ml_result": ml_result,
                "llm_result": None,
                "decision_reason": "ML模型判定低风险,无需LLM二次分析",
                "need_transfer": False,
            }

        # 4. ML 判中风险(或低风险但分数>0.25) → LLM 二次分析
        logger.info(f"ML判定{ml_level}(score={ml_score:.3f}),启动LLM二次分析")
        llm_result = self.llm_analyzer.analyze(user_text, ml_score)
        llm_score = float(llm_result.get("risk_score", ml_score))
        llm_level = llm_result.get("risk_level", "中风险")

        # 5. 加权决策
        weighted_score = ml_score * settings.ML_WEIGHT + llm_score * settings.LLM_WEIGHT

        # 6. LLM 一票否决: 如果LLM判高风险,最终判高风险
        if llm_level == "高风险":
            final_level = "高风险"
            final_score = max(weighted_score, llm_score)
            decision_reason = (
                f"加权分={weighted_score:.3f}(ML={ml_score:.3f}×{settings.ML_WEIGHT}"
                f" + LLM={llm_score:.3f}×{settings.LLM_WEIGHT}),"
                f"LLM一票否决判高风险"
            )
            need_transfer = True
        elif weighted_score >= settings.RISK_THRESHOLD_HIGH:
            final_level = "高风险"
            final_score = weighted_score
            decision_reason = (
                f"加权分={weighted_score:.3f} >= {settings.RISK_THRESHOLD_HIGH},判高风险"
            )
            need_transfer = True
        elif weighted_score >= settings.RISK_THRESHOLD_MEDIUM:
            final_level = "中风险"
            final_score = weighted_score
            decision_reason = (
                f"加权分={weighted_score:.3f},判中风险"
            )
            need_transfer = False
        else:
            final_level = "低风险"
            final_score = weighted_score
            decision_reason = (
                f"加权分={weighted_score:.3f},判低风险"
            )
            need_transfer = False

        logger.info(f"混合评估最终: {final_level} (score={final_score:.3f}) - {decision_reason}")

        return {
            "final_score": final_score,
            "final_level": final_level,
            "ml_result": ml_result,
            "llm_result": llm_result,
            "decision_reason": decision_reason,
            "need_transfer": need_transfer,
        }
