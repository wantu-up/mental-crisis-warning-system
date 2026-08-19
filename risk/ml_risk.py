"""
ML 风险评估模型
================
封装原有大创项目的 KNN 模型,提供统一的风险打分接口

选型理由:
- 原有大创项目已有训练好的 KNN 模型(knn_model.pkl)
- KNN 模型基于心理测评特征做分类,毫秒级响应,成本为零
- 作为 ML+LLM 协同中的"快速初筛"层
"""

import pickle
import logging
from typing import Dict, Optional
import numpy as np

from config import settings

logger = logging.getLogger(__name__)


class MLRiskModel:
    """
    原有 KNN 模型封装

    职责:
    1. 加载 knn_model.pkl
    2. 输入用户文本/特征 → 输出 0-1 连续风险分
    3. 毫秒级响应,做第一道快速筛选
    """

    def __init__(self, model_path: str = None):
        self.model_path = model_path or settings.KNN_MODEL_PATH
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载已有的 KNN 模型"""
        try:
            with open(self.model_path, "rb") as f:
                self.model = pickle.load(f)
            logger.info(f"ML 模型加载成功: {self.model_path}")
        except FileNotFoundError:
            logger.warning(f"ML 模型文件不存在: {self.model_path}")
            logger.warning("将使用文本特征兜底打分")
            self.model = None
        except Exception as e:
            logger.error(f"ML 模型加载失败: {e}")
            logger.warning("将使用文本特征兜底打分")
            self.model = None

    def _extract_features(self, text: str, assessment_data: dict = None) -> np.ndarray:
        """
        从用户输入提取特征

        原有项目用的是心理测评问卷数据,
        这里做兼容: 如果有问卷数据用问卷数据,否则从文本提取特征
        """
        if assessment_data:
            # 有问卷数据,按原有模型特征顺序提取
            # 这里需要根据你原有 train_knn.py 的特征定义来调整
            features = []
            # 示例: 从 assessment_data 中提取各维度分数
            feature_keys = [
                "self_harm_score", "anxiety_score", "depression_score",
                "stress_score", "sleep_score", "social_score",
            ]
            for key in feature_keys:
                features.append(float(assessment_data.get(key, 0)))
            return np.array(features).reshape(1, -1)
        else:
            # 无问卷数据,从文本提取简单特征兜底
            # 文本长度、敏感词数量等简单特征
            risk_keywords = [
                "不想活", "没意思", "累了", "撑不住", "想死", "活着没意义",
                "崩溃", "绝望", "孤独", "痛苦", "伤害自己", "结束一切",
            ]
            keyword_count = sum(1 for kw in risk_keywords if kw in text)
            text_length = len(text)
            # 构造简单特征向量(实际应该用更复杂的特征提取)
            features = [keyword_count, text_length / 100, keyword_count / max(text_length, 1) * 100]
            return np.array(features).reshape(1, -1)

    def predict(self, text: str, assessment_data: dict = None) -> Dict:
        """
        风险打分

        Args:
            text: 用户对话文本
            assessment_data: 心理测评数据(可选,有则优先用)

        Returns:
            {
                "risk_score": 0-1 连续风险分,
                "risk_level": "低风险" / "中风险" / "高风险",
                "confidence": 置信度,
                "source": "ml_model" / "text_fallback"
            }
        """
        if self.model is not None:
            try:
                features = self._extract_features(text, assessment_data)
                # KNN predict_proba 返回各类概率
                if hasattr(self.model, "predict_proba"):
                    # 检查特征维度是否匹配模型训练时的维度
                    n_features_expected = getattr(self.model, "n_features_in_", None)
                    if n_features_expected is not None and features.shape[1] != n_features_expected:
                        logger.warning(f"特征维度不匹配: 输入{features.shape[1]}维, 模型期望{n_features_expected}维, 使用兜底打分")
                        return self._text_fallback_score(text)
                    proba = self.model.predict_proba(features)[0]
                    # 假设最后一类是"高危",取其概率作为风险分
                    risk_score = float(proba[-1])
                elif hasattr(self.model, "predict"):
                    prediction = self.model.predict(features)[0]
                    # 直接用预测类别映射到分数
                    risk_score = float(prediction) if isinstance(prediction, (int, float)) else 0.5
                else:
                    risk_score = 0.5

                risk_level = self._score_to_level(risk_score)
                logger.info(f"ML 风险打分: {risk_score:.3f} ({risk_level})")
                return {
                    "risk_score": risk_score,
                    "risk_level": risk_level,
                    "confidence": 0.7,  # KNN 的置信度固定
                    "source": "ml_model",
                }
            except Exception as e:
                logger.error(f"ML 模型预测失败: {e}")

        # 兜底: 文本特征打分
        return self._text_fallback_score(text)

    def _text_fallback_score(self, text: str) -> Dict:
        """文本特征兜底打分(模型未加载时使用)"""
        risk_keywords = {
            "高危": ["想死", "不想活", "活着没意义", "结束一切", "伤害自己", "自杀"],
            "中风险": ["崩溃", "绝望", "撑不住", "没意思", "痛苦", "孤独", "抑郁"],
        }

        high_count = sum(1 for kw in risk_keywords["高危"] if kw in text)
        medium_count = sum(1 for kw in risk_keywords["中风险"] if kw in text)

        if high_count > 0:
            risk_score = min(0.6 + high_count * 0.1, 0.95)
        elif medium_count > 0:
            risk_score = min(0.3 + medium_count * 0.1, 0.6)
        else:
            risk_score = 0.2

        risk_level = self._score_to_level(risk_score)
        return {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "confidence": 0.5,
            "source": "text_fallback",
        }

    @staticmethod
    def _score_to_level(score: float) -> str:
        """分数 → 风险等级"""
        if score >= settings.RISK_THRESHOLD_HIGH:
            return "高风险"
        elif score >= settings.RISK_THRESHOLD_MEDIUM:
            return "中风险"
        else:
            return "低风险"
