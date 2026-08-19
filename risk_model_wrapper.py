"""
KNN 风险模型包装器 (连续风险分版)
==================================
将 scikit-learn 的 KNeighborsClassifier 包装为可输出"连续风险分"的模型,
完全兼容 risk/ml_risk.py 的调用约定:
    proba = model.predict_proba(features)[0]
    risk_score = float(proba[-1])

设计动机
--------
原 ml_risk.py 用 predict_proba(features)[0][-1] 作为连续风险分,
对三分类(低/中/高风险)而言,"最后一类"= P(高风险)。
但 KNN 的 P(高风险) 只反映"近邻中高风险样本的密度":
- 一个纯中风险样本, 其 k 近邻里通常没有高风险样本 -> P(高风险)=0
- ml_risk._score_to_level(0) = 低风险 -> 中风险学生被漏判为低风险
- 在心理危机场景下, 漏判中风险学生可能延误干预

解决: 用"有序期望"作为连续风险分
    score = (0 * P(低) + 1 * P(中) + 2 * P(高)) / 2   ∈ [0, 1]
- 纯低风险 -> 0.0  (低风险)
- 纯中风险 -> 0.5  (中风险, 会触发 hybrid_risk 的 LLM 二次分析)
- 纯高风险 -> 1.0  (高风险, 直接触发转人工)
- 边界样本 -> 平滑过渡

predict_proba 返回 [1-score, score] 两列(和为1), 最后一列即连续风险分,
ml_risk.py 取 proba[-1] 即可得到语义正确的连续风险分。

为何放在独立模块
----------------
train_knn.py 训练后 pickle 序列化本类实例。ml_risk.py 在运行 main.py 时
反序列化, pickle 需按 "模块名.类名" 找回类。本模块位于项目根目录,
运行 main.py 时项目根在 sys.path 中, 因此 import risk_model_wrapper 可成功,
无需修改 ml_risk.py 任何代码。
"""

import numpy as np

# 风险等级 -> 有序数值(低=0, 中=1, 高=2)
_LEVEL_ORD = {"低风险": 0, "中风险": 1, "高风险": 2}

# 与 config.RISK_THRESHOLD 对齐的阈值(连续风险分 -> 等级)
_THRESH_HIGH = 0.7
_THRESH_MEDIUM = 0.4


class KNNRiskModel:
    """
    KNN 风险评估模型(连续风险分版)

    属性:
        knn_             : 底层 KNeighborsClassifier
        classes_         : 风险等级数组 ['低风险','中风险','高风险'](透明展示用)
        n_features_in_   : 特征数(=6), 供 ml_risk.py 维度校验
        n_samples_fit_   : 训练样本数
    """

    def __init__(self, knn, classes=None):
        self.knn_ = knn
        # 真实三分类标签顺序(优先用底层 knn.classes_)
        if classes is not None:
            self.classes_ = np.asarray(list(classes))
        else:
            self.classes_ = np.asarray(list(knn.classes_))
        self.n_features_in_ = getattr(knn, "n_features_in_", None)
        self.n_samples_fit_ = getattr(knn, "n_samples_fit_", None)

    # ---------- 核心: 连续风险分 ----------
    def _risk_score(self, X):
        """
        计算连续风险分(有序期望, 归一化到 [0,1])

        score = (0*P低 + 1*P中 + 2*P高) / 2
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        proba = self.knn_.predict_proba(X)  # (n, n_classes), 顺序 = knn_.classes_
        # 按底层 knn.classes_ 顺序取有序值
        ord_vals = np.array([_LEVEL_ORD[c] for c in self.knn_.classes_], dtype=float)
        expectation = proba.dot(ord_vals)  # (n,) 0..2
        max_ord = float(ord_vals.max()) if ord_vals.size else 2.0
        return expectation / max(max_ord, 1.0)  # 归一化到 [0,1]

    # ---------- ml_risk.py 兼容接口 ----------
    def predict_proba(self, X):
        """
        返回 (n, 2) 数组:
            列0 = 1 - risk_score
            列1 = risk_score  (连续风险分, ml_risk.py 取 proba[-1] 即此值)

        注: 此处与三分类 classes_ 列数不同(2 vs 3), 是有意为之:
        本模型的"概率"语义是"风险分分布", 而非原始三类概率。
        如需原始三类概率, 请用 predict_class_proba()。
        """
        score = self._risk_score(X)
        return np.column_stack([1.0 - score, score])

    def predict(self, X):
        """
        按连续风险分阈值返回风险等级(与 ml_risk._score_to_level 对齐):
            score >= 0.7 -> 高风险
            score >= 0.4 -> 中风险
            else         -> 低风险
        """
        score = self._risk_score(X)
        levels = np.where(
            score >= _THRESH_HIGH, "高风险",
            np.where(score >= _THRESH_MEDIUM, "中风险", "低风险"),
        )
        return levels

    # ---------- 透明访问底层 KNN(可选, 调试/分析用) ----------
    def predict_class(self, X):
        """底层 KNN 的三分类 argmax 预测(原始类别标签)"""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.knn_.predict(X)

    def predict_class_proba(self, X):
        """底层 KNN 的真实三类概率(顺序 = knn_.classes_)"""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.knn_.predict_proba(X)

    def score(self, X, y):
        """底层 KNN 的分类准确率"""
        return self.knn_.score(np.asarray(X, dtype=float), np.asarray(y))

    # ---------- pickle 支持 ----------
    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)
