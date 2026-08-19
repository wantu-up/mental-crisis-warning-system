"""
KNN 风险评估模型训练脚本
========================
读取 data/training_data.csv, 用 scikit-learn 的 KNeighborsClassifier 训练
心理危机风险评估分类模型。

特征: self_harm_score, anxiety_score, depression_score,
      stress_score, sleep_score, social_score
标签: risk_level (低风险 / 中风险 / 高风险)

模型保存到 knn_model.pkl (pickle 序列化),
供 risk/ml_risk.py 的 MLRiskModel 加载使用。

兼容说明:
- 训练得到 KNeighborsClassifier, 再用 risk_model_wrapper.KNNRiskModel 包装后序列化。
- ml_risk.py 调用 model.predict_proba(features)[0][-1] 取连续风险分;
  KNNRiskModel 把"最后一列"实现为有序期望分 (0·P低 + 1·P中 + 2·P高)/2,
  使纯中风险样本得到 0.5(中风险) 而非 0.0(低风险), 避免漏判中风险学生。
- 包装器位于独立模块 risk_model_wrapper, 反序列化时按模块路径自动 import,
  无需修改 ml_risk.py 任何代码。
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from risk_model_wrapper import KNNRiskModel

# ==================== 全局配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "training_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "knn_model.pkl")

# 训练用特征(与 ml_risk.py 的 feature_keys 完全一致)
FEATURE_COLUMNS = [
    "self_harm_score",
    "anxiety_score",
    "depression_score",
    "stress_score",
    "sleep_score",
    "social_score",
]
LABEL_COLUMN = "risk_level"

# KNN 超参数
N_NEIGHBORS = 7
WEIGHTS = "distance"   # 距离加权,缓解类别不平衡影响
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data():
    """读取训练数据 CSV"""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"训练数据文件不存在: {CSV_PATH}\n"
            f"请先运行 python gen_data.py 生成训练数据。"
        )

    df = pd.read_csv(CSV_PATH)
    print(f"已加载训练数据: {CSV_PATH}")
    print(f"  样本数: {len(df)} 条")
    print(f"  列名:   {list(df.columns)}")

    # 校验必要列是否存在
    missing = [c for c in FEATURE_COLUMNS + [LABEL_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"训练数据缺少必要列: {missing}")

    return df


def train_and_evaluate(df: pd.DataFrame):
    """训练 KNN 模型并评估"""
    X = df[FEATURE_COLUMNS].values.astype(np.float64)
    y = df[LABEL_COLUMN].values

    print(f"\n特征矩阵 X shape: {X.shape}")
    print(f"标签向量 y shape: {y.shape}")
    print(f"标签类别分布: {dict(pd.Series(y).value_counts())}")

    # 划分训练集/测试集(分层抽样,保持类别比例)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")

    # 训练 KNN
    # 特征均为 0-10 同尺度, KNN 基于距离, 无需额外标准化
    model = KNeighborsClassifier(
        n_neighbors=N_NEIGHBORS,
        weights=WEIGHTS,
        algorithm="auto",
        p=2,  # 欧氏距离
    )
    model.fit(X_train, y_train)

    # 评估
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print("KNN 模型训练完成")
    print("=" * 60)
    print(f"\n模型参数: n_neighbors={N_NEIGHBORS}, weights='{WEIGHTS}', p=2(欧氏距离)")
    print(f"特征数(n_features_in_): {model.n_features_in_}")
    print(f"类别(classes_): {list(model.classes_)}")
    print(f"训练样本数: {model.n_samples_fit_}")

    print(f"\n[测试集准确率] {acc * 100:.2f}%")

    print("\n[分类报告 classification_report]")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("[混淆矩阵 confusion_matrix]")
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    cm_df = pd.DataFrame(cm, index=[f"真实_{c}" for c in model.classes_],
                         columns=[f"预测_{c}" for c in model.classes_])
    print(cm_df.to_string())

    # 训练集准确率(参考,判断是否过拟合)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    print(f"\n[训练集准确率(参考)] {train_acc * 100:.2f}%")

    return model, acc


def save_model(knn_model):
    """
    用 pickle 保存模型。

    将训练好的 KNeighborsClassifier 用 KNNRiskModel 包装后序列化,
    使 ml_risk.py 通过 predict_proba[-1] 得到语义正确的连续风险分。
    """
    wrapped = KNNRiskModel(knn_model)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(wrapped, f)
    size_kb = os.path.getsize(MODEL_PATH) / 1024
    print(f"\n模型已保存(包装为 KNNRiskModel): {MODEL_PATH} ({size_kb:.1f} KB)")


def verify_model():
    """加载并验证保存的模型,确保可用且与 ml_risk.py 兼容"""
    with open(MODEL_PATH, "rb") as f:
        m = pickle.load(f)

    print("\n" + "=" * 60)
    print("模型验证")
    print("=" * 60)
    print(f"  类型: {type(m).__name__}")
    print(f"  n_features_in_: {m.n_features_in_}")
    print(f"  classes_: {list(m.classes_)}")
    print(f"  has predict_proba: {hasattr(m, 'predict_proba')}")

    # 模拟三条样本预测: 低/中/高风险典型画像
    samples = np.array([
        [1, 2, 2, 3, 3, 2],   # 低风险画像
        [3, 6, 6, 6, 5, 5],   # 中风险画像
        [8, 8, 9, 7, 7, 8],   # 高风险画像
    ])
    # 包装器的 predict_proba 返回 [1-score, score], 最后一列=连续风险分
    probas = m.predict_proba(samples)
    risk_scores = [float(p[-1]) for p in probas]
    preds = m.predict(samples)
    print("\n  典型画像预测验证(连续风险分 = 有序期望):")
    labels = ["低风险画像", "中风险画像", "高风险画像"]
    for i in range(len(samples)):
        print(f"    {labels[i]} {list(samples[i])}")
        print(f"      -> 连续风险分={risk_scores[i]:.3f}, 等级={preds[i]}")
    print("\n  说明: ml_risk.py 取 predict_proba[-1] 即上述'连续风险分';")
    print("        纯中风险画像得 0.5(中风险), 避免被漏判为低风险。")
    print("=" * 60 + "\n")


def main():
    df = load_data()
    knn_model, acc = train_and_evaluate(df)
    save_model(knn_model)
    verify_model()
    print(f"完成! 模型(底层 KNN)分类准确率: {acc * 100:.2f}%, 已保存到 {MODEL_PATH}")
    print("提示: 可运行 python main.py 启动服务,risk/ml_risk.py 会自动加载该模型。")


if __name__ == "__main__":
    main()
