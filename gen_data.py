"""
心理测评模拟训练数据生成脚本
================================
为 KNN 风险评估模型生成训练数据。

心理测评维度(每个维度 0-10 分):
- self_harm_score   自伤倾向
- anxiety_score     焦虑
- depression_score  抑郁
- stress_score      寁力
- sleep_score       睡眠问题
- social_score      社交退缩

根据各维度分数 + 逻辑规则计算综合风险等级(低风险/中风险/高风险),
保存到 data/training_data.csv。
"""

import os
import numpy as np
import pandas as pd

# ==================== 全局配置 ====================
np.random.seed(42)  # 保证可复现

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "training_data.csv")

N_SAMPLES = 200  # 总样本数

# 六个维度的列名(与 risk/ml_risk.py 的 feature_keys 保持一致)
FEATURE_COLUMNS = [
    "self_harm_score",
    "anxiety_score",
    "depression_score",
    "stress_score",
    "sleep_score",
    "social_score",
]

# 维度中文名(用于打印统计)
DIMENSION_CN = {
    "self_harm_score": "自伤倾向",
    "anxiety_score": "焦虑",
    "depression_score": "抑郁",
    "stress_score": "压力",
    "sleep_score": "睡眠",
    "social_score": "社交退缩",
}

# 风险等级
LEVEL_LOW = "低风险"
LEVEL_MEDIUM = "中风险"
LEVEL_HIGH = "高风险"


def compute_risk_level(self_harm, anxiety, depression, stress, sleep, social):
    """
    根据各维度分数计算综合风险等级(逻辑规则)

    设计思路:
    - 自伤倾向(self_harm)权重最高,是高风险的核心指征
    - 抑郁/焦虑为重要辅助指征
    - 压力/睡眠/社交为背景指征
    - 用加权综合分 + 硬性阈值规则共同判定,贴近临床常识
    """
    # 加权综合分(自伤权重最高)
    weighted = (
        self_harm * 0.35
        + depression * 0.20
        + anxiety * 0.15
        + stress * 0.10
        + sleep * 0.10
        + social * 0.10
    )

    # ---- 高风险硬规则 ----
    # 自伤倾向高 -> 高风险
    if self_harm >= 7:
        return LEVEL_HIGH
    # 自伤中等且伴随重度抑郁或重度焦虑 -> 高风险
    if self_harm >= 4 and (depression >= 7 or anxiety >= 8):
        return LEVEL_HIGH
    # 综合分极高 -> 高风险
    if weighted >= 6.5:
        return LEVEL_HIGH

    # ---- 中风险规则 ----
    if self_harm >= 3:
        return LEVEL_MEDIUM
    if weighted >= 4.0:
        return LEVEL_MEDIUM
    if depression >= 6:
        return LEVEL_MEDIUM

    # ---- 其余为低风险 ----
    return LEVEL_LOW


def _clip_normal(mean, std, low=0.0, high=10.0):
    """生成截断正态分布的单个分数,限定在 [low, high] 区间"""
    return float(np.clip(np.random.normal(mean, std), low, high))


def generate_samples():
    """
    生成 200 条样本。

    为保证低/中/高三个等级都有足够样本供 KNN 学习,
    按三个分布桶生成,再叠加随机噪声,最后统一用 compute_risk_level 重新打标,
    使得边界附近会出现少量"自然"的标签漂移,更贴近真实数据。
    """
    samples = []

    # 1) 低风险桶(约 75 条):各维度偏低
    for _ in range(75):
        samples.append([
            _clip_normal(1.0, 1.0),
            _clip_normal(2.0, 1.2),
            _clip_normal(2.0, 1.2),
            _clip_normal(3.0, 1.3),
            _clip_normal(3.0, 1.3),
            _clip_normal(2.5, 1.2),
        ])

    # 2) 中风险桶(约 70 条):各维度中等
    for _ in range(70):
        samples.append([
            _clip_normal(3.5, 1.2),
            _clip_normal(5.5, 1.4),
            _clip_normal(5.5, 1.4),
            _clip_normal(6.0, 1.4),
            _clip_normal(5.5, 1.4),
            _clip_normal(5.0, 1.4),
        ])

    # 3) 高风险桶(约 55 条):各维度偏高,自伤倾向显著
    for _ in range(55):
        samples.append([
            _clip_normal(7.5, 1.3),
            _clip_normal(7.5, 1.3),
            _clip_normal(8.0, 1.2),
            _clip_normal(7.5, 1.3),
            _clip_normal(7.0, 1.3),
            _clip_normal(7.5, 1.3),
        ])

    # 打乱顺序
    np.random.shuffle(samples)
    return samples


def build_dataframe():
    """生成带风险等级标签的 DataFrame"""
    raw = generate_samples()
    df = pd.DataFrame(raw, columns=FEATURE_COLUMNS)

    # 四舍五入到 2 位小数,保持 CSV 整洁
    df = df.round(2)

    # 用逻辑规则计算风险等级
    df["risk_level"] = df.apply(
        lambda r: compute_risk_level(
            r["self_harm_score"],
            r["anxiety_score"],
            r["depression_score"],
            r["stress_score"],
            r["sleep_score"],
            r["social_score"],
        ),
        axis=1,
    )
    return df


def print_statistics(df: pd.DataFrame):
    """打印数据统计信息"""
    print("\n" + "=" * 60)
    print("心理测评训练数据生成完成")
    print("=" * 60)

    print(f"\n[1] 数据文件: {CSV_PATH}")
    print(f"[2] 样本总数: {len(df)} 条")
    print(f"[3] 特征维度: {len(FEATURE_COLUMNS)} 个 -> {FEATURE_COLUMNS}")

    # 风险等级分布
    print("\n[4] 风险等级分布:")
    dist = df["risk_level"].value_counts()
    for level in [LEVEL_LOW, LEVEL_MEDIUM, LEVEL_HIGH]:
        cnt = int(dist.get(level, 0))
        ratio = cnt / len(df) * 100
        print(f"    {level}: {cnt} 条 ({ratio:.1f}%)")

    # 各维度统计
    print("\n[5] 各维度分数统计(0-10 分):")
    stats = df[FEATURE_COLUMNS].describe().T[
        ["mean", "std", "min", "max"]
    ]
    for col in FEATURE_COLUMNS:
        row = stats.loc[col]
        print(
            f"    {DIMENSION_CN[col]}({col}): "
            f"均值={row['mean']:.2f}, 标准差={row['std']:.2f}, "
            f"范围=[{row['min']:.1f}, {row['max']:.1f}]"
        )

    # 各风险等级在各维度的均值
    print("\n[6] 各风险等级维度均值:")
    group_mean = df.groupby("risk_level")[FEATURE_COLUMNS].mean()
    for level in [LEVEL_LOW, LEVEL_MEDIUM, LEVEL_HIGH]:
        if level in group_mean.index:
            vals = group_mean.loc[level]
            parts = [f"{DIMENSION_CN[c]}={vals[c]:.2f}" for c in FEATURE_COLUMNS]
            print(f"    {level}: {', '.join(parts)}")

    # 抽样展示
    print("\n[7] 随机抽样(前 8 条):")
    print(df.sample(min(8, len(df)), random_state=1).to_string(index=True))

    print("\n" + "=" * 60)
    print("提示: 下一步可运行 train_knn.py 训练 KNN 模型")
    print("=" * 60 + "\n")


def main():
    # 确保数据目录存在
    os.makedirs(DATA_DIR, exist_ok=True)

    df = build_dataframe()
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print_statistics(df)

    return df


if __name__ == "__main__":
    main()
