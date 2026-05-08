# -*- coding: utf-8 -*-
"""
main.py
用途：
1. 基于 10 万条抽样数据进行贷款违约预测模型比较
2. 模型：逻辑回归、随机森林、LightGBM
3. 输出：
   - submission_lgb_baseline.csv
   - feature_importance_top20.csv
   - threshold_compare_results.csv
   - model_compare_results.csv
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier


# =========================
# 0. 参数设置
# =========================
TRAIN_FILE = "train.csv"
TEST_FILE = "testA.csv"

USE_SAMPLE = True
SAMPLE_SIZE = 100000
RANDOM_STATE = 42
TEST_SIZE = 0.2

THRESHOLDS = [0.5, 0.4, 0.3, 0.2, 0.1]

# 输出文件名
OUTPUT_SUBMISSION = "submission_lgb_baseline.csv"
OUTPUT_IMPORTANCE = "feature_importance_top20.csv"
OUTPUT_THRESHOLD = "threshold_compare_results.csv"
OUTPUT_MODEL_COMPARE = "model_compare_results.csv"


# =========================
# 1. 读取数据
# =========================
def load_data(train_path: str, test_path: str):
    print("开始读取数据...")
    train_df = pd.read_csv(train_path, low_memory=False)
    test_df = pd.read_csv(test_path, low_memory=False)

    print("训练集形状：", train_df.shape)
    print("测试集形状：", test_df.shape)
    print("原始违约率：", train_df["isDefault"].mean())

    return train_df, test_df


# =========================
# 2. 特征工程
# =========================
EMPLOYMENT_MAP = {
    "10+ years": 10,
    "< 1 year": 0,
    "1 year": 1,
    "2 years": 2,
    "3 years": 3,
    "4 years": 4,
    "5 years": 5,
    "6 years": 6,
    "7 years": 7,
    "8 years": 8,
    "9 years": 9
}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 日期字段处理
    df["issueDate"] = pd.to_datetime(df["issueDate"], errors="coerce")
    df["earliesCreditLine"] = pd.to_datetime(
        df["earliesCreditLine"],
        format="%b-%Y",
        errors="coerce"
    )

    # 时间特征
    df["issue_year"] = df["issueDate"].dt.year
    df["issue_month"] = df["issueDate"].dt.month
    df["credit_year"] = df["earliesCreditLine"].dt.year
    df["credit_month"] = df["earliesCreditLine"].dt.month
    df["credit_hist_days"] = (df["issueDate"] - df["earliesCreditLine"]).dt.days

    # 工作年限数值化
    df["employmentLength_num"] = df["employmentLength"].map(EMPLOYMENT_MAP)

    # 衍生特征
    df["loan_income_ratio"] = df["loanAmnt"] / (df["annualIncome"] + 1)
    df["installment_income_ratio"] = df["installment"] / (df["annualIncome"] + 1)
    df["fico_range"] = df["ficoRangeHigh"] - df["ficoRangeLow"]

    # 删除原始时间字段和字符型工作年限字段
    df = df.drop(columns=["issueDate", "earliesCreditLine", "employmentLength"], errors="ignore")

    return df


# =========================
# 3. 缺失值处理 + 编码
# =========================
def preprocess_data(train_df: pd.DataFrame, test_df: pd.DataFrame):
    # 划分特征和标签
    X = train_df.drop(columns=["id", "isDefault"], errors="ignore")
    y = train_df["isDefault"]
    X_test = test_df.drop(columns=["id"], errors="ignore")

    # 区分类别列和数值列
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    print("类别变量数：", len(cat_cols))
    print("数值变量数：", len(num_cols))
    print("总特征数：", X.shape[1])

    # 数值型缺失值：中位数填补
    for col in num_cols:
        median_val = X[col].median()
        X[col] = X[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

    # 类别型缺失值：众数填补
    for col in cat_cols:
        mode_val = X[col].mode(dropna=True)
        fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "Missing"
        X[col] = X[col].fillna(fill_val)
        X_test[col] = X_test[col].fillna(fill_val)

    # 类别编码
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        X[cat_cols] = encoder.fit_transform(X[cat_cols])
        X_test[cat_cols] = encoder.transform(X_test[cat_cols])

    X = X.fillna(0)
    X_test = X_test.fillna(0)

    return X, y, X_test


# =========================
# 4. 阈值分析
# =========================
def threshold_analysis(y_true, pred_prob, thresholds):
    threshold_results = []

    print("\n不同阈值下的分类效果：")
    for threshold in thresholds:
        pred_label = (pred_prob >= threshold).astype(int)

        precision = precision_score(y_true, pred_label, zero_division=0)
        recall = recall_score(y_true, pred_label, zero_division=0)
        f1 = f1_score(y_true, pred_label, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, pred_label).ravel()

        result = {
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        }
        threshold_results.append(result)

        print(f"\n阈值 = {threshold}")
        print(f"Precision: {precision:.6f}")
        print(f"Recall:    {recall:.6f}")
        print(f"F1-score:  {f1:.6f}")
        print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    threshold_df = pd.DataFrame(threshold_results)
    threshold_df.to_csv(OUTPUT_THRESHOLD, index=False, encoding="utf-8-sig")

    print(f"\n已导出：{OUTPUT_THRESHOLD}")
    print("\n阈值对比结果：")
    print(threshold_df)

    return threshold_df


# =========================
# 5. 主流程
# =========================
def main():
    # 读取数据
    train_df, test_df = load_data(TRAIN_FILE, TEST_FILE)

    # 抽样
    if USE_SAMPLE:
        print(f"\n开始随机抽样 {SAMPLE_SIZE} 条用于模型比较...")
        train_df = train_df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
        print("抽样后训练集形状：", train_df.shape)

    # 特征工程
    print("\n开始进行特征工程...")
    train_df = add_features(train_df)
    test_df = add_features(test_df)
    print("特征工程完成。")

    # 预处理
    print("\n开始进行缺失值处理和类别编码...")
    X, y, X_test = preprocess_data(train_df, test_df)
    print("预处理完成。")

    # 划分训练集和验证集
    print("\n开始划分训练集和验证集...")
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print("训练集形状：", X_train.shape)
    print("验证集形状：", X_valid.shape)

    # =========================
    # 5.1 LightGBM
    # =========================
    print("\n开始训练 LightGBM 模型...")
    lgb_model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    lgb_model.fit(X_train, y_train)

    lgb_pred_prob = lgb_model.predict_proba(X_valid)[:, 1]
    lgb_pred_label = (lgb_pred_prob >= 0.5).astype(int)
    lgb_auc = roc_auc_score(y_valid, lgb_pred_prob)

    print("\nLightGBM 验证集 AUC：", lgb_auc)
    print("\nLightGBM 分类报告：")
    print(classification_report(y_valid, lgb_pred_label))

    # 阈值分析
    threshold_analysis(y_valid, lgb_pred_prob, THRESHOLDS)

    # 特征重要性
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": lgb_model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\nTop 20 特征重要性：")
    print(importance_df.head(20))

    importance_df.head(20).to_csv(OUTPUT_IMPORTANCE, index=False, encoding="utf-8-sig")
    print(f"\n已导出：{OUTPUT_IMPORTANCE}")

    # 导出测试集预测结果
    submission = pd.DataFrame({
        "id": test_df["id"],
        "isDefault": lgb_model.predict_proba(X_test)[:, 1]
    })
    submission.to_csv(OUTPUT_SUBMISSION, index=False, encoding="utf-8-sig")
    print(f"已导出：{OUTPUT_SUBMISSION}")

    # =========================
    # 5.2 逻辑回归
    # =========================
    print("\n开始训练逻辑回归模型...")
    lr_model = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE
        ))
    ])

    lr_model.fit(X_train, y_train)
    lr_pred_prob = lr_model.predict_proba(X_valid)[:, 1]
    lr_pred_label = (lr_pred_prob >= 0.5).astype(int)
    lr_auc = roc_auc_score(y_valid, lr_pred_prob)

    print("\n逻辑回归 AUC：", lr_auc)
    print(classification_report(y_valid, lr_pred_label))

    # =========================
    # 5.3 随机森林
    # =========================
    print("\n开始训练随机森林模型...")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf_model.fit(X_train, y_train)
    rf_pred_prob = rf_model.predict_proba(X_valid)[:, 1]
    rf_pred_label = (rf_pred_prob >= 0.5).astype(int)
    rf_auc = roc_auc_score(y_valid, rf_pred_prob)

    print("\n随机森林 AUC：", rf_auc)
    print(classification_report(y_valid, rf_pred_label))

    # =========================
    # 5.4 模型结果汇总
    # =========================
    result_df = pd.DataFrame({
        "model": ["LogisticRegression", "RandomForest", "LightGBM"],
        "AUC": [lr_auc, rf_auc, lgb_auc]
    })

    print("\n模型对比结果：")
    print(result_df)

    result_df.to_csv(OUTPUT_MODEL_COMPARE, index=False, encoding="utf-8-sig")
    print(f"\n已导出：{OUTPUT_MODEL_COMPARE}")

    print("\n全部流程完成。")


if __name__ == "__main__":
    main()