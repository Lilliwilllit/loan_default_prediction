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
from sklearn.preprocessing import OrdinalEncoder
from lightgbm import LGBMClassifier
from sklearn.exceptions import NotFittedError

# =========================
# 1. 读取全量数据
# =========================
print("开始读取数据...")

train_df = pd.read_csv("train.csv", low_memory=False)
test_df = pd.read_csv("testA.csv", low_memory=False)

print("训练集形状：", train_df.shape)
print("测试集形状：", test_df.shape)
print("原始违约率：", train_df["isDefault"].mean())

# =========================
# 2. 工作年限映射
# =========================
employment_map = {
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

# =========================
# 3. 特征工程
# =========================
def add_features(df):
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
    df["employmentLength_num"] = df["employmentLength"].map(employment_map)

    # 衍生特征
    df["loan_income_ratio"] = df["loanAmnt"] / (df["annualIncome"] + 1)
    df["installment_income_ratio"] = df["installment"] / (df["annualIncome"] + 1)
    df["fico_range"] = df["ficoRangeHigh"] - df["ficoRangeLow"]

    # 删除原始时间字段和字符型工作年限字段
    df = df.drop(columns=["issueDate", "earliesCreditLine", "employmentLength"], errors="ignore")

    return df

print("\n开始进行特征工程...")
train_df = add_features(train_df)
test_df = add_features(test_df)
print("特征工程完成。")

# =========================
# 4. 划分特征和标签
# =========================
X = train_df.drop(columns=["id", "isDefault"], errors="ignore")
y = train_df["isDefault"]
X_test = test_df.drop(columns=["id"], errors="ignore")

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

print("类别变量数：", len(cat_cols))
print("数值变量数：", len(num_cols))
print("总特征数：", X.shape[1])

# =========================
# 5. 缺失值处理
# =========================
print("\n开始处理缺失值...")

for c in num_cols:
    median_val = X[c].median()
    X[c] = X[c].fillna(median_val)
    X_test[c] = X_test[c].fillna(median_val)

for c in cat_cols:
    mode_val = X[c].mode(dropna=True)
    fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "Missing"
    X[c] = X[c].fillna(fill_val)
    X_test[c] = X_test[c].fillna(fill_val)

print("缺失值处理完成。")

# =========================
# 6. 类别编码
# =========================
print("\n开始进行类别编码...")

encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

if cat_cols:
    X[cat_cols] = encoder.fit_transform(X[cat_cols])
    X_test[cat_cols] = encoder.transform(X_test[cat_cols])

X = X.fillna(0)
X_test = X_test.fillna(0)

print("类别编码完成。")

# =========================
# 7. 划分训练集和验证集
# =========================
print("\n开始划分训练集和验证集...")

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("训练集形状：", X_train.shape)
print("验证集形状：", X_valid.shape)

# =========================
# 8. 训练全量 LightGBM
# =========================
model = LGBMClassifier(
    n_estimators=100,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary",
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

print("\n开始训练全量 80 万 LightGBM 模型...")

try:
    model.fit(X_train, y_train)
    print("模型训练完成。")
except Exception as e:
    print("模型训练阶段报错：", repr(e))
    raise

# =========================
# 9. 验证集评估
# =========================
print("\n开始验证模型...")

try:
    valid_pred_prob = model.predict_proba(X_valid)[:, 1]
except NotFittedError:
    print("模型未成功拟合，无法进行预测。请检查上面的训练报错。")
    raise

valid_pred_label = (valid_pred_prob >= 0.5).astype(int)

auc = roc_auc_score(y_valid, valid_pred_prob)
print("全量LightGBM验证集 AUC：", auc)

print("\n分类报告：")
print(classification_report(y_valid, valid_pred_label))

# =========================
# 10. 特征重要性
# =========================
importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop 20 特征重要性：")
print(importance_df.head(20))

# =========================
# 11. 阈值调整
# =========================
print("\n不同阈值下的分类效果：")

threshold_results = []

for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:
    pred_label = (valid_pred_prob >= threshold).astype(int)

    precision = precision_score(y_valid, pred_label)
    recall = recall_score(y_valid, pred_label)
    f1 = f1_score(y_valid, pred_label)

    tn, fp, fn, tp = confusion_matrix(y_valid, pred_label).ravel()

    threshold_results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    })

threshold_df = pd.DataFrame(threshold_results)
print(threshold_df)

# =========================
# 12. 导出结果文件
# =========================
print("\n开始导出结果文件...")

submission = pd.DataFrame({
    "id": test_df["id"],
    "isDefault": model.predict_proba(X_test)[:, 1]
})

submission.to_csv("submission_lgb_full_800k.csv", index=False, encoding="utf-8-sig")
importance_df.head(20).to_csv("feature_importance_full_800k_top20.csv", index=False, encoding="utf-8-sig")
threshold_df.to_csv("threshold_compare_full_800k.csv", index=False, encoding="utf-8-sig")

summary_df = pd.DataFrame({
    "metric": ["AUC"],
    "value": [auc]
})
summary_df.to_csv("full_800k_auc_summary.csv", index=False, encoding="utf-8-sig")

print("已导出：submission_lgb_full_800k.csv")
print("已导出：feature_importance_full_800k_top20.csv")
print("已导出：threshold_compare_full_800k.csv")
print("已导出：full_800k_auc_summary.csv")

print("\n全部流程完成。")