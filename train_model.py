import pandas as pd
import numpy as np
import joblib
from pathlib import Path

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# ==========================================================
# Path
# ==========================================================

TRAIN_DATA = "data/merged/train_data.csv"

MODEL_PATH = "models/xgb_model.pkl"

OUTPUT_DIR = Path("output")

OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================================
# Feature Columns
# ==========================================================

FEATURES = [

    "ma5",

    "ma20",

    "ma60",

    "ma_trend",

    "green_streak",

    "volume_ratio",

    "ATR",

    "volatility"

]

# ==========================================================
# Read Data
# ==========================================================

print("=" * 60)
print("📂 Loading Training Data")
print("=" * 60)

df = pd.read_csv(TRAIN_DATA)

df["date"] = pd.to_datetime(df["date"])

print("Rows :", len(df))

# ==========================================================
# Remove Missing
# ==========================================================

df = df.dropna(

    subset=FEATURES + ["label"]

).copy()

print("Clean Rows :", len(df))

print()

print("Label Ratio :")

print(df["label"].value_counts())

print()

print(

    "Positive Ratio :",

    f"{df['label'].mean():.2%}"

)
# ==========================================================
# Time Split
# ==========================================================

print()

print("=" * 60)
print("📅 Train / Test Split")
print("=" * 60)

# 使用最後約六個月資料作為測試集
split_date = pd.Timestamp("2026-01-01")

train_df = df[
    df["date"] < split_date
].copy()

test_df = df[
    df["date"] >= split_date
].copy()

print("Split Date :", split_date.date())

print()

print(
    "Train Rows :",
    len(train_df)
)

print(
    "Test Rows  :",
    len(test_df)
)

print()

print(
    "Train Period :",
    train_df["date"].min().date(),
    "~",
    train_df["date"].max().date()
)

print(
    "Test Period  :",
    test_df["date"].min().date(),
    "~",
    test_df["date"].max().date()
)

print()

print(
    "Train Positive :",
    f"{train_df['label'].mean():.2%}"
)

print(
    "Test Positive  :",
    f"{test_df['label'].mean():.2%}"
)

# ==========================================================
# X / y
# ==========================================================

X_train = train_df[FEATURES]

y_train = train_df["label"]

X_test = test_df[FEATURES]

y_test = test_df["label"]

print()

print("=" * 60)
print("📊 Dataset Shape")
print("=" * 60)

print("X_train :", X_train.shape)

print("y_train :", y_train.shape)

print("X_test  :", X_test.shape)

print("y_test  :", y_test.shape)
# ==========================================================
# Train XGBoost
# ==========================================================

print()

print("=" * 60)
print("🤖 Train XGBoost")
print("=" * 60)

# ----------------------------
# 自動計算 Label 權重
# ----------------------------

positive = y_train.sum()

negative = len(y_train) - positive

scale_pos_weight = negative / positive

print("Positive :", positive)

print("Negative :", negative)

print("scale_pos_weight :", round(scale_pos_weight, 3))

# ==========================================================
# 建立模型
# ==========================================================

model = XGBClassifier(

    objective="binary:logistic",

    eval_metric="logloss",

    random_state=42,

    n_estimators=500,

    learning_rate=0.03,

    max_depth=5,

    min_child_weight=5,

    subsample=0.8,

    colsample_bytree=0.8,

    gamma=0.2,

    reg_alpha=0,

    reg_lambda=1,

    scale_pos_weight=scale_pos_weight,

    n_jobs=-1

)

print()

print("Training...")

model.fit(

    X_train,

    y_train

)

print()

print("✅ Model Training Finished")

# ==========================================================
# Predict Probability
# ==========================================================

print()

print("=" * 60)
print("📈 Predict")
print("=" * 60)

pred_prob = model.predict_proba(

    X_test

)[:, 1]

pred = (

    pred_prob >= 0.5

).astype(int)

print("Prediction Finished.")
# ==========================================================
# Model Evaluation
# ==========================================================

print()

print("=" * 60)
print("📊 Model Evaluation")
print("=" * 60)

accuracy = accuracy_score(

    y_test,

    pred

)

precision = precision_score(

    y_test,

    pred,

    zero_division=0

)

recall = recall_score(

    y_test,

    pred,

    zero_division=0

)

f1 = f1_score(

    y_test,

    pred,

    zero_division=0

)

roc_auc = roc_auc_score(

    y_test,

    pred_prob

)

print(f"Accuracy  : {accuracy:.4f}")

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1 Score  : {f1:.4f}")

print(f"ROC AUC   : {roc_auc:.4f}")

print()

print("=" * 60)

print("Classification Report")

print("=" * 60)

print(

    classification_report(

        y_test,

        pred,

        digits=4,

        zero_division=0

    )

)

# ==========================================================
# Prediction Statistics
# ==========================================================

print()

print("=" * 60)
print("📈 Prediction Statistics")
print("=" * 60)

prediction_df = pd.DataFrame({

    "AI_score": pred_prob,

    "Prediction": pred,

    "Actual": y_test.values

})

print(prediction_df.head(10))

print()

print(prediction_df["AI_score"].describe())

print()

print(

    "Prediction Positive Ratio :",

    f"{prediction_df['Prediction'].mean():.2%}"

)

print(

    "Actual Positive Ratio     :",

    f"{prediction_df['Actual'].mean():.2%}"

)
# ==========================================================
# Feature Importance
# ==========================================================

print()

print("=" * 60)
print("📊 Feature Importance")
print("=" * 60)

importance = pd.DataFrame({

    "feature": FEATURES,

    "importance": model.feature_importances_

})

importance = importance.sort_values(

    "importance",

    ascending=False

).reset_index(

    drop=True

)

print(importance)

# ==========================================================
# Save Feature Importance
# ==========================================================

importance_path = OUTPUT_DIR / "feature_importance.csv"

importance.to_csv(

    importance_path,

    index=False,

    encoding="utf-8-sig"

)

print()

print("Saved :", importance_path)

# ==========================================================
# Save Prediction Result
# ==========================================================

prediction_df = test_df.copy()

prediction_df["AI_score"] = pred_prob

prediction_df["prediction"] = pred

prediction_path = OUTPUT_DIR / "prediction.csv"

prediction_df.to_csv(

    prediction_path,

    index=False,

    encoding="utf-8-sig"

)

print()

print("Saved :", prediction_path)

# ==========================================================
# Top Feature
# ==========================================================

print()

print("=" * 60)
print("🏆 Top Features")
print("=" * 60)

for i, row in importance.iterrows():

    print(

        f"{i+1:02d}. "

        f"{row['feature']:<20}"

        f"{row['importance']:.5f}"

    )
# ==========================================================
# Save Model
# ==========================================================

print()

print("=" * 60)
print("💾 Save Model")
print("=" * 60)

model_path = Path("models") / "xgb_model.pkl"

model_path.parent.mkdir(

    exist_ok=True

)

joblib.dump(

    model,

    model_path

)

print("Model Saved :", model_path)

# ==========================================================
# Training Summary
# ==========================================================

summary = pd.DataFrame([{

    "Train Rows": len(train_df),

    "Test Rows": len(test_df),

    "Train Positive Ratio": train_df["label"].mean(),

    "Test Positive Ratio": test_df["label"].mean(),

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "F1 Score": f1,

    "ROC AUC": roc_auc

}])

summary_path = OUTPUT_DIR / "training_summary.csv"

summary.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"

)

print()

print("Training Summary Saved :")

print(summary_path)

# ==========================================================
# Final Result
# ==========================================================

print()

print("=" * 60)
print("🏁 FINAL RESULT")
print("=" * 60)

print(summary.T)

print()

print("=" * 60)
print("Output Files")
print("=" * 60)

print("Model               :", model_path)

print("Prediction          :", prediction_path)

print("Feature Importance  :", importance_path)

print("Training Summary    :", summary_path)

print()

print("=" * 60)
print("🎉 train_model.py Finished")
print("=" * 60)