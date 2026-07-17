import pandas as pd
import joblib
from pathlib import Path

from backend.strategy.features import add_features


# ==========================================
# 路徑設定
# ==========================================

DATA_PATH = Path(
    "data/merged/stock_data.csv"
)

MODEL_PATH = Path(
    "models/xgb_model.pkl"
)


# ==========================================
# 模型使用特徵
# ==========================================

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


# ==========================================
# 載入資料
# ==========================================

print("📂 讀取股票資料")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    [
        "stock",
        "date"
    ]
)


print(
    "股票數：",
    df["stock"].nunique()
)

print(
    "資料筆數：",
    len(df)
)


# ==========================================
# 建立技術指標
# ==========================================

print("\n🔧 建立 Features")

df = add_features(df)


# 移除尚未形成均線的資料
df = df.dropna(
    subset=FEATURES
)


# ==========================================
# 取每檔股票最新一天
# ==========================================

latest_data = (
    df
    .groupby("stock")
    .tail(1)
    .copy()
)


print(
    "\n今日股票數：",
    len(latest_data)
)


# ==========================================
# 載入 AI 模型
# ==========================================

print("\n🤖 載入模型")

model = joblib.load(
    MODEL_PATH
)


# ==========================================
# AI 預測
# ==========================================

latest_data["AI_score"] = (
    model.predict_proba(
        latest_data[FEATURES]
    )[:, 1]
)


# ==========================================
# 排名
# ==========================================

result = (
    latest_data[
        [
            "date",
            "stock",
            "close",
            "AI_score"
        ]
    ]
    .sort_values(
        "AI_score",
        ascending=False
    )
)


# ==========================================
# 顯示 TOP 20
# ==========================================

print("\n==============================")
print("🔥 AI 今日推薦 TOP 20")
print("==============================")

print(
    result.head(20)
)


# ==========================================
# 儲存結果
# ==========================================

output = (
    "data/merged/today_pick.csv"
)

result.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)


print("\n✅ 結果已儲存")
print(
    "位置：",
    output
)