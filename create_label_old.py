import pandas as pd

from feature_engine import create_features


# ======================
# 讀取資料
# ======================

print("📂 讀取股票資料")

df = pd.read_csv(
    "data/merged/stock_data.csv"
)

df["date"] = pd.to_datetime(
    df["date"]
)

print(
    "原始資料筆數：",
    len(df)
)


# ======================
# 建立 Features
# ======================

print("🔧 建立 Features")

df = create_features(df)

print("Feature 完成")

print(
    "目前欄位："
)

print(
    list(df.columns)
)


# ======================
# 清理異常價格
# ======================

df = df[
    (df["close"] > 0)
    &
    (df["open"] > 0)
    &
    (df["high"] > 0)
    &
    (df["low"] > 0)
]


print(
    "移除價格異常後：",
    len(df)
)


# ======================
# 建立未來報酬 Label
# ======================

print("🏷️ 建立 Label")


# 5 天後價格
df["future_close"] = (
    df.groupby("stock")["close"]
    .shift(-5)
)


# 未來 5 日報酬
df["future_return"] = (
    df["future_close"]
    /
    df["close"]
    - 1
)


# Label:
# 五天內漲超過 5%
df["label"] = (
    df["future_return"] >= 0.05
).astype(int)


# ======================
# 移除無法計算資料
# ======================

df = df.dropna(
    subset=[
        "ma5",
        "ma20",
        "ma60",
        "ma_trend",
        "green_streak",
        "volume_ratio",
        "ATR",
        "volatility",
        "future_close",
        "future_return"
    ]
)


# ======================
# 儲存
# ======================

output_path = (
    "data/merged/train_data.csv"
)


df.to_csv(
    output_path,
    index=False
)


# ======================
# 統計
# ======================

success = (
    df["label"].sum()
)


print("\n===================")

print(
    "✅ Label 建立完成"
)

print(
    "==================="
)


print(
    "資料筆數：",
    len(df)
)


print(
    "成功交易數：",
    success
)


print(
    "成功比例：",
    round(
        success / len(df) * 100,
        2
    ),
    "%"
)


print(
    "輸出位置：",
    output_path
)