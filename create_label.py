import pandas as pd
import numpy as np

from feature_engine import create_features

# ==========================================================
# Create Training Label
# 與 Backtest V2 完全一致
# ==========================================================

# ----------------------------------------------------------
# 參數
# ----------------------------------------------------------

HOLD_DAYS = 5

INPUT_PATH = "data/merged/stock_data.csv"

OUTPUT_PATH = "data/merged/train_data.csv"

# ----------------------------------------------------------
# 讀取資料
# ----------------------------------------------------------

print("=" * 60)
print("📂 Loading Stock Data")
print("=" * 60)

df = pd.read_csv(INPUT_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["stock", "date"]
).reset_index(drop=True)

print("Rows :", len(df))

# ----------------------------------------------------------
# 清理價格
# ----------------------------------------------------------

df = df[

    (df["open"] > 0)

    &

    (df["high"] > 0)

    &

    (df["low"] > 0)

    &

    (df["close"] > 0)

].copy()

print("Clean Rows :", len(df))

# ----------------------------------------------------------
# 建立 Feature
# ----------------------------------------------------------

print()
print("=" * 60)
print("🔧 Create Features")
print("=" * 60)

df = create_features(df)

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

df = df.dropna(
    subset=FEATURES
).copy()

print("Feature Rows :", len(df))

# ==========================================================
# 建立 Label
# ==========================================================

print()
print("=" * 60)
print("🏷 Build Label")
print("=" * 60)

future_close = []

future_return = []

label = []
# ----------------------------------------------------------
# 每支股票建立 Label
# ----------------------------------------------------------

for stock, stock_df in df.groupby("stock"):

    stock_df = (

        stock_df

        .sort_values("date")

        .reset_index(drop=True)

    )

    close_price = stock_df["close"].values

    total = len(stock_df)

    for i in range(total):

        # ----------------------------------------
        # 未來資料不足 HOLD_DAYS
        # ----------------------------------------

        if i + HOLD_DAYS >= total:

            future_close.append(np.nan)

            future_return.append(np.nan)

            label.append(np.nan)

            continue

        # ----------------------------------------
        # 今天收盤買
        # ----------------------------------------

        buy_price = close_price[i]

        # ----------------------------------------
        # 第 HOLD_DAYS 個交易日收盤賣
        # ----------------------------------------

        sell_price = close_price[i + HOLD_DAYS]

        ret = (

            sell_price

            - buy_price

        ) / buy_price

        future_close.append(sell_price)

        future_return.append(ret)

        if ret > 0:

            label.append(1)

        else:

            label.append(0)
# ==========================================================
# 寫回 DataFrame
# ==========================================================

df["future_close"] = future_close

df["future_return"] = future_return

df["label"] = label

# ==========================================================
# 移除無法訓練資料
# ==========================================================

df = df.dropna(

    subset=FEATURES + [

        "future_close",

        "future_return",

        "label"

    ]

).copy()

df["label"] = df["label"].astype(int)

print()

print("=" * 60)

print("✅ Label Created")

print("=" * 60)

print("Training Rows :", len(df))

print()

print("Positive Label :",

      int(df["label"].sum()))

print("Negative Label :",

      int(len(df) - df["label"].sum()))

print(

    "Win Rate :",

    f"{df['label'].mean():.2%}"

)

print(

    "Average Future Return :",

    f"{df['future_return'].mean():.2%}"

)
# ==========================================================
# Future Return 統計
# ==========================================================

print()

print("=" * 60)

print("📈 Future Return Statistics")

print("=" * 60)

print(

    df["future_return"]

    .describe()

)

# ==========================================================
# Label Distribution
# ==========================================================

label_count = (

    df["label"]

    .value_counts()

    .sort_index()

)

print()

print("=" * 60)

print("📊 Label Distribution")

print("=" * 60)

print(label_count)

print()

print(

    "Positive Ratio :",

    f"{df['label'].mean():.2%}"

)

# ==========================================================
# Feature 檢查
# ==========================================================

print()

print("=" * 60)

print("🔍 Feature Check")

print("=" * 60)

print()

for col in FEATURES:

    print(

        f"{col:<20}",

        "Missing:",

        int(df[col].isna().sum())

    )

# ==========================================================
# 最終資料排序
# ==========================================================

df = df.sort_values(

    ["date", "stock"]

).reset_index(

    drop=True

)

print()

print("=" * 60)

print("✅ Dataset Ready")

print("=" * 60)

print("Rows :", len(df))

print("Columns :", len(df.columns))
# ==========================================================
# 儲存 Training Data
# ==========================================================

print()

print("=" * 60)
print("💾 Save Training Dataset")
print("=" * 60)

df.to_csv(

    OUTPUT_PATH,

    index=False,

    encoding="utf-8-sig"

)

print()

print("Saved Successfully!")

print("Location :")

print(OUTPUT_PATH)

print()

print("Dataset Preview")

print(df.head(10))

print()

print("Last 10 Rows")

print(df.tail(10))
# ==========================================================
# Final Summary
# ==========================================================

print()

print("=" * 60)
print("📊 Final Summary")
print("=" * 60)

print(f"Total Samples      : {len(df):,}")

print(f"Positive Samples   : {int(df['label'].sum()):,}")

print(f"Negative Samples   : {int(len(df)-df['label'].sum()):,}")

print(f"Positive Ratio     : {df['label'].mean():.2%}")

print()

print("Feature Columns")

for feature in FEATURES:

    print(" -", feature)

print()

print("Future Return Statistics")

print(df["future_return"].describe())

print()

print("Output File")

print(OUTPUT_PATH)

print()

print("=" * 60)
print("🎉 create_label.py Finished")
print("=" * 60)