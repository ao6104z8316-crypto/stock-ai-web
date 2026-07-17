import pandas as pd
import numpy as np
import joblib

from feature_engine import create_features


# ==========================
# 參數設定
# ==========================

TOP_N = 5                  # 每日最多買5檔
HOLD_DAYS = 5              # 持有5個交易日

START_MONEY = 1000000      # 初始資金100萬

POSITION_RATIO = 0.20      # 每檔20%

FEE = 0.001425             # 手續費
TAX = 0.003                # 證交稅


# ==========================
# 讀取股票資料
# ==========================

print("📂 讀取股票資料")

df = pd.read_csv(
    "data/merged/stock_data.csv"
)

print(
    "原始資料筆數：",
    len(df)
)

df["date"] = pd.to_datetime(df["date"])


# ==========================
# 清理價格異常
# ==========================

df = df[
    (df["close"] > 0)
    &
    (df["open"] > 0)
    &
    (df["high"] > 0)
    &
    (df["low"] > 0)
].copy()

print(
    "價格清理後：",
    len(df)
)


# ==========================
# 建立 Feature
# ==========================

print("\n🔧 建立 Features")

df = create_features(df)

features = [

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
    subset=features
).copy()

print(
    "Feature 完成：",
    len(df)
)


# ==========================
# 載入模型
# ==========================

print("\n🤖 載入模型")

model = joblib.load(
    "models/xgb_model.pkl"
)


# ==========================
# AI Score
# ==========================

print("📊 計算 AI 分數")

df["AI_score"] = model.predict_proba(
    df[features]
)[:, 1]

print(
    "完成 AI 評分：",
    len(df)
)


# ==========================
# 每日挑選 Top N
# ==========================

print("\n🔥 產生每日推薦")

picks = (

    df

    .sort_values(
        ["date", "AI_score"],
        ascending=[True, False]
    )

    .groupby("date")

    .head(TOP_N)

    .copy()

)

print(
    "總選股數：",
    len(picks)
)

print("\n前10筆推薦：")

print(

    picks[
        [
            "date",
            "stock",
            "close",
            "AI_score"
        ]
    ].head(10)

)
# ==========================
# 開始回測交易
# ==========================

print("\n💰 開始回測")

records = []

# 每檔股票目前持有到哪一天
holding_until = {}

# 依照日期、AI分數排序
picks = picks.sort_values(
    ["date", "AI_score"],
    ascending=[True, False]
)

for _, row in picks.iterrows():

    stock = row["stock"]

    buy_date = row["date"]

    buy_price = row["close"]

    ai_score = row["AI_score"]

    # --------------------------
    # 已持有就不能再次買進
    # --------------------------

    if stock in holding_until:

        if buy_date <= holding_until[stock]:
            continue

    # --------------------------
    # 找未來 HOLD_DAYS 天
    # --------------------------

    future_data = (

        df[
            (df["stock"] == stock)
            &
            (df["date"] > buy_date)
        ]

        .sort_values("date")

    )

    if len(future_data) < HOLD_DAYS:
        continue

    # 第 HOLD_DAYS 天賣出
    sell_data = future_data.iloc[HOLD_DAYS - 1]

    sell_date = sell_data["date"]

    sell_price = sell_data["close"]

    # 更新持倉
    holding_until[stock] = sell_date

    # --------------------------
    # 避免價格異常
    # --------------------------

    if buy_price <= 0 or sell_price <= 0:
        continue

    # --------------------------
    # 報酬率
    # --------------------------

    gross_return = (

        sell_price - buy_price

    ) / buy_price

    cost = FEE * 2 + TAX

    net_return = gross_return - cost

    if np.isnan(net_return):
        continue

    if np.isinf(net_return):
        continue

    # --------------------------
    # 紀錄交易
    # --------------------------

    records.append({

        "stock": stock,

        "buy_date": buy_date,

        "sell_date": sell_date,

        "buy_price": buy_price,

        "sell_price": sell_price,

        "gross_return": gross_return,

        "net_return": net_return,

        "AI_score": ai_score

    })

# ==========================
# 建立交易結果
# ==========================

result = pd.DataFrame(records)

print(
    "有效交易數：",
    len(result)
)

if len(result) == 0:

    raise Exception(
        "沒有任何有效交易"
    )

print("\n前10筆交易：")

print(result.head(10))
# ==========================
# 日期排序
# ==========================

result = result.sort_values(
    "sell_date"
).reset_index(
    drop=True
)

# ==========================
# 每日績效（同一天所有交易視為一個投資組合）
# ==========================

daily_result = (
    result
    .groupby("sell_date")
    .agg(
        net_return=("net_return", "mean"),
        trades=("stock", "count")
    )
    .reset_index()
)

# ==========================
# 資金曲線
# ==========================

money = START_MONEY

capital_curve = []

for _, row in daily_result.iterrows():

    # 每天只投入固定比例資金
    invest = money * POSITION_RATIO

    profit = invest * row["net_return"]

    money += profit

    capital_curve.append(money)

daily_result["capital"] = capital_curve

# ==========================
# 績效分析
# ==========================

win_rate = (
    result["net_return"] > 0
).mean()

avg_return = (
    result["net_return"].mean()
)

total_return = (
    money / START_MONEY - 1
)

max_profit = (
    result["net_return"].max()
)

max_loss = (
    result["net_return"].min()
)

# ==========================
# 最大回撤
# ==========================

rolling_max = (
    daily_result["capital"]
    .cummax()
)

drawdown = (
    daily_result["capital"]
    - rolling_max
) / rolling_max

max_drawdown = (
    drawdown.min()
)

# ==========================
# 輸出績效
# ==========================

print("\n======================")
print("📈 回測結果")
print("======================")

print(
    "交易次數：",
    len(result),
    "次"
)

print(
    "交易天數：",
    len(daily_result),
    "天"
)

print(
    "勝率：",
    f"{win_rate:.2%}"
)

print(
    "平均每筆淨報酬：",
    f"{avg_return:.2%}"
)

print(
    "總報酬：",
    f"{total_return:.2%}"
)

print(
    "最大單筆獲利：",
    f"{max_profit:.2%}"
)

print(
    "最大單筆虧損：",
    f"{max_loss:.2%}"
)

print(
    "最大回撤：",
    f"{max_drawdown:.2%}"
)

# ==========================
# 儲存交易紀錄
# ==========================

output_path = (
    "data/merged/backtest_result.csv"
)

result.to_csv(
    output_path,
    index=False
)

print("\n======================")
print("💾 交易紀錄已儲存")
print("======================")

print(
    "位置：",
    output_path
)

print("\n======================")
print("🎉 Backtest 完成")
print("======================")