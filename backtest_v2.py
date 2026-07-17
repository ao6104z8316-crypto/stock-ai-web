import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from feature_engine import create_features

# ==========================================================
# Backtest V2
# 真正 Portfolio 回測
# ==========================================================

# ----------------------------
# 回測參數
# ----------------------------

TOP_N = 5

HOLD_DAYS = 5

START_CASH = 1_000_000

POSITION_SIZE = 0.20

FEE = 0.001425

TAX = 0.003

MODEL_PATH = "models/xgb_model.pkl"

DATA_PATH = "data/merged/stock_data.csv"

OUTPUT_DIR = Path("output")

OUTPUT_DIR.mkdir(exist_ok=True)

# ----------------------------
# Feature
# ----------------------------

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
# 載入資料
# ==========================================================

print("=" * 60)
print("📂 Loading Data")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["date", "stock"]
).reset_index(drop=True)

print("Raw Rows :", len(df))

# ==========================================================
# 清理資料
# ==========================================================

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

# ==========================================================
# 建立 Features
# ==========================================================

print()
print("=" * 60)
print("🔧 Create Features")
print("=" * 60)

df = create_features(df)

df = df.dropna(
    subset=FEATURES
).copy()

print("Feature Rows :", len(df))

# ==========================================================
# 載入模型
# ==========================================================

print()
print("=" * 60)
print("🤖 Load Model")
print("=" * 60)

model = joblib.load(MODEL_PATH)

print("Model Loaded.")

# ==========================================================
# AI Score
# ==========================================================

print()
print("=" * 60)
print("📈 Predict AI Score")
print("=" * 60)

df["AI_score"] = model.predict_proba(
    df[FEATURES]
)[:, 1]

print(df["AI_score"].describe())

# ==========================================================
# 每日候選股票
# ==========================================================

candidate = (

    df

    .sort_values(

        ["date", "AI_score"],

        ascending=[True, False]

    )

    .groupby("date")

    .head(TOP_N)

    .copy()

)

candidate = candidate.sort_values(

    ["date", "AI_score"],

    ascending=[True, False]

).reset_index(drop=True)

print()

print("=" * 60)

print("📋 Candidate Stocks")

print("=" * 60)

print("Trading Days :", candidate["date"].nunique())

print("Candidates   :", len(candidate))

print(candidate[
    [
        "date",
        "stock",
        "close",
        "AI_score"
    ]
].head(20))
# ==========================================================
# Position Class
# ==========================================================

class Position:

    def __init__(
        self,
        stock,
        buy_date,
        sell_date,
        shares,
        buy_price,
        ai_score
    ):

        self.stock = stock

        self.buy_date = buy_date

        self.sell_date = sell_date

        self.shares = shares

        self.buy_price = buy_price

        self.ai_score = ai_score

        self.sell_price = None

        self.closed = False

        self.profit = 0.0

        self.net_return = 0.0

        self.cost = shares * buy_price

        self.value = self.cost

    def market_value(self, current_price):

        return self.shares * current_price

    def close(self, sell_price):

        self.sell_price = sell_price

        gross = (

            sell_price
            - self.buy_price

        ) / self.buy_price

        cost_rate = FEE * 2 + TAX

        self.net_return = gross - cost_rate

        self.value = (

            self.shares
            * sell_price

        )

        self.profit = (

            self.value
            - self.cost

        )

        self.closed = True


# ==========================================================
# Portfolio Class
# ==========================================================

class Portfolio:

    def __init__(self):

        self.cash = START_CASH

        self.positions = []

        self.history = []

        self.daily_equity = []

    # ----------------------
    # 可買進？
    # ----------------------

    def can_buy(self, stock):

        for p in self.positions:

            if (

                p.stock == stock

                and

                not p.closed

            ):

                return False

        return True

    # ----------------------
    # 買進
    # ----------------------

    def buy(

        self,

        stock,

        buy_date,

        sell_date,

        buy_price,

        ai_score

    ):

        invest = self.cash * POSITION_SIZE

        if invest <= 0:

            return

        shares = invest / buy_price

        cost = shares * buy_price

        if cost > self.cash:

            return

        self.cash -= cost

        self.positions.append(

            Position(

                stock,

                buy_date,

                sell_date,

                shares,

                buy_price,

                ai_score

            )

        )

    # ----------------------
    # 賣出
    # ----------------------

    def sell(

        self,

        stock,

        sell_price

    ):

        for p in self.positions:

            if (

                p.stock == stock

                and

                not p.closed

            ):

                p.close(sell_price)

                self.cash += (

                    p.shares
                    * sell_price

                )

                self.history.append(p)

                break

    # ----------------------
    # 更新每日資產
    # ----------------------

    def update_equity(

        self,

        current_date,

        market

    ):

        equity = self.cash

        for p in self.positions:

            if p.closed:

                continue

            data = market[

                (market["stock"] == p.stock)

                &

                (market["date"] == current_date)

            ]

            if len(data):

                price = data.iloc[0]["close"]

                equity += (

                    p.shares
                    * price

                )

            else:

                equity += (

                    p.shares
                    * p.buy_price

                )

        self.daily_equity.append({

            "date": current_date,

            "equity": equity,

            "cash": self.cash,

            "holding": len(

                [

                    p

                    for p in self.positions

                    if not p.closed

                ]

            )

        })


# ==========================================================
# 建立 Portfolio
# ==========================================================

portfolio = Portfolio()

print()

print("=" * 60)

print("💼 Portfolio Initialized")

print("=" * 60)

print("Cash :", portfolio.cash)
# ==========================================================
# 建立每日交易迴圈
# ==========================================================

print()
print("=" * 60)
print("🚀 Start Portfolio Backtest")
print("=" * 60)

trade_dates = sorted(df["date"].unique())

for current_date in trade_dates:

    # ------------------------------------------------------
    # Step1：先賣出今天到期的股票
    # ------------------------------------------------------

    today_sell = [

        p

        for p in portfolio.positions

        if (
            (not p.closed)
            and
            (p.sell_date == current_date)
        )

    ]

    for p in today_sell:

        price_data = df[

            (df["stock"] == p.stock)

            &
            (df["date"] == current_date)

        ]

        if len(price_data) == 0:

            sell_price = p.buy_price

        else:

            sell_price = price_data.iloc[0]["close"]

        portfolio.sell(

            p.stock,

            sell_price

        )

    # ------------------------------------------------------
    # Step2：今天可以買哪些股票
    # ------------------------------------------------------

    today_candidate = candidate[

        candidate["date"] == current_date

    ].sort_values(

        "AI_score",

        ascending=False

    )

    for _, row in today_candidate.iterrows():

        stock = row["stock"]

        buy_price = row["close"]

        ai_score = row["AI_score"]

        # ------------------------
        # 已持有不可重買
        # ------------------------

        if not portfolio.can_buy(stock):

            continue

        # ------------------------
        # 找五天後賣出日
        # ------------------------

        future = df[

            (df["stock"] == stock)

            &
            (df["date"] > current_date)

        ].sort_values("date")

        if len(future) < HOLD_DAYS:

            continue

        sell_date = future.iloc[HOLD_DAYS - 1]["date"]

        portfolio.buy(

            stock,

            current_date,

            sell_date,

            buy_price,

            ai_score

        )

    # ------------------------------------------------------
    # Step3：更新每日資產
    # ------------------------------------------------------

    portfolio.update_equity(

        current_date,

        df

    )

print()

print("=" * 60)
print("✅ Backtest Finished")
print("=" * 60)

print("Closed Trades :", len(portfolio.history))
print("Cash :", round(portfolio.cash, 2))
print("Open Positions :", len(

    [

        p

        for p in portfolio.positions

        if not p.closed

    ]

))
# ==========================================================
# 建立交易紀錄 DataFrame
# ==========================================================

print()
print("=" * 60)
print("📊 Build Trade Result")
print("=" * 60)

trade_result = pd.DataFrame([

    {

        "stock": p.stock,

        "buy_date": p.buy_date,

        "sell_date": p.sell_date,

        "buy_price": p.buy_price,

        "sell_price": p.sell_price,

        "shares": p.shares,

        "cost": p.cost,

        "value": p.value,

        "profit": p.profit,

        "net_return": p.net_return,

        "AI_score": p.ai_score

    }

    for p in portfolio.history

])

print("Closed Trades :", len(trade_result))

if len(trade_result):

    print(trade_result.head(10))

# ==========================================================
# 建立每日資金曲線
# ==========================================================

equity_curve = pd.DataFrame(

    portfolio.daily_equity

)

equity_curve = equity_curve.sort_values(

    "date"

).reset_index(

    drop=True

)

# ==========================================================
# 計算 Daily Return
# ==========================================================

equity_curve["daily_return"] = (

    equity_curve["equity"]

    .pct_change()

)

equity_curve["daily_return"] = (

    equity_curve["daily_return"]

    .fillna(0)

)

# ==========================================================
# Rolling High
# ==========================================================

equity_curve["rolling_high"] = (

    equity_curve["equity"]

    .cummax()

)

equity_curve["drawdown"] = (

    equity_curve["equity"]

    -

    equity_curve["rolling_high"]

) / equity_curve["rolling_high"]

# ==========================================================
# 最大回撤
# ==========================================================

max_drawdown = equity_curve["drawdown"].min()

print()

print("=" * 60)

print("📉 Equity Curve")

print("=" * 60)

print(equity_curve.head())

print()

print("Max Drawdown :",

      f"{max_drawdown:.2%}")

# ==========================================================
# 儲存 CSV
# ==========================================================

trade_csv = OUTPUT_DIR / "trade_result.csv"

equity_csv = OUTPUT_DIR / "equity_curve.csv"

trade_result.to_csv(

    trade_csv,

    index=False

)

equity_curve.to_csv(

    equity_csv,

    index=False

)

print()

print("Trade CSV :", trade_csv)

print("Equity CSV:", equity_csv)
# ==========================================================
# 績效統計
# ==========================================================

print()
print("=" * 60)
print("📊 Performance Summary")
print("=" * 60)

# ----------------------------
# 勝率
# ----------------------------

win_rate = (
    trade_result["net_return"] > 0
).mean()

# ----------------------------
# 平均報酬
# ----------------------------

avg_return = (
    trade_result["net_return"]
    .mean()
)

# ----------------------------
# 平均獲利
# ----------------------------

avg_win = (
    trade_result[
        trade_result["net_return"] > 0
    ]["net_return"]
    .mean()
)

# ----------------------------
# 平均虧損
# ----------------------------

avg_loss = (
    trade_result[
        trade_result["net_return"] < 0
    ]["net_return"]
    .mean()
)

# ----------------------------
# 最大單筆獲利
# ----------------------------

max_profit = (
    trade_result["net_return"]
    .max()
)

# ----------------------------
# 最大單筆虧損
# ----------------------------

max_loss = (
    trade_result["net_return"]
    .min()
)

# ----------------------------
# Profit Factor
# ----------------------------

gross_profit = (
    trade_result.loc[
        trade_result["profit"] > 0,
        "profit"
    ].sum()
)

gross_loss = abs(
    trade_result.loc[
        trade_result["profit"] < 0,
        "profit"
    ].sum()
)

if gross_loss == 0:

    profit_factor = np.nan

else:

    profit_factor = (
        gross_profit
        / gross_loss
    )

# ----------------------------
# 最終資金
# ----------------------------

final_equity = (
    equity_curve.iloc[-1]["equity"]
)

total_return = (
    final_equity
    / START_CASH
    - 1
)

# ----------------------------
# 年化報酬
# ----------------------------

days = len(equity_curve)

years = days / 252

if years > 0:

    cagr = (

        final_equity
        / START_CASH

    ) ** (

        1 / years

    ) - 1

else:

    cagr = np.nan

# ----------------------------
# Sharpe Ratio
# ----------------------------

daily_mean = (
    equity_curve["daily_return"]
    .mean()
)

daily_std = (
    equity_curve["daily_return"]
    .std()
)

if daily_std == 0:

    sharpe = np.nan

else:

    sharpe = (

        daily_mean
        / daily_std

    ) * np.sqrt(252)

# ----------------------------
# Calmar Ratio
# ----------------------------

if max_drawdown == 0:

    calmar = np.nan

else:

    calmar = (

        cagr
        / abs(max_drawdown)

    )

print()

print("交易筆數 :", len(trade_result))

print("勝率 :", f"{win_rate:.2%}")

print("平均報酬 :", f"{avg_return:.2%}")

print("平均獲利 :", f"{avg_win:.2%}")

print("平均虧損 :", f"{avg_loss:.2%}")

print("最大獲利 :", f"{max_profit:.2%}")

print("最大虧損 :", f"{max_loss:.2%}")

print("總報酬 :", f"{total_return:.2%}")

print("CAGR :", f"{cagr:.2%}")

print("Sharpe :", round(sharpe, 3))

print("Calmar :", round(calmar, 3))

print("Profit Factor :", round(profit_factor, 3))

print("Max Drawdown :", f"{max_drawdown:.2%}")
# ==========================================================
# Monthly Return
# ==========================================================

equity_curve["month"] = (

    equity_curve["date"]

    .dt.to_period("M")

)

monthly_return = (

    equity_curve

    .groupby("month")

    .agg(

        first=("equity", "first"),

        last=("equity", "last")

    )

)

monthly_return["return"] = (

    monthly_return["last"]

    / monthly_return["first"]

    - 1

)

monthly_csv = OUTPUT_DIR / "monthly_return.csv"

monthly_return.to_csv(monthly_csv)

# ==========================================================
# Annual Return
# ==========================================================

equity_curve["year"] = (

    equity_curve["date"]

    .dt.year

)

annual_return = (

    equity_curve

    .groupby("year")

    .agg(

        first=("equity", "first"),

        last=("equity", "last")

    )

)

annual_return["return"] = (

    annual_return["last"]

    / annual_return["first"]

    - 1

)

annual_csv = OUTPUT_DIR / "annual_return.csv"

annual_return.to_csv(annual_csv)

# ==========================================================
# Summary
# ==========================================================

summary = pd.DataFrame([{

    "Initial Cash": START_CASH,

    "Final Equity": final_equity,

    "Total Return": total_return,

    "CAGR": cagr,

    "Sharpe": sharpe,

    "Calmar": calmar,

    "Max Drawdown": max_drawdown,

    "Win Rate": win_rate,

    "Average Return": avg_return,

    "Average Win": avg_win,

    "Average Loss": avg_loss,

    "Profit Factor": profit_factor,

    "Trades": len(trade_result)

}])

summary_csv = OUTPUT_DIR / "summary.csv"

summary.to_csv(

    summary_csv,

    index=False

)

# ==========================================================
# Print Summary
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

print("Trade History :",
      trade_csv)

print("Equity Curve  :",
      equity_csv)

print("Monthly Return:",
      monthly_csv)

print("Annual Return :",
      annual_csv)

print("Summary       :",
      summary_csv)

print()
print("=" * 60)
print("🎉 Backtest V2 Finished")
print("=" * 60)