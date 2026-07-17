import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import pandas as pd
import joblib

from feature_engine import create_features


# ==========================
# Model
# ==========================

MODEL_PATH = "models/xgb_model.pkl"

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


# ==========================
# Recommendation API
# ==========================

def get_recommendation():

    print("\n====================")
    print("🧠 AI Recommendation")
    print("====================")


    # ----------------------
    # 讀取股票資料
    # ----------------------

    print("📂 讀取 stock_data.csv")

    df = pd.read_csv(
        "data/merged/stock_data.csv"
    )

    print(
        "資料筆數：",
        len(df)
    )


    # 日期格式

    df["date"] = pd.to_datetime(
        df["date"]
    )


    # ----------------------
    # 建立 Feature
    # ----------------------

    print("🔧 建立 Features")

    df = create_features(df)

    df = df.dropna().copy()

    print(
        "Feature完成：",
        len(df)
    )


    # ----------------------
    # 載入模型
    # ----------------------

    print("🤖 載入 AI 模型")

    model = joblib.load(
        MODEL_PATH
    )

    print("模型載入完成")
        # ----------------------
    # AI 評分
    # ----------------------

    print("📊 計算 AI Score")

    df["AI_score"] = model.predict_proba(
        df[FEATURES]
    )[:, 1]

    print("AI 評分完成")


    # ----------------------
    # 最新交易日
    # ----------------------

    latest_date = df["date"].max()

    latest_df = df[
        df["date"] == latest_date
    ].copy()

    print(
        "最新交易日：",
        latest_date.date()
    )

    print(
        "股票數：",
        len(latest_df)
    )


    # ----------------------
    # 排序
    # ----------------------

    latest_df = (
        latest_df
        .sort_values(
            "AI_score",
            ascending=False
        )
        .head(5)
        .copy()
    )


    print("\n★★★★★ 今日 AI 推薦 ★★★★★")

    print(
        latest_df[
            [
                "stock",
                "close",
                "AI_score"
            ]
        ]
    )
        # ----------------------
    # 回傳 JSON
    # ----------------------

    recommend_list = []

    for _, row in latest_df.iterrows():

        recommend_list.append({

            "stock": str(row["stock"]),

            "close": round(
                float(row["close"]),
                2
            ),

            "score": round(
                float(row["AI_score"]),
                4
            )

        })


    print("\n====================")
    print("AI 推薦完成")
    print("====================")

    return {

        "date": latest_date.strftime(
            "%Y-%m-%d"
        ),

        "count": len(recommend_list),

        "recommend": recommend_list

    }


# ==========================
# 測試用
# ==========================

if __name__ == "__main__":

    result = get_recommendation()

    print("\nAPI 回傳內容：")

    print(result)