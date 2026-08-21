import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


import pandas as pd
import joblib

from feature_engine import create_features


# ==========================================================
# Paths
# ==========================================================

MODEL_PATH = (
    ROOT
    /
    "models"
    /
    "xgb_model.pkl"
)


FINMIND_DATA_PATH = (
    ROOT
    /
    "data"
    /
    "merged"
    /
    "stock_data.csv"
)


FUGLE_DATA_PATH = (
    ROOT
    /
    "data"
    /
    "fugle"
    /
    "fugle_stock_data.csv"
)


# ==========================================================
# Features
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


TOP_N = 5


# ==========================================================
# Model Cache
# ==========================================================

_model = None


def get_model():

    global _model


    if _model is None:

        print(
            "🤖 Loading XGBoost Model"
        )


        _model = joblib.load(
            MODEL_PATH
        )


        print(
            "✅ Model Loaded"
        )


    return _model


# ==========================================================
# Generic Recommendation
# ==========================================================

def build_recommendation(
    data_path,
    source
):

    print()
    print("=" * 60)
    print(
        f"🧠 AI Recommendation - {source}"
    )
    print("=" * 60)


    # ------------------------------------------------------
    # File Check
    # ------------------------------------------------------

    if not data_path.exists():

        raise FileNotFoundError(
            f"{source} 資料不存在："
            f"{data_path}"
        )


    # ------------------------------------------------------
    # Load Data
    # ------------------------------------------------------

    df = pd.read_csv(
        data_path
    )


    print(
        "資料筆數：",
        len(df)
    )


    df["date"] = pd.to_datetime(
        df["date"]
    )


    # ------------------------------------------------------
    # Clean
    # ------------------------------------------------------

    df = df[

        (
            df["open"] > 0
        )

        &

        (
            df["high"] > 0
        )

        &

        (
            df["low"] > 0
        )

        &

        (
            df["close"] > 0
        )

    ].copy()


    # ------------------------------------------------------
    # Features
    # ------------------------------------------------------

    print(
        "🔧 建立 Features"
    )


    df = create_features(
        df
    )


    df = df.dropna(
        subset=FEATURES
    ).copy()


    if df.empty:

        raise ValueError(
            f"{source} 建立 Feature 後沒有有效資料"
        )


    # ------------------------------------------------------
    # Model
    # ------------------------------------------------------

    model = get_model()


    # ------------------------------------------------------
    # AI Score
    # ------------------------------------------------------

    df["AI_score"] = (
        model.predict_proba(
            df[FEATURES]
        )[:, 1]
    )


    # ------------------------------------------------------
    # Latest Date
    # ------------------------------------------------------

    latest_date = (
        df["date"].max()
    )


    latest_df = df[

        df["date"]
        ==
        latest_date

    ].copy()


    print(
        "最新交易日：",
        latest_date.date()
    )


    print(
        "當日股票數：",
        len(latest_df)
    )


    if latest_df.empty:

        raise ValueError(
            f"{source} 最新交易日沒有可推薦股票"
        )


    # ------------------------------------------------------
    # Top 5
    # ------------------------------------------------------

    latest_df = (

        latest_df

        .sort_values(
            "AI_score",
            ascending=False
        )

        .head(
            TOP_N
        )

        .copy()

    )


    # ------------------------------------------------------
    # JSON
    # ------------------------------------------------------

    recommend_list = []


    for rank, (_, row) in enumerate(
        latest_df.iterrows(),
        start=1
    ):

        recommend_list.append({

            "rank":
                rank,

            "stock":
                str(
                    row["stock"]
                ),

            "close":
                round(
                    float(
                        row["close"]
                    ),
                    2
                ),

            "score":
                round(
                    float(
                        row["AI_score"]
                    ),
                    4
                )

        })


    return {

        "source":
            source,

        "date":
            latest_date.strftime(
                "%Y-%m-%d"
            ),

        "count":
            len(
                recommend_list
            ),

        "recommend":
            recommend_list

    }


# ==========================================================
# FinMind Recommendation
# ==========================================================

def get_finmind_recommendation():

    return build_recommendation(

        FINMIND_DATA_PATH,

        "FinMind"

    )


# ==========================================================
# Fugle Recommendation
# ==========================================================

def get_fugle_recommendation():

    return build_recommendation(

        FUGLE_DATA_PATH,

        "Fugle"

    )


# ==========================================================
# Backward Compatibility
# ==========================================================

def get_recommendation():

    return get_finmind_recommendation()


# ==========================================================
# Compare
# ==========================================================

def get_comparison():

    finmind = (
        get_finmind_recommendation()
    )


    fugle = (
        get_fugle_recommendation()
    )


    finmind_list = (
        finmind["recommend"]
    )


    fugle_list = (
        fugle["recommend"]
    )


    finmind_symbols = {

        str(item["stock"])

        for item
        in finmind_list

    }


    fugle_symbols = {

        str(item["stock"])

        for item
        in fugle_list

    }


    matched = (

        finmind_symbols

        &

        fugle_symbols

    )


    # ------------------------------------------------------
    # 每一邊保留自己的完整 Top 5
    # ------------------------------------------------------

    finmind_result = []


    for item in finmind_list:

        row = item.copy()

        row["matched"] = (

            str(
                row["stock"]
            )

            in matched

        )

        finmind_result.append(
            row
        )


    fugle_result = []


    for item in fugle_list:

        row = item.copy()

        row["matched"] = (

            str(
                row["stock"]
            )

            in matched

        )

        fugle_result.append(
            row
        )


    return {

        "finmind_date":
            finmind["date"],

        "fugle_date":
            fugle["date"],

        "finmind":
            finmind_result,

        "fugle":
            fugle_result,

        "matched":
            sorted(
                matched
            ),

        "matched_count":
            len(
                matched
            )

    }


# ==========================================================
# Local Test
# ==========================================================

if __name__ == "__main__":

    print(
        get_comparison()
    )