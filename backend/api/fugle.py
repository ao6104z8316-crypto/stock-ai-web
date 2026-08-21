import os
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv
from fugle_marketdata import RestClient


# ==========================================================
# Path
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

MODEL_DIR = ROOT / "models"

DATA_DIR = ROOT / "data" / "fugle"

STOCK_POOL_PATH = MODEL_DIR / "stock_pool.json"

FUGLE_DATA_PATH = DATA_DIR / "fugle_stock_data.csv"


# ==========================================================
# Settings
# ==========================================================

LOOKBACK_DAYS = 180

REQUEST_SLEEP = 0.05


# ==========================================================
# Load Stock Pool
# ==========================================================

def load_stock_pool():

    if not STOCK_POOL_PATH.exists():

        raise FileNotFoundError(
            f"找不到股票池：{STOCK_POOL_PATH}"
        )


    with open(
        STOCK_POOL_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)


    # 支援：
    # ["2330", "2317", ...]
    if isinstance(data, list):

        stocks = data


    # 支援：
    # {"stocks": [...]}
    elif isinstance(data, dict):

        if "stocks" in data:

            stocks = data["stocks"]

        elif "stock_pool" in data:

            stocks = data["stock_pool"]

        else:

            stocks = list(data.keys())


    else:

        raise ValueError(
            "stock_pool.json 格式無法辨識"
        )


    stocks = [

        str(stock).strip()

        for stock in stocks

        if str(stock).strip()

    ]


    print(
        "目前 Fugle 股票池數量：",
        len(stocks)
    )


    return stocks


# ==========================================================
# Normalize Fugle Response
# ==========================================================

def normalize_candles(
    response,
    symbol
):

    if response is None:

        return pd.DataFrame()


    # Fugle SDK 通常回 dict
    if isinstance(response, dict):

        rows = response.get(
            "data",
            []
        )

    elif isinstance(response, list):

        rows = response

    else:

        return pd.DataFrame()


    if not rows:

        return pd.DataFrame()


    df = pd.DataFrame(rows)


    # ------------------------------------------------------
    # 日期欄位
    # ------------------------------------------------------

    if "date" not in df.columns:

        if "time" in df.columns:

            df["date"] = pd.to_datetime(
                df["time"],
                errors="coerce"
            )

        else:

            return pd.DataFrame()


    # ------------------------------------------------------
    # 必要 OHLCV
    # ------------------------------------------------------

    required = [

        "date",
        "open",
        "high",
        "low",
        "close",
        "volume"

    ]


    missing = [

        col

        for col in required

        if col not in df.columns

    ]


    if missing:

        print(
            f"⚠️ {symbol} Fugle 缺少欄位：",
            missing
        )

        return pd.DataFrame()


    result = df[required].copy()


    result["stock"] = str(symbol)


    result["date"] = pd.to_datetime(
        result["date"],
        errors="coerce"
    )


    for col in [

        "open",
        "high",
        "low",
        "close",
        "volume"

    ]:

        result[col] = pd.to_numeric(
            result[col],
            errors="coerce"
        )


    result = result.dropna(
        subset=[
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]
    )


    result = result[

        (
            result["open"] > 0
        )

        &

        (
            result["high"] > 0
        )

        &

        (
            result["low"] > 0
        )

        &

        (
            result["close"] > 0
        )

    ].copy()


    result = result[

        [
            "date",
            "stock",
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]

    ]


    return result


# ==========================================================
# Download Fugle
# ==========================================================

def download_fugle_data():

    print()
    print("=" * 60)
    print("📡 Fugle Data Update")
    print("=" * 60)

    # ======================================================
    # API Key
    # ======================================================

    api_key = os.getenv("FUGLE_API_KEY")

    if not api_key:

        return {
            "success": False,
            "message": "FUGLE_API_KEY 尚未設定"
        }

    # ======================================================
    # 建立資料夾
    # ======================================================

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ======================================================
    # 股票池
    # ======================================================

    stocks = load_stock_pool()

    print(
        "股票池數量：",
        len(stocks)
    )

    # ======================================================
    # Fugle Client
    # ======================================================

    client = RestClient(
        api_key=api_key
    )

    stock_api = client.stock

    # ======================================================
    # 日期
    # ======================================================

    end_date = datetime.now().date()

    start_date = (
        end_date
        -
        timedelta(
            days=LOOKBACK_DAYS
        )
    )

    print(
        "下載期間：",
        start_date,
        "~",
        end_date
    )

    # ======================================================
    # Container
    # ======================================================

    all_frames = []

    success_count = 0

    failed = []

    # ======================================================
    # Download
    # ======================================================

    for index, symbol in enumerate(
        stocks,
        start=1
    ):

        print(
            f"[{index}/{len(stocks)}] "
            f"Fugle {symbol}"
        )

        try:

            response = (
                stock_api
                .historical
                .candles(
                    **{
                        "symbol": symbol,

                        "from":
                            start_date.strftime(
                                "%Y-%m-%d"
                            ),

                        "to":
                            end_date.strftime(
                                "%Y-%m-%d"
                            ),

                        "timeframe": "D"
                    }
                )
            )

            stock_df = normalize_candles(
                response,
                symbol
            )

            if stock_df.empty:

                print(
                    f"⚠️ {symbol} 沒有有效資料"
                )

                failed.append(
                    {
                        "stock": symbol,
                        "reason": "沒有有效資料"
                    }
                )

                continue

            all_frames.append(
                stock_df
            )

            success_count += 1

            print(
                f"✅ {symbol} "
                f"{len(stock_df)} 筆"
            )

        except Exception as e:

            error_message = str(e)

            print(
                f"❌ {symbol}: "
                f"{error_message}"
            )

            # ----------------------------------------------
            # 如果認證失敗，直接停止
            # ----------------------------------------------

            if (
                "401" in error_message
                or
                "Unauthorized" in error_message
            ):

                return {
                    "success": False,
                    "message": (
                        "Fugle API 無法存取 "
                        "historical candles"
                    ),
                    "error": error_message
                }

            # ----------------------------------------------
            # 其他錯誤記錄後繼續
            # ----------------------------------------------

            failed.append(
                {
                    "stock": symbol,
                    "reason": error_message
                }
            )

        # API Request 間隔
        time.sleep(
            REQUEST_SLEEP
        )

    # ======================================================
    # 完全沒有資料
    # ======================================================

    if not all_frames:

        return {
            "success": False,
            "message": "Fugle 沒有取得任何有效股票資料",
            "success_count": 0,
            "failed_count": len(failed),
            "failed": failed[:10]
        }

    # ======================================================
    # Merge
    # ======================================================

    df = pd.concat(
        all_frames,
        ignore_index=True
    )

    df["date"] = pd.to_datetime(
        df["date"]
    )

    df = (
        df
        .drop_duplicates(
            subset=[
                "date",
                "stock"
            ],
            keep="last"
        )
        .sort_values(
            [
                "date",
                "stock"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # ======================================================
    # Save
    # ======================================================

    df.to_csv(
        FUGLE_DATA_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    latest_date = (
        df["date"]
        .max()
        .strftime(
            "%Y-%m-%d"
        )
    )

    # ======================================================
    # Result
    # ======================================================

    print()
    print("=" * 60)
    print("✅ Fugle Update Finished")
    print("=" * 60)

    print(
        "成功股票：",
        success_count
    )

    print(
        "失敗股票：",
        len(failed)
    )

    print(
        "資料筆數：",
        len(df)
    )

    print(
        "最新日期：",
        latest_date
    )

    print(
        "儲存位置：",
        FUGLE_DATA_PATH
    )

    return {
        "success": True,

        "message": (
            f"Fugle 更新完成 / "
            f"最新資料 {latest_date} / "
            f"成功 {success_count} 檔 / "
            f"失敗 {len(failed)} 檔"
        ),

        "date": latest_date,

        "rows": len(df),

        "success_count": success_count,

        "failed_count": len(failed),

        "failed": failed[:10]
    }
if __name__ == "__main__":

    result = download_fugle_data()

    print(result)