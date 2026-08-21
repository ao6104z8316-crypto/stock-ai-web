from FinMind.data import DataLoader

import pandas as pd

from pathlib import Path
from datetime import datetime, timedelta

from dotenv import load_dotenv

import os
import json
import time


# ==========================================================
# Path
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT
    / "data"
    / "merged"
    / "stock_data.csv"
)

STOCK_POOL_PATH = (
    ROOT
    / "models"
    / "stock_pool.json"
)


# ==========================================================
# ENV
# ==========================================================

load_dotenv(
    ROOT / ".env"
)

TOKEN = os.getenv(
    "FINMIND_TOKEN"
)

if not TOKEN:

    raise RuntimeError(
        "FINMIND_TOKEN 尚未設定"
    )


# ==========================================================
# Stock Pool
# ==========================================================

with open(
    STOCK_POOL_PATH,
    "r",
    encoding="utf-8"
) as f:

    STOCK_POOL = json.load(f)


STOCK_POOL = [
    str(stock)
    for stock in STOCK_POOL
]


print(
    f"目前股票池數量：{len(STOCK_POOL)}"
)


# ==========================================================
# FinMind Login
# ==========================================================

api = DataLoader()

api.login_by_token(
    api_token=TOKEN
)


# ==========================================================
# Settings
# ==========================================================

# 新進股票至少抓這麼多天歷史資料，
# 避免 MA60 / ATR / volatility 無法計算
NEW_STOCK_LOOKBACK_DAYS = 240

REQUEST_SLEEP = 1


# ==========================================================
# Load Existing Database
# ==========================================================

def load_existing_data():

    if not DATA_PATH.exists():

        return pd.DataFrame(
            columns=[
                "date",
                "stock",
                "open",
                "high",
                "low",
                "close",
                "volume"
            ]
        )


    df = pd.read_csv(
        DATA_PATH
    )


    if df.empty:

        return df


    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )


    df["stock"] = (
        df["stock"]
        .astype(str)
    )


    df = df.dropna(
        subset=["date", "stock"]
    )


    return df


# ==========================================================
# Determine Start Date For Each Stock
# ==========================================================

def get_stock_start_date(
    stock_id,
    old_df,
    today
):

    stock_old = old_df[
        old_df["stock"] == str(stock_id)
    ]


    # ------------------------------------------------------
    # 新進股票
    # ------------------------------------------------------

    if stock_old.empty:

        start_date = (
            today
            -
            timedelta(
                days=NEW_STOCK_LOOKBACK_DAYS
            )
        )

        print(
            f"🆕 {stock_id} 新股票，"
            f"回補至 {start_date}"
        )

        return start_date


    # ------------------------------------------------------
    # 已存在股票
    # ------------------------------------------------------

    last_date = (
        stock_old["date"].max().date()
    )


    return (
        last_date
        +
        timedelta(days=1)
    )


# ==========================================================
# Normalize FinMind Data
# ==========================================================

def normalize_finmind_data(
    df,
    stock_id
):

    if df is None or df.empty:

        return pd.DataFrame()


    df = df.copy()


    if "stock_id" in df.columns:

        df.rename(
            columns={
                "stock_id": "stock"
            },
            inplace=True
        )


    if "stock" not in df.columns:

        df["stock"] = str(
            stock_id
        )


    rename_map = {

        "max": "high",

        "min": "low",

        "Trading_Volume":
            "volume"

    }


    df.rename(
        columns=rename_map,
        inplace=True
    )


    keep_columns = [

        "date",
        "stock",
        "open",
        "high",
        "low",
        "close",
        "volume"

    ]


    missing = [

        col

        for col in keep_columns

        if col not in df.columns

    ]


    if missing:

        raise ValueError(
            f"{stock_id} 缺少欄位："
            f"{missing}"
        )


    df = df[
        keep_columns
    ].copy()


    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )


    df["stock"] = (
        df["stock"]
        .astype(str)
    )


    for col in [

        "open",
        "high",
        "low",
        "close",
        "volume"

    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


    df = df.dropna(
        subset=keep_columns
    )


    df = df[

        (df["open"] > 0)

        &

        (df["high"] > 0)

        &

        (df["low"] > 0)

        &

        (df["close"] > 0)

    ].copy()


    return df


# ==========================================================
# FinMind Download
# ==========================================================

def download_finmind_data():

    print()
    print("=" * 60)
    print("📥 FinMind Data Update")
    print("=" * 60)


    old_df = load_existing_data()


    if not old_df.empty:

        print(
            "目前資料庫：",
            len(old_df),
            "筆"
        )

        print(
            "目前資料最新日期：",
            old_df["date"]
            .max()
            .date()
        )


    today = datetime.today().date()


    all_new_data = []

    success_count = 0

    no_update_count = 0

    fail_count = 0

    latest_market_date = None


    # ======================================================
    # Each Stock
    # ======================================================

    for index, stock_id in enumerate(
        STOCK_POOL,
        start=1
    ):

        print()
        print(
            f"[{index}/{len(STOCK_POOL)}] "
            f"FinMind {stock_id}"
        )


        try:

            start_date = (
                get_stock_start_date(
                    stock_id,
                    old_df,
                    today
                )
            )


            # 已經更新到今天之後
            if start_date > today:

                print(
                    "⚪ 已是最新"
                )

                no_update_count += 1

                continue


            print(
                "更新區間：",
                start_date,
                "~",
                today
            )


            raw_df = (
                api.taiwan_stock_daily(

                    stock_id=stock_id,

                    start_date=
                        start_date.strftime(
                            "%Y-%m-%d"
                        ),

                    end_date=
                        today.strftime(
                            "%Y-%m-%d"
                        )

                )
            )


            if raw_df is None or raw_df.empty:

                print(
                    f"⚪ {stock_id} 無新增資料"
                )

                no_update_count += 1

                time.sleep(
                    REQUEST_SLEEP
                )

                continue


            df = normalize_finmind_data(
                raw_df,
                stock_id
            )


            if df.empty:

                print(
                    f"⚠️ {stock_id} "
                    "清理後沒有有效資料"
                )

                no_update_count += 1

                continue


            newest = (
                df["date"].max()
            )


            if latest_market_date is None:

                latest_market_date = newest

            else:

                latest_market_date = max(
                    latest_market_date,
                    newest
                )


            all_new_data.append(
                df
            )


            success_count += 1


            print(
                f"✅ {stock_id} "
                f"新增 {len(df)} 筆"
            )


            time.sleep(
                REQUEST_SLEEP
            )


        except Exception as e:

            fail_count += 1


            print(
                f"❌ {stock_id}"
            )

            print(
                e
            )


            time.sleep(3)


    # ======================================================
    # Merge
    # ======================================================

    if all_new_data:

        new_df = pd.concat(
            all_new_data,
            ignore_index=True
        )


        if old_df.empty:

            merged = new_df.copy()

        else:

            merged = pd.concat(
                [
                    old_df,
                    new_df
                ],
                ignore_index=True
            )


    else:

        merged = old_df.copy()

        new_df = pd.DataFrame()


    # ======================================================
    # Clean Database
    # ======================================================

    if merged.empty:

        return {

            "success": False,

            "message":
                "FinMind 沒有任何可用資料"

        }


    merged["date"] = pd.to_datetime(
        merged["date"],
        errors="coerce"
    )


    merged["stock"] = (
        merged["stock"]
        .astype(str)
    )


    merged = (

        merged

        .dropna(
            subset=[
                "date",
                "stock"
            ]
        )

        .drop_duplicates(
            subset=[
                "date",
                "stock"
            ],
            keep="last"
        )

        .sort_values(
            [
                "stock",
                "date"
            ]
        )

        .reset_index(
            drop=True
        )

    )


    # ======================================================
    # Save
    # ======================================================

    DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    merged.to_csv(
        DATA_PATH,
        index=False,
        encoding="utf-8-sig"
    )


    newest_date = (
        merged["date"]
        .max()
    )


    current_pool_df = merged[
        merged["stock"].isin(
            STOCK_POOL
        )
    ]


    latest_stock_count = (

        current_pool_df[

            current_pool_df["date"]
            ==
            newest_date

        ]["stock"]

        .nunique()

    )


    # ======================================================
    # Result
    # ======================================================

    print()
    print("=" * 60)
    print("✅ FinMind Update Finished")
    print("=" * 60)


    print(
        "成功更新股票：",
        success_count
    )

    print(
        "無新增股票：",
        no_update_count
    )

    print(
        "失敗股票：",
        fail_count
    )

    print(
        "新增資料：",
        len(new_df)
    )

    print(
        "總資料筆數：",
        len(merged)
    )

    print(
        "最新交易日：",
        newest_date.date()
    )

    print(
        "最新交易日股票數：",
        latest_stock_count
    )

    print(
        "資料位置：",
        DATA_PATH
    )


    return {

        "success": True,

        "message": (
            f"✅ 更新完成 / "
            f"最新資料 {newest_date.date()} / "
            f"新增 {len(new_df)} 筆 / "
            f"最新交易日 {latest_stock_count} 檔"
        ),

        "date":
            newest_date.strftime(
                "%Y-%m-%d"
            ),

        "rows":
            len(merged),

        "new_rows":
            len(new_df),

        "success_count":
            success_count,

        "no_update_count":
            no_update_count,

        "fail_count":
            fail_count,

        "latest_stock_count":
            latest_stock_count

    }


# ==========================================================
# Debug
# ==========================================================

if __name__ == "__main__":

    result = (
        download_finmind_data()
    )

    print()
    print("API 回傳：")

    print(
        result
    )