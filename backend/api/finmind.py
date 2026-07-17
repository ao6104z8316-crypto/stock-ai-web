from FinMind.data import DataLoader

import pandas as pd

from pathlib import Path
from datetime import datetime, timedelta

from dotenv import load_dotenv

import os
import json
import time


# =====================================
# 載入環境變數
# =====================================

load_dotenv()

TOKEN = os.getenv("FINMIND_TOKEN")


# =====================================
# 股票池
# =====================================

with open(
    "models/stock_pool.json",
    "r",
    encoding="utf-8"
) as f:

    STOCK_POOL = json.load(f)


print(f"目前股票池數量：{len(STOCK_POOL)}")


# =====================================
# FinMind Login
# =====================================

api = DataLoader()

api.login_by_token(
    api_token=TOKEN
)


# =====================================
# 資料位置
# =====================================

DATA_PATH = Path(
    "data/merged/stock_data.csv"
)


# =====================================
# 取得最新日期
# =====================================

def get_start_date():

    if DATA_PATH.exists():

        old = pd.read_csv(DATA_PATH)

        old["date"] = pd.to_datetime(
            old["date"]
        )

        last_date = old["date"].max()

        print(
            f"目前資料最新日期：{last_date.date()}"
        )

        return (
            last_date +
            timedelta(days=1)
        ).strftime("%Y-%m-%d")

    else:

        print("第一次建立資料庫")

        return "2024-01-01"
    # =====================================
# FinMind下載主流程
# =====================================

def download_finmind_data():

    start_date = get_start_date()

    today = datetime.today().strftime("%Y-%m-%d")

    # 已是最新
    if start_date > today:

        return {
            "message": "資料已是最新，無需更新"
        }

    print("\n======================")
    print("開始更新 FinMind")
    print("======================")

    print(f"更新區間：{start_date} ~ {today}")

    all_data = []

    success_count = 0

    fail_count = 0

    latest_market_date = None

    # =========================
    # 逐股票下載
    # =========================

    for stock_id in STOCK_POOL:

        try:

            print(f"\n下載中：{stock_id}")

            df = api.taiwan_stock_daily(

                stock_id=stock_id,

                start_date=start_date,

                end_date=today

            )

            # Debug資訊
            print("資料筆數：", len(df))

            if len(df) > 0:

                print(df.head())

                newest = pd.to_datetime(df["date"]).max()

                if latest_market_date is None:

                    latest_market_date = newest

                else:

                    latest_market_date = max(
                        latest_market_date,
                        newest
                    )

            # 沒有新資料
            if len(df) == 0:

                print(f"⚪ {stock_id} 無新增資料")

                continue

            # 股票代號欄位統一
            if "stock_id" in df.columns:

                df = df.rename(
                    columns={
                        "stock_id": "stock"
                    }
                )

            all_data.append(df)

            success_count += 1

            print(
                f"✅ {stock_id} 新增 {len(df)} 筆"
            )

            # 避免API限制
            time.sleep(1)

        except Exception as e:

            fail_count += 1

            print(f"❌ {stock_id}")

            print(e)

            time.sleep(3)
    print("\n======================")
    print("下載完成")
    print("======================")

    print("成功股票：", success_count)
    print("失敗股票：", fail_count)

    if latest_market_date is not None:

        print(
            "FinMind 最新交易日：",
            latest_market_date.date()
        )

    # =========================
    # 完全沒有任何新增資料
    # =========================

    if len(all_data) == 0:

        if latest_market_date is None:

            return {

                "message":
                "FinMind 沒有提供任何新資料（可能已達 API 限制或尚未更新）"

            }

        return {

            "message":
            f"FinMind 最新資料日期為 {latest_market_date.date()}，目前沒有新的資料可更新"

        }

    # =========================
    # 合併所有股票
    # =========================

    new_df = pd.concat(

        all_data,

        ignore_index=True

    )

    keep_columns = [

        "date",
        "stock",
        "open",
        "max",
        "min",
        "close",
        "Trading_Volume"

    ]

    new_df = new_df[keep_columns].copy()

    new_df = new_df.rename(

        columns={

            "max": "high",

            "min": "low",

            "Trading_Volume": "volume"

        }

    )

    # =========================
    # 與舊資料合併
    # =========================

    if DATA_PATH.exists():

        old_df = pd.read_csv(DATA_PATH)

        merged = pd.concat(

            [

                old_df,

                new_df

            ],

            ignore_index=True

        )

    else:

        merged = new_df.copy()

    # =========================
    # 去除重複
    # =========================

    merged = (

        merged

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

    DATA_PATH.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    merged.to_csv(

        DATA_PATH,

        index=False,

        encoding="utf-8-sig"

    )

    newest_date = pd.to_datetime(

        merged["date"]

    ).max()

    print("\n======================")
    print("FinMind 更新完成")
    print("======================")

    print("最新日期：", newest_date.date())
    print("新增資料：", len(new_df))
    print("總資料筆數：", len(merged))

    return {

        "message":

        f"✅ 更新完成｜最新資料 {newest_date.date()}｜新增 {len(new_df)} 筆｜成功 {success_count} 檔"

    }


# =====================================
# Debug
# =====================================

if __name__ == "__main__":

    result = download_finmind_data()

    print("\nAPI 回傳：")

    print(result)