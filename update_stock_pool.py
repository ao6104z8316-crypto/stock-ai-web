import requests
import pandas as pd

from datetime import datetime
from dateutil.relativedelta import relativedelta
from pathlib import Path
import json
import time


# ==========================================
# 設定
# ==========================================

TOP_N = 80

SAVE_PATH = Path(
    "models/stock_pool.json"
)


# ==========================================
# 取得單月成交量資料
# ==========================================

def get_month_volume(date):

    url = (
        "https://www.twse.com.tw/"
        "rwd/zh/afterTrading/"
        "MI_INDEX"
    )


    params = {

        "date": date,
        "type": "ALL",
        "response": "json"

    }


    print(
        "下載：",
        date
    )


    try:

        res = requests.get(
            url,
            params=params,
            timeout=10
        )


        data = res.json()


        if (
            "tables" not in data
        ):

            return pd.DataFrame()


        tables = data["tables"]


        stock_table = None


        for table in tables:

            title = (
                table.get(
                    "title",
                    ""
                )
            )


            if (
                "每日收盤行情"
                in title
            ):

                stock_table = table
                break


        if stock_table is None:

            return pd.DataFrame()


        df = pd.DataFrame(
            stock_table["data"],
            columns=stock_table["fields"]
        )


        return df


    except Exception as e:

        print(
            "錯誤：",
            e
        )

        return pd.DataFrame()
    # ==========================================
# 取得最近幾個月成交量
# ==========================================

def get_recent_volume(months=3):

    all_data = []

    today = datetime.today()


    for i in range(months):

        target_date = (
            today -
            relativedelta(months=i)
        )

        date_str = target_date.strftime(
            "%Y%m%d"
        )


        df = get_month_volume(
            date_str
        )


        if len(df) > 0:

            all_data.append(df)


        # 避免請求太快
        time.sleep(2)


    if len(all_data) == 0:

        raise Exception(
            "無法取得成交量資料"
        )


    return pd.concat(
        all_data,
        ignore_index=True
    )


# ==========================================
# 計算前80大成交量股票
# ==========================================

def create_stock_pool():

    print("\n開始計算成交量排名")

    df = get_recent_volume()


    print(
        "取得資料筆數：",
        len(df)
    )


    # 股票代號欄位名稱可能不同
    stock_col = None


    for col in df.columns:

        if "證券代號" in col:

            stock_col = col
            break


    if stock_col is None:

        raise Exception(
            "找不到股票代號欄位"
        )


    # 成交股數欄位
    volume_col = None


    for col in df.columns:

        if "成交股數" in col:

            volume_col = col
            break


    if volume_col is None:

        raise Exception(
            "找不到成交量欄位"
        )


    # 整理資料格式
    df = df[
        [
            stock_col,
            volume_col
        ]
    ]


    df.columns = [
        "stock",
        "volume"
    ]


    # 去掉逗號
    df["volume"] = (
        df["volume"]
        .astype(str)
        .str.replace(",", "")
    )


    # 轉數字
    df["volume"] = pd.to_numeric(
        df["volume"],
        errors="coerce"
    )


    # 只保留4碼股票
    df = df[
        df["stock"]
        .astype(str)
        .str.match(r"^[1-9]\d{3}$")
    ]


    # 平均成交量排序
    ranking = (
        df
        .groupby("stock")["volume"]
        .mean()
        .sort_values(
            ascending=False
        )
    )


    top80 = (
        ranking
        .head(TOP_N)
        .index
        .tolist()
    )


    print("\n==========")
    print("成交量前80股票")
    print("==========")

    print(top80)


    # 儲存 JSON
    with open(
        SAVE_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            top80,
            f,
            ensure_ascii=False,
            indent=4
        )


    print("\n✅ 更新完成")
    print(
        "位置：",
        SAVE_PATH
    )


# ==========================================
# 主程式
# ==========================================

if __name__ == "__main__":

    create_stock_pool()