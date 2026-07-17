import pandas as pd
from pathlib import Path


# ==========================
# 資料夾設定
# ==========================

FINMIND_DIR = Path("data/finmind")
OUTPUT_DIR = Path("data/merged")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================
# 找最新日期資料夾
# ==========================

folders = [
    x for x in FINMIND_DIR.iterdir()
    if x.is_dir()
]


if len(folders) == 0:
    raise Exception("找不到 FinMind 資料夾")


latest_folder = sorted(folders)[-1]

print("使用資料夾：", latest_folder)


# ==========================
# 讀取所有股票 CSV
# ==========================

dfs = []


for file in latest_folder.glob("*.csv"):

    print("讀取：", file.name)

    df = pd.read_csv(file)

    # 股票代號
    stock_id = file.stem

    df["stock"] = stock_id


    # 欄位重新命名
    rename_map = {

        "max": "high",
        "min": "low",

        "Trading_Volume": "volume",
        "Trading_money": "money",

    }

    df.rename(
        columns=rename_map,
        inplace=True
    )


    # 保留需要欄位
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
        print(
            f"⚠️ {file.name} 缺少欄位:",
            missing
        )
        continue


    df = df[keep_columns]


    # 日期格式
    df["date"] = pd.to_datetime(
        df["date"]
    )


    # 數值格式
    number_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]


    for col in number_cols:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


    # 移除空值
    df.dropna(
        inplace=True
    )


    dfs.append(df)


    print(
        f"✅ {stock_id} 筆數:",
        len(df)
    )


# ==========================
# 合併
# ==========================

if len(dfs) == 0:
    raise Exception(
        "沒有任何有效資料"
    )


merged = pd.concat(
    dfs,
    ignore_index=True
)


merged.sort_values(
    [
        "stock",
        "date"
    ],
    inplace=True
)


output_file = (
    OUTPUT_DIR
    / "stock_data.csv"
)


merged.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)


print("\n====================")
print("🎉 合併完成")
print("====================")
print(
    "股票數：",
    merged["stock"].nunique()
)

print(
    "總筆數：",
    len(merged)
)

print(
    "輸出位置：",
    output_file
)