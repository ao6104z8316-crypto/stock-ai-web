import pandas as pd
import numpy as np


def create_features(df):
    """
    建立股票技術指標 Feature
    """

    print("🔧 建立 Features")

    # 日期排序（非常重要）
    df = df.sort_values(
        ["stock", "date"]
    ).copy()


    # =========================
    # 移動平均線
    # =========================

    df["ma5"] = (
        df.groupby("stock")["close"]
        .transform(
            lambda x: x.rolling(5).mean()
        )
    )


    df["ma20"] = (
        df.groupby("stock")["close"]
        .transform(
            lambda x: x.rolling(20).mean()
        )
    )


    df["ma60"] = (
        df.groupby("stock")["close"]
        .transform(
            lambda x: x.rolling(60).mean()
        )
    )


    # =========================
    # 均線多頭排列
    # =========================

    df["ma_trend"] = (
        (df["ma5"] > df["ma20"])
        &
        (df["ma20"] > df["ma60"])
    ).astype(int)


    # =========================
    # 紅 K
    # =========================

    df["green"] = (
        df["close"] > df["open"]
    ).astype(int)


    # =========================
    # 連續紅 K 天數
    # =========================

    def count_streak(x):

        result = []

        count = 0

        for value in x:

            if value == 1:
                count += 1
            else:
                count = 0

            result.append(count)

        return result


    df["green_streak"] = (
        df.groupby("stock")["green"]
        .transform(count_streak)
    )


    # =========================
    # 成交量均值
    # =========================

    df["vol_ma20"] = (
        df.groupby("stock")["volume"]
        .transform(
            lambda x: x.rolling(20).mean()
        )
    )


    # =========================
    # 成交量倍率
    # =========================

    df["volume_ratio"] = (
        df["volume"] /
        df["vol_ma20"]
    )


    # =========================
    # 漲停判斷（保留擴充）
    # =========================

    df["limit_up"] = (
        (
            df["close"] /
            df.groupby("stock")["close"]
            .shift(1)
        ) >= 1.095
    ).astype(int)


    # =========================
    # ATR 波動幅度
    # =========================

    prev_close = (
        df.groupby("stock")["close"]
        .shift(1)
    )


    tr1 = (
        df["high"] - df["low"]
    )

    tr2 = (
        abs(df["high"] - prev_close)
    )

    tr3 = (
        abs(df["low"] - prev_close)
    )


    df["TR"] = np.maximum.reduce(
        [tr1, tr2, tr3]
    )


    df["ATR"] = (
        df.groupby("stock")["TR"]
        .transform(
            lambda x: x.rolling(14).mean()
        )
    )


    # =========================
    # 波動率
    # =========================

    df["daily_return"] = (
        df.groupby("stock")["close"]
        .pct_change()
    )


    df["volatility"] = (
        df.groupby("stock")["daily_return"]
        .transform(
            lambda x: x.rolling(20).std()
        )
    )


    # 清理暫存欄位
    df.drop(
        columns=[
            "TR",
            "daily_return"
        ],
        inplace=True
    )


    print(
        "Feature 完成"
    )

    print(
        "目前欄位："
    )

    print(
        df.columns.tolist()
    )


    return df