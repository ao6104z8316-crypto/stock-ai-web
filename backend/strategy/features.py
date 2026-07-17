import pandas as pd
import numpy as np


def add_features(df):

    df = df.copy()

    # 日期排序
    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values(
        ["stock", "date"]
    )

    # ====================
    # 移動平均線
    # ====================

    df["ma5"] = (
        df.groupby("stock")["close"]
        .transform(lambda x: x.rolling(5).mean())
    )

    df["ma20"] = (
        df.groupby("stock")["close"]
        .transform(lambda x: x.rolling(20).mean())
    )

    df["ma60"] = (
        df.groupby("stock")["close"]
        .transform(lambda x: x.rolling(60).mean())
    )

    # ====================
    # 多頭排列
    # ====================

    df["ma_trend"] = (
        (df["close"] > df["ma5"]) &
        (df["ma5"] > df["ma20"]) &
        (df["ma20"] > df["ma60"])
    ).astype(int)


    # ====================
    # 紅K
    # ====================

    df["green"] = (
        df["close"] > df["open"]
    )


    # 連續紅K天數
    df["green_streak"] = (
        df.groupby("stock")["green"]
        .transform(
            lambda x:
            x.groupby(
                (x != x.shift()).cumsum()
            ).cumcount() + 1
        )
    )


    # ====================
    # 成交量
    # ====================

    df["vol_ma20"] = (
        df.groupby("stock")["volume"]
        .transform(
            lambda x: x.rolling(20).mean()
        )
    )

    df["volume_ratio"] = (
        df["volume"] /
        df["vol_ma20"]
    )


    # ====================
    # 漲停
    # ====================

    previous_close = (
        df.groupby("stock")["close"]
        .shift(1)
    )

    df["limit_up"] = (
        df["close"] >=
        previous_close * 1.095
    )


    # ====================
    # ATR(14)
    # ====================

    high_low = (
        df["high"] -
        df["low"]
    )

    high_close = abs(
        df["high"] -
        previous_close
    )

    low_close = abs(
        df["low"] -
        previous_close
    )

    true_range = pd.concat(
        [
            high_low,
            high_close,
            low_close
        ],
        axis=1
    ).max(axis=1)


    df["ATR"] = (
        true_range
        .groupby(df["stock"])
        .transform(
            lambda x:
            x.rolling(14).mean()
        )
    )


    # ====================
    # 20日波動率
    # ====================

    df["volatility"] = (
        df.groupby("stock")["close"]
        .transform(
            lambda x:
            x.pct_change()
            .rolling(20)
            .std()
        )
    )


    return df