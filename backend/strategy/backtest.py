import numpy as np
import pandas as pd


def run_backtest(df):

    # 只取有訊號的資料
    signal_df = df[
        df["signal"] == True
    ]

    trades = []

    holding_days_list = []

    # 給 XGBoost 使用的資料
    ml_rows = []


    # ====================
    # 開始逐筆回測
    # ====================

    for _, row in signal_df.iterrows():

        stock_df = df[
            df["stock"] == row["stock"]
        ]

        # 後面20個交易日
        future = stock_df[
            stock_df["date"] > row["date"]
        ].head(20)


        # 沒有未來資料就跳過
        if len(future) == 0:
            continue


        # ====================
        # 進場
        # ====================

        entry_price = row["close"]


        # ATR停損
        stop_loss = (
            entry_price -
            row["ATR"] * 1.5
        )


        # 固定8%停利
        take_profit = (
            entry_price * 1.08
        )


        result = None

        holding_days = 20


        # ====================
        # 模擬每天走勢
        # ====================

        for day, (_, future_row) in enumerate(
            future.iterrows(),
            start=1
        ):


            # 先判斷停損
            if future_row["low"] <= stop_loss:

                result = (
                    stop_loss - entry_price
                ) / entry_price

                holding_days = day

                break


            # 再判斷停利
            if future_row["high"] >= take_profit:

                result = (
                    take_profit - entry_price
                ) / entry_price

                holding_days = day

                break


        # ====================
        # 20天後出場
        # ====================

        if result is None:

            result = (
                future.iloc[-1]["close"]
                - entry_price
            ) / entry_price


            holding_days = len(future)


        # 紀錄交易
        trades.append(result)


        holding_days_list.append(
            holding_days
        )


        # 給機器學習的資料
        ml_rows.append({

            "green_streak":
                row["green_streak"],

            "volume_ratio":
                row["volume_ratio"],

            "ATR":
                row["ATR"],

            "volatility":
                row["volatility"],


            # 持有天數
            "holding_days":
                holding_days,


            # 是否賺錢
            "target":
                int(result > 0)

        })