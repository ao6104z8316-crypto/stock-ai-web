import pandas as pd


def backtest(df, hold_days=5):
    """
    簡單回測：
    買進：signal=True 當天收盤
    賣出：持有 N 天後收盤
    """

    trades = []

    signals = df[df["signal"] == True]

    for idx, row in signals.iterrows():

        stock = row["stock"]
        buy_date = row["date"]
        buy_price = row["close"]

        stock_df = df[df["stock"] == stock].reset_index(drop=True)

        pos = stock_df[
            stock_df["date"] == buy_date
        ].index

        if len(pos) == 0:
            continue

        sell_index = pos[0] + hold_days

        if sell_index >= len(stock_df):
            continue

        sell_row = stock_df.iloc[sell_index]

        sell_price = sell_row["close"]

        profit = (
            sell_price - buy_price
        ) / buy_price


        trades.append({
            "stock": stock,
            "buy_date": buy_date,
            "buy_price": buy_price,

            "sell_date": sell_row["date"],
            "sell_price": sell_price,

            "return": profit
        })


    result = pd.DataFrame(trades)

    return result


if __name__ == "__main__":

    from backend.strategy.features import add_features
    from backend.strategy.signal import create_signal


    df = pd.read_csv(
        "data/merged/stock_data.csv",
        parse_dates=["date"]
    )

    df = add_features(df)

    df = create_signal(df)


    trades = backtest(
        df,
        hold_days=5
    )


    print("====== 回測結果 ======")

    print("交易次數：", len(trades))

    print(
        "勝率：",
        (trades["return"] > 0).mean()
    )

    print(
        "平均報酬：",
        trades["return"].mean()
    )

    print(
        "總報酬：",
        trades["return"].sum()
    )


    print()
    print(trades.tail())