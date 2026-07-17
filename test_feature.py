import pandas as pd

from backend.strategy.features import add_features


df = pd.read_csv(
    "data/merged/stock_data.csv"
)


df = add_features(df)


print(df.columns)

print(
    df[
        [
            "stock",
            "date",
            "close",
            "ma5",
            "ma20",
            "ATR",
            "volume_ratio",
            "volatility"
        ]
    ].tail(10)
)