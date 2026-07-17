import pandas as pd

from backend.strategy.features import add_features
from backend.strategy.signal import create_signal


df = pd.read_csv(
    "data/merged/stock_data.csv"
)


# 加入技術指標
df = add_features(df)


# 建立策略訊號
df = create_signal(df)


# 找出訊號
signals = df[
    df["signal"] == True
]


print("訊號數量：", len(signals))


print(
    signals[
        [
            "date",
            "stock",
            "close",
            "score",
            "green_streak",
            "volume_ratio"
        ]
    ]
    .tail(20)
)