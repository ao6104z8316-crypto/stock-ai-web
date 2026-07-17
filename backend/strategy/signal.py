def create_signal(
    df,
    green_days=3,
    volume_ratio=1.5,
    breakout_days=20,
    limit_days=10
):

    df = df.copy()

    # ====================
    # 連續紅K
    # ====================
    cond_green = (
        df["green_streak"]
        >= green_days
    )


    # ====================
    # 爆量
    # ====================
    cond_volume = (
        df["volume_ratio"]
        >= volume_ratio
    )


    # ====================
    # 突破前高
    # ====================
    previous_high = (
        df.groupby("stock")["high"]
        .transform(
            lambda x:
            x.shift(1)
             .rolling(breakout_days)
             .max()
        )
    )

    cond_breakout = (
        df["close"]
        > previous_high
    )


    # ====================
    # 近期漲停
    # ====================
    recent_limit = (
        df.groupby("stock")["limit_up"]
        .transform(
            lambda x:
            x.rolling(limit_days)
             .max()
        )
    )

    cond_limit = (
        recent_limit == 1
    )


    # ====================
    # MA 多頭排列
    # ====================
    cond_ma = (
        df["ma_trend"] == 1
    )


    # ====================
    # 波動率過濾
    # ====================
    cond_volatility = (
        df["volatility"] < 0.04
    )


    # ====================
    # 策略分數
    # ====================

    score = (
        cond_green.astype(int)
        +
        cond_volume.astype(int)
        +
        cond_breakout.astype(int) * 2
        +
        cond_limit.astype(int)
        +
        cond_ma.astype(int) * 2
        +
        cond_volatility.astype(int)
    )


    df["score"] = score


    df["signal"] = (
        score >= 5
    )


    return df