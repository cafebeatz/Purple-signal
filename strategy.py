Ajustei o código para que o motor de análise da Purple Signal v5 exija a confluência estrita entre os extremos do RSI e os cruzamentos do KDJ.
Dessa forma, se o RSI estiver em sobrecompra (igual ou maior que 90) e o KDJ confirmar um cruzamento de baixa (linha J cruzando para baixo da linha AD), o sistema forçará uma ordem de venda (PUT). O inverso ocorre para compras, bloqueando entradas sem essa confirmação dupla para evitar operações contra a exaustão do mercado.
Aqui está a versão reescrita do arquivo strategy.py:
import numpy as np
import pandas as pd


def calculate_wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculates Wilder's Smoothing Average True Range (ATR)."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Wilder's RMA (alpha = 1 / period)
    atr = tr.ewm( alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def calculate_rsi(series: pd.Series, period: int = 2) -> pd.Series:
    """Calculates Wilder's RSI (default period 2 for extreme sensitivity)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1.0 / period, min_periods=period, adjust=False
    ).mean()
    avg_loss = loss.ewm(
        alpha=1.0 / period, min_periods=period, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def calculate_kdj(
    df: pd.DataFrame, k_period: int = 21, d_period: int = 3, j_smooth: int = 3
) -> pd.DataFrame:
    """Calculates KDJ indicator matching IQ Option / Polarium configuration (21, 3, 3)."""
    low_min = df["low"].rolling(window=k_period, min_periods=k_period).min()
    high_max = df["high"].rolling(window=k_period, min_periods=k_period).max()

    denom = (high_max - low_min).replace(0, np.nan)
    rsv = ((df["close"] - low_min) / denom) * 100.0
    rsv = rsv.fillna(50.0)

    k = rsv.ewm(alpha=1.0 / d_period, adjust=False).mean()
    d = k.ewm(alpha=1.0 / j_smooth, adjust=False).mean()
    j = 3.0 * k - 2.0 * d

    return pd.DataFrame({"K": k, "D": d, "J": j}, index=df.index)


def calculate_didi_index(
    series: pd.Series, short: int = 3, mid: int = 8, long: int = 20
) -> pd.DataFrame:
    """Calculates Didi Index (Agulhada) normalized by the 8-period moving average."""
    ma_short = series.rolling(window=short, min_periods=short).mean()
    ma_mid = series.rolling(window=mid, min_periods=mid).mean()
    ma_long = series.rolling(window=long, min_periods=long).mean()

    di_fast = ma_short / ma_mid
    di_slow = ma_long / ma_mid
    return pd.DataFrame(
        {"DI_FAST": di_fast, "DI_SLOW": di_slow}, index=series.index
    )


def calculate_cog(series: pd.Series, period: int = 10) -> pd.Series:
    """Calculates Ehlers' Center of Gravity (CoG) oscillator."""
    weights = np.arange(1, period + 1)

    def _cog(window: np.ndarray) -> float:
        denom = np.sum(window)
        if denom == 0:
            return 0.0
        # Reverse window so most recent price has weight 1
        num = np.sum(weights * window[::-1])
        return -num / denom

    return series.rolling(window=period, min_periods=period).apply(
        _cog, raw=True
    )


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculates Wilder's ADX to filter counter-trend entries."""
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where(
        (up_move > down_move) & (up_move > 0), up_move, 0.0
    )
    minus_dm = np.where(
        (down_move > up_move) & (down_move > 0), down_move, 0.0
    )

    atr = calculate_wilder_atr(df, period=period).replace(0, np.nan)
    plus_di = (
        100.0
        * pd.Series(plus_dm, index=df.index).ewm(
            alpha=1.0 / period, adjust=False
        ).mean()
        / atr
    )
    minus_di = (
        100.0
        * pd.Series(minus_dm, index=df.index).ewm(
            alpha=1.0 / period, adjust=False
        ).mean()
        / atr
    )

    dx = (
        100.0
        * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx.fillna(0.0)


def analyze_signal_v5(df: pd.DataFrame) -> dict:
    """Purple Signal v5 Core Strategy Engine.

    Enforces strict confluence between RSI extremes and KDJ J/D crossovers
    to prevent counter-momentum entries during overbought/oversold conditions.
    """
    if len(df) < 30:
        return {"signal": "WAIT", "mode": "INSUFFICIENT_DATA", "confidence": 0.0}

    df = df.copy()
    df["atr"] = calculate_wilder_atr(df, period=14)
    df["rsi"] = calculate_rsi(df["close"], period=2)
    kdj = calculate_kdj(df, k_period=21, d_period=3, j_smooth=3)
    df = pd.concat([df, kdj], axis=1)

    didi = calculate_didi_index(df["close"], short=3, mid=8, long=20)
    df = pd.concat([df, didi], axis=1)

    df["cog"] = calculate_cog(df["close"], period=10)
    df["cog_signal"] = df["cog"].shift(1)
    df["adx"] = calculate_adx(df, period=14)
    df["ema_21"] = df["close"].ewm(span=21, adjust=False).mean()

    curr = df.iloc[-1]
    prev = df.iloc[-2]

    # Volatility check via Wilder ATR
    candle_range = curr["high"] - curr["low"]
    if (
        pd.isna(curr["atr"])
        or curr["atr"] <= 0
        or candle_range < (curr["atr"] * 0.25)
    ):
        return {
            "signal": "WAIT",
            "mode": "LOW_VOLATILITY_ATR",
            "confidence": 0.0,
            "indicators": _format_metrics(curr),
        }

    # KDJ Crossover states (J line crossing D line; verified against K line alignment)
    kdj_cross_down = (
        (prev["J"] >= prev["D"])
        and (curr["J"] < curr["D"])
        and (curr["J"] < curr["K"])
    )
    kdj_cross_up = (
        (prev["J"] <= prev["D"])
        and (curr["J"] > curr["D"])
        and (curr["J"] > curr["K"])
    )

    # Didi Index Agulhada Triggers (Fast DI crossing 1.0 needle axis & Slow DI)
    didi_bull_trigger = (
        (prev["DI_FAST"] <= 1.0)
        and (curr["DI_FAST"] > 1.0)
        and (curr["DI_SLOW"] < 1.0)
    )
    didi_bear_trigger = (
        (prev["DI_FAST"] >= 1.0)
        and (curr["DI_FAST"] < 1.0)
        and (curr["DI_SLOW"] > 1.0)
    )

    # Center of Gravity (CoG) Turn Confirmation
    cog_bull = curr["cog"] > curr["cog_signal"]
    cog_bear = curr["cog"] < curr["cog_signal"]

    # 1. STRICT MEAN REVERSION CONFLUENCE (Overrides trend flow at extreme exhaustion)
    # Prevents buying into overbought exhaustion when KDJ turns down
    if curr["rsi"] >= 90.0 and kdj_cross_down:
        confidence = 85.0 + (5.0 if cog_bear else 0.0) + (
            5.0 if curr["close"] > curr["ema_21"] else 0.0
        )
        return {
            "signal": "PUT",
            "mode": "MEAN_REVERSION_STRICT",
            "confidence": min(confidence, 99.0),
            "indicators": _format_metrics(curr),
        }

    if curr["rsi"] <= 10.0 and kdj_cross_up:
        confidence = 85.0 + (5.0 if cog_bull else 0.0) + (
            5.0 if curr["close"] < curr["ema_21"] else 0.0
        )
        return {
            "signal": "CALL",
            "mode": "MEAN_REVERSION_STRICT",
            "confidence": min(confidence, 99.0),
            "indicators": _format_metrics(curr),
        }

    # Hard block against executing in the direction of an unconfirmed extreme
    if curr["rsi"] >= 90.0 or curr["rsi"] <= 10.0:
        return {
            "signal": "WAIT",
            "mode": "EXTREME_RSI_NO_KDJ_CROSS",
            "confidence": 0.0,
            "indicators": _format_metrics(curr),
        }

    # 2. FLOW / TREND CONTINUATION (Didi Index + CoG + KDJ Directional Alignment)
    # Requires minimum trend strength (ADX >= 20) and blocks counter-KDJ entries
    if curr["adx"] >= 20.0:
        if (
            didi_bull_trigger
            and cog_bull
            and (curr["J"] > curr["D"])
            and (curr["rsi"] < 75.0)
        ):
            return {
                "signal": "CALL",
                "mode": "DIDI_FLOW",
                "confidence": 82.0,
                "indicators": _format_metrics(curr),
            }

        if (
            didi_bear_trigger
            and cog_bear
            and (curr["J"] < curr["D"])
            and (curr["rsi"] > 25.0)
        ):
            return {
                "signal": "PUT",
                "mode": "DIDI_FLOW",
                "confidence": 82.0,
                "indicators": _format_metrics(curr),
            }

    return {
        "signal": "WAIT",
        "mode": "NO_CONFLUENCE",
        "confidence": 0.0,
        "indicators": _format_metrics(curr),
    }


def _format_metrics(row: pd.Series) -> dict:
    return {
        "rsi": round(float(row["rsi"]), 2),
        "kdj_k": round(float(row["K"]), 2),
        "kdj_d": round(float(row["D"]), 2),
        "kdj_j": round(float(row["J"]), 2),
        "didi_fast": round(float(row["DI_FAST"]), 4),
        "didi_slow": round(float(row["DI_SLOW"]), 4),
        "cog": round(float(row["cog"]), 4),
        "atr": round(float(row["atr"]), 6),
        "adx": round(float(row["adx"]), 2),
    }

