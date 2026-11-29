
"""Purple Signal — estratégia consolidada v5 (Modificada).

Base: Refatorada com KDJ 21, RSI 14 com extremos 90/10, integração de Centro de Gravidade e Estocástico Dual. O Didi Index agora atua exclusivamente como filtro de confirmação de gatilho.
"""
from __future__ import annotations

from typing import Literal
import numpy as np
import pandas as pd


def calculate_wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def calculate_rsi(series: pd.Series, period: int = 2) -> pd.Series:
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
    ma_short = series.rolling(window=short, min_periods=short).mean()
    ma_mid = series.rolling(window=mid, min_periods=mid).mean()
    ma_long = series.rolling(window=long, min_periods=long).mean()

    di_fast = ma_short / ma_mid
    di_slow = ma_long / ma_mid
    return pd.DataFrame(
        {"DI_FAST": di_fast, "DI_SLOW": di_slow}, index=series.index
    )


def calculate_cog(series: pd.Series, period: int = 10) -> pd.Series:
    weights = np.arange(1, period + 1)

    def _cog(window: np.ndarray) -> float:
        denom = np.sum(window)
        if denom == 0:
            return 0.0
        num = np.sum(weights * window[::-1])
        return -num / denom

    return series.rolling(window=period, min_periods=period).apply(
        _cog, raw=True
    )


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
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

    cog_bull = curr["cog"] > curr["cog_signal"]
    cog_bear = curr["cog"] < curr["cog_signal"]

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

    if curr["rsi"] >= 90.0 or curr["rsi"] <= 10.0:
        return {
            "signal": "WAIT",
            "mode": "EXTREME_RSI_NO_KDJ_CROSS",
            "confidence": 0.0,
            "indicators": _format_metrics(curr),
        }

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

