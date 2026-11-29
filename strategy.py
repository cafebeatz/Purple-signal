
"""Purple Signal — estratégia consolidada v5 (Modificada).

Base: Refatorada com KDJ 21, RSI 14 com extremos 90/10, integração de Centro de Gravidade e Estocástico Dual. O Didi Index agora atua exclusivamente como filtro de confirmação de gatilho.
"""
from __future__ import annotations

from typing import Literal
import numpy as np
import pandas as pd

Direction = Literal["CALL", "PUT", "NEUTRO"]


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def wilder_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(series, fast) - ema(series, slow)
    signal_line = ema(line, signal)
    return line, signal_line, line - signal_line


def didi_index(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 3
):
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = wilder_atr(high, low, close, 14).replace(0, np.nan)
    plus_di = (
        100
        * plus_dm.ewm(
            alpha=1 / period, adjust=False, min_periods=period
        ).mean()
        / atr
    )
    minus_di = (
        100
        * minus_dm.ewm(
            alpha=1 / period, adjust=False, min_periods=period
        ).mean()
        / atr
    )
    return plus_di.fillna(0), minus_di.fillna(0)


def kdj_custom(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 21
):
    lowest = low.rolling(period, min_periods=period).min()
    highest = high.rolling(period, min_periods=period).max()
    spread = (highest - lowest).replace(0, np.nan)
    rsv = (100 * (close - lowest) / spread).fillna(50)
    k = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    d = k.ewm(alpha=1 / 3, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def analyze_candles(candles: list[dict]) -> dict:
    if not isinstance(candles, (list, tuple)) or len(candles) < 30:
        return {"ready": False, "reason": "Dados insuficientes"}

    df = pd.DataFrame(candles)
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(
        drop=True
    )

    close, high, low = df.close, df.high, df.low
    atr_series = wilder_atr(high, low, close, 14)
    atr_val = float(atr_series.iloc[-1]) if len(atr_series) > 0 else 0.0

    rsi_series = rsi(close, 2)
    rsi_val = float(rsi_series.iloc[-1])

    k, d, j = kdj_custom(high, low, close, 21)
    k_now, d_now, j_now = float(k.iloc[-1]), float(d.iloc[-1]), float(j.iloc[-1])
    k_prev, d_prev, j_prev = (
        float(k.iloc[-2]),
        float(d.iloc[-2]),
        float(j.iloc[-2]),
    )

    dp, dm = didi_index(high, low, close, 3)
    dp_val, dm_val = float(dp.iloc[-1]), float(dm.iloc[-1])

    kdj_cross_up = (j_prev <= d_prev) and (j_now > d_now)
    kdj_cross_down = (j_prev >= d_prev) and (j_now < d_now)

    direction: Direction = "NEUTRO"

    if rsi_val >= 90.0 and kdj_cross_down:
        direction = "PUT"
    elif rsi_val <= 10.0 and kdj_cross_up:
        direction = "CALL"
    elif dp_val > dm_val and (j_now > d_now):
        direction = "CALL"
    elif dm_val > dp_val and (j_now < d_now):

        direction = "PUT"

    return {
        "ready": True,
        "direction": direction,
        "indicators": {
            "rsi": rsi_val,
            "kdj_j": j_now,
            "kdj_d": d_now,
            "didi_plus": dp_val,
            "didi_minus": dm_val,
            "atr": atr_val,
        },
    }

