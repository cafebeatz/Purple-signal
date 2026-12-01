"""Purple Signal — estratégia consolidada v5 (Modificada).

Base: Refatorada com KDJ 21, RSI 14 com extremos 90/10, integração de Centro de Gravidade e Estocástico Dual. O Didi Index agora atua exclusivamente como filtro de confirmação de gatilho. """
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd



def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(series, fast) - ema(series, slow)
    signal_line = ema(line, signal)
    return line, signal_line, line - signal_line


def didi_index(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    return plus_di.fillna(0), minus_di.fillna(0)


def kdj_custom(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 21):
    lowest = low.rolling(period, min_periods=period).min()
    highest = high.rolling(period, min_periods=period).max()
    spread = (highest - lowest).replace(0, np.nan)
    rsv = (100 * (close - lowest) / spread).fillna(50)
    k = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    d = k.ewm(alpha=1 / 3, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def dual_stochastic(df: pd.DataFrame, fast_p: int = 5, slow_p: int = 21):
    low_fast = df.low.rolling(fast_p, min_periods=fast_p).min()
    high_fast = df.high.rolling(fast_p, min_periods=fast_p).max()
    spread_fast = (high_fast - low_fast).replace(0, np.nan)
    fast_k = (100 * (df.close - low_fast) / spread_fast).fillna(50).rolling(3).mean()

    low_slow = df.low.rolling(slow_p, min_periods=slow_p).min()
    high_slow = df.high.rolling(slow_p, min_periods=slow_p).max()
    spread_slow = (high_slow - low_slow).replace(0, np.nan)
    slow_k = (100 * (df.close - low_slow) / spread_slow).fillna(50).rolling(3).mean()
    
    return fast_k, slow_k


def center_of_gravity(series: pd.Series, period: int = 10) -> pd.Series:
    weights = np.arange(1, period + 1)
    return -series.rolling(period).apply(lambda w: np.dot(w[::-1], weights) / w.sum(), raw=True).fillna(0)


def _estimated_flow(df: pd.DataFrame, window: int = 12) -> float:
    spread = (df.high - df.low).replace(0, np.nan)
    pressure = ((df.close - df.open) / spread).clip(-1, 1).fillna(0)
    volume = pd.to_numeric(
        df.get("volume", pd.Series(0, index=df.index)),
        errors="coerce",
    ).fillna(0).clip(lower=0)
    weights = volume.tail(window)
    values = pressure.tail(window)
    if float(weights.sum()) <= 0:
        return float(values.mean())
    return float((values * weights).sum() / weights.sum())


def _hidden_structure_confluence(
    df: pd.DataFrame, direction: str, atr_value: float
) -> tuple[int, str]:
    if len(df) < 12 or not np.isfinite(atr_value) or atr_value <= 0:
        return 0, "NONE"

    highs = df.high.astype(float).to_numpy()
    lows = df.low.astype(float).to_numpy()
    piv_hi, piv_lo = [], []

    for i in range(max(2, len(df) - 45), len(df) - 2):
        if highs[i] >= max(highs[i - 2:i]) and highs[i] > max(highs[i + 1:i + 3]):
            piv_hi.append(highs[i])
        if lows[i] <= min(lows[i - 2:i]) and lows[i] < min(lows[i + 1:i + 3]):
            piv_lo.append(lows[i])

    price = float(df.close.iloc[-1])
    tolerance = max(atr_value * 0.35, abs(price) * 0.00005)
    near_support = bool(
        piv_lo and min(abs(price - x) for x in piv_lo[-8:]) <= tolerance
    )
    near_resistance = bool(
        piv_hi and min(abs(price - x) for x in piv_hi[-8:]) <= tolerance
    )
    prior_high = max(piv_hi[-8:]) if piv_hi else None
    prior_low = min(piv_lo[-8:]) if piv_lo else None
    last = df.iloc[-1]
    avg_vol = (
        float(pd.to_numeric(df.volume, errors="coerce").fillna(0).tail(20).mean())
        if "volume" in df else 0
    )
    vol = float(last.get("volume", 0) or 0)
    breakout_up = (
        prior_high is not None
        and price > prior_high + tolerance * 0.15
        and (avg_vol <= 0 or vol >= avg_vol * 1.15)
    )
    breakout_down = (
        prior_low is not None
        and price < prior_low - tolerance * 0.15
        and (avg_vol <= 0 or vol >= avg_vol * 1.15)
    )

    if direction == "CALL":
        if near_support or breakout_up:
            return 8, "SUPPORT_OR_BREAKOUT"
        if near_resistance:
            return -8, "RESISTANCE"
    elif direction == "PUT":
        if near_resistance or breakout_down:
            return 8, "RESISTANCE_OR_BREAKDOWN"
        if near_support:
            return -8, "SUPPORT"
    return 0, "NONE"


def _market_structure_analysis(df: pd.DataFrame, atr_value: float) -> dict:
    empty = {
        "direction": "NEUTRO", "structure": "INDEFINIDA",
        "higher_high": False, "higher_low": False,
        "lower_high": False, "lower_low": False,
        "last_swing_high": 0.0, "last_swing_low": 0.0,
        "breakout": "NONE",
    }
    if len(df) < 12 or not np.isfinite(atr_value) or atr_value <= 0:
        return empty

    highs = df.high.astype(float).to_numpy()
    lows = df.low.astype(float).to_numpy()
    pivot_highs, pivot_lows = [], []
    for idx in range(max(2, len(df) - 80), len(df) - 2):
        if highs[idx] >= max(highs[idx - 2:idx]) and highs[idx] > max(highs[idx + 1:idx + 3]):
            pivot_highs.append((idx, float(highs[idx])))
        if lows[idx] <= min(lows[idx - 2:idx]) and lows[idx] < min(lows[idx + 1:idx + 3]):
            pivot_lows.append((idx, float(lows[idx])))

    tolerance = max(atr_value * 0.08, abs(float(df.close.iloc[-1])) * 0.00001)
    hh = lh = hl = ll = False
    if len(pivot_highs) >= 2:
        hh = pivot_highs[-1][1] > pivot_highs[-2][1] + tolerance
        lh = pivot_highs[-1][1] < pivot_highs[-2][1] - tolerance
    if len(pivot_lows) >= 2:
        hl = pivot_lows[-1][1] > pivot_lows[-2][1] + tolerance
        ll = pivot_lows[-1][1] < pivot_lows[-2][1] - tolerance

    price = float(df.close.iloc[-1])
    last_high = pivot_highs[-1][1] if pivot_highs else 0.0
    last_low = pivot_lows[-1][1] if pivot_lows else 0.0
    breakout = "NONE"
    if last_high and price > last_high + tolerance:
        breakout = "BULLISH_BOS"
    elif last_low and price < last_low - tolerance:
        breakout = "BEARISH_BOS"

    if hh and hl:
        direction, structure = "CALL", "TOPO_E_FUNDO_ASCENDENTES"
    elif lh and ll:
        direction, structure = "PUT", "TOPO_E_FUNDO_DESCENDENTES"
    elif breakout == "BULLISH_BOS":
        direction, structure = "CALL", "QUEBRA_DE_ESTRUTURA_ALTA"
    elif breakout == "BEARISH_BOS":
        direction, structure = "PUT", "QUEBRA_DE_ESTRUTURA_BAIXA"
    elif hh or hl:
        direction, structure = "NEUTRO", "ESTRUTURA_PARCIALMENTE_ALTISTA"
    elif lh or ll:
        direction, structure = "NEUTRO", "ESTRUTURA_PARCIALMENTE_BAIXISTA"
    else:
        direction, structure = "NEUTRO", "INDEFINIDA"

    return {
        "direction": direction, "structure": structure,
        "higher_high": bool(hh), "higher_low": bool(hl),
        "lower_high": bool(lh), "lower_low": bool(ll),
        "last_swing_high": round(last_high, 8),
        "last_swing_low": round(last_low, 8),
        "breakout": breakout,
    }


def _pullback_analysis(
    df: pd.DataFrame, trend_direction: str, ema21_value: float,
    atr_value: float, fib_zone: str,
    bullish_reversal: bool, bearish_reversal: bool,
) -> dict:
    result = {"detected": False, "direction": "NEUTRO", "zone": "NONE", "strength": 0}
    if len(df) < 5 or atr_value <= 0 or trend_direction not in ("CALL", "PUT"):
        return result

    recent = df.tail(5)
    price = float(df.close.iloc[-1])
    previous_close = float(df.close.iloc[-2])
    tolerance = atr_value * 0.45

    if trend_direction == "CALL":
        extreme = float(recent.low.min())
        ema_retest = abs(extreme - ema21_value) <= tolerance
        reversal = bullish_reversal and price > previous_close
    else:
        extreme = float(recent.high.max())
        ema_retest = abs(extreme - ema21_value) <= tolerance
        reversal = bearish_reversal and price < previous_close

    fib_retest = fib_zone in ("38.2", "50.0", "61.8")
    zone = (
        "EMA21_FIBONACCI" if ema_retest and fib_retest else
        "EMA21" if ema_retest else
        "FIBONACCI" if fib_retest else
        "NONE"
    )
    detected = zone != "NONE" and reversal
    if detected:
        strength = 55 + (20 if ema_retest else 0) + (15 if fib_retest else 0)
        return {
            "detected": True, "direction": trend_direction,
            "zone": zone, "strength": min(100, strength),
        }
    result["zone"] = zone
    return result


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_sm = plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    minus_sm = minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = (100 * plus_sm / atr.replace(0, np.nan)).fillna(0)
    minus_di = (100 * minus_sm / atr.replace(0, np.nan)).fillna(0)
    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    ).fillna(0)
    adx = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().fillna(0)
    return adx, plus_di, minus_di, atr


def _flow_diagnostics(
    df: pd.DataFrame, atr_value: float, window: int = 20
) -> dict:
    recent = df.tail(window).copy()
    spread = (recent.high - recent.low).replace(0, np.nan)
    body_ratio = (
        (recent.close - recent.open).abs() / spread
    ).clip(0, 1).fillna(0)
    candle_top = recent[["open", "close"]].max(axis=1)
    candle_bottom = recent[["open", "close"]].min(axis=1)
    upper_wick_ratio = ((recent.high - candle_top) / spread).clip(0, 1).fillna(0)
    lower_wick_ratio = ((candle_bottom - recent.low) / spread).clip(0, 1).fillna(0)
    wick_rejection = (lower_wick_ratio - upper_wick_ratio).clip(-1, 1)
    volume = pd.to_numeric(
        recent.get("volume", pd.Series(0, index=recent.index)),
        errors="coerce",
    ).fillna(0).clip(lower=0)

    vol_ref = float(volume.median()) if len(volume) else 0.0
    last_vol = float(volume.iloc[-1]) if len(volume) else 0.0
    last_body = float(body_ratio.iloc[-1]) if len(body_ratio) else 0.0
    volume_ratio = last_vol / vol_ref if vol_ref > 0 else 0.0
    absorption = bool(vol_ref > 0 and volume_ratio >= 1.5 and last_body <= 0.30)
    last_range = (
        float(spread.iloc[-1])
        if len(spread) and pd.notna(spread.iloc[-1]) else 0.0
    )
    displacement_atr = last_range / atr_value if atr_value > 0 else 0.0
    impact = (
        (last_range / atr_value) / max(volume_ratio, 0.25)
        if atr_value > 0 else 0.0
    )

    last_signed_body = (
        float((recent.close.iloc[-1] - recent.open.iloc[-1]) / spread.iloc[-1])
        if len(recent) and pd.notna(spread.iloc[-1]) else 0.0
    )
    last_upper = float(upper_wick_ratio.iloc[-1]) if len(upper_wick_ratio) else 0.0
    last_lower = float(lower_wick_ratio.iloc[-1]) if len(lower_wick_ratio) else 0.0
    buyer_strength = min(100, max(0, int(max(last_signed_body, 0.0) * 70 + last_lower * 30)))
    seller_strength = min(100, max(0, int(max(-last_signed_body, 0.0) * 70 + last_upper * 30)))
    if buyer_strength - seller_strength >= 15:
        candle_strength_direction, candle_strength_label = "CALL", "FORCA_COMPRADORA"
    elif seller_strength - buyer_strength >= 15:
        candle_strength_direction, candle_strength_label = "PUT", "FORCA_VENDEDORA"
    elif last_lower - last_upper >= 0.20:
        candle_strength_direction, candle_strength_label = "CALL", "REJEICAO_COMPRADORA"
    elif last_upper - last_lower >= 0.20:
        candle_strength_direction, candle_strength_label = "PUT", "REJEICAO_VENDEDORA"
    else:
        candle_strength_direction, candle_strength_label = "NEUTRO", "EQUILIBRIO"

    return {
        "absorption_detected": absorption,
        "absorption_strength": round(
            min(100.0, volume_ratio * (1 - last_body) * 35), 1
        ),
        "volume_ratio": round(volume_ratio, 2),
        "candle_body_ratio": round(last_body, 3),
        "candle_upper_wick_ratio": round(float(upper_wick_ratio.iloc[-1]), 3) if len(upper_wick_ratio) else 0.0,
        "candle_lower_wick_ratio": round(float(lower_wick_ratio.iloc[-1]), 3) if len(lower_wick_ratio) else 0.0,
        "candle_wick_rejection": round(float(wick_rejection.iloc[-1]), 3) if len(wick_rejection) else 0.0,
        "candle_strength_direction": candle_strength_direction,
        "candle_strength_label": candle_strength_label,
        "buyer_strength_score": buyer_strength,
        "seller_strength_score": seller_strength,
        "price_impact_estimate": round(impact, 3),
        "displacement_atr": round(displacement_atr, 3),
    }


def _flow_components(df: pd.DataFrame, window: int = 12) -> dict:
    recent = df.tail(window).copy()
    spread = (recent.high - recent.low).replace(0, np.nan)
    body_pressure = (
        (recent.close - recent.open) / spread
    ).clip(-1, 1).fillna(0.0)

    candle_top = recent[["open", "close"]].max(axis=1)
    candle_bottom = recent[["open", "close"]].min(axis=1)
    upper_wick = ((recent.high - candle_top) / spread).clip(0, 1).fillna(0.0)
    lower_wick = ((candle_bottom - recent.low) / spread).clip(0, 1).fillna(0.0)
    wick_pressure = (lower_wick - upper_wick).clip(-1, 1)
    candle_pressure = (0.70 * body_pressure + 0.30 * wick_pressure).clip(-1, 1)

    volume = pd.to_numeric(
        recent.get("volume", pd.Series(0.0, index=recent.index)),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)

    candle_body_flow = float(body_pressure.mean()) if len(body_pressure) else 0.0
    candle_wick_flow = float(wick_pressure.mean()) if len(wick_pressure) else 0.0
    candle_flow = float(candle_pressure.mean()) if len(candle_pressure) else 0.0

    volume_available = float(volume.sum()) > 0
    if volume_available:
        candle_volume_flow = float(
            (candle_pressure * volume).sum() / volume.sum()
        )
    else:
        candle_volume_flow = candle_flow

    close_change = recent.close.diff().fillna(0.0)
    path = float(close_change.abs().sum())
    market_flow = float(close_change.sum() / path) if path > 0 else 0.0

    bar_direction = np.sign(close_change)
    signed_volume = float((bar_direction * volume).sum())
    market_volume_flow = (
        signed_volume / float(volume.sum())
        if volume_available else market_flow
    )

    values = {
        "market_flow": float(np.clip(market_flow, -1.0, 1.0)),
        "candle_flow": float(np.clip(candle_flow, -1.0, 1.0)),
        "candle_body_flow": float(np.clip(candle_body_flow, -1.0, 1.0)),
        "candle_wick_flow": float(np.clip(candle_wick_flow, -1.0, 1.0)),
        "candle_volume_flow": float(np.clip(candle_volume_flow, -1.0, 1.0)),
        "market_volume_flow": float(np.clip(market_volume_flow, -1.0, 1.0)),
    }

    active_values = (
        [
            values["market_flow"],
            values["candle_flow"],
            values["candle_volume_flow"],
            values["market_volume_flow"],
        ]
        if volume_available
        else [values["market_flow"], values["candle_flow"]]
    )

    directional_votes = [
        "CALL" if value >= 0.08 else
        "PUT" if value <= -0.08 else
        "NEUTRO"
        for value in active_values
    ]
    bullish = directional_votes.count("CALL")
    bearish = directional_votes.count("PUT")
    majority = len(directional_votes) // 2 + 1

    direction = (
        "CALL" if bullish >= majority else
        "PUT" if bearish >= majority else
        "NEUTRO"
    )
    composite = float(np.mean(active_values)) if active_values else 0.0
    strength = min(100, int(abs(composite) * 100))

    return {
        **values,
        "direction": direction,
        "directional_votes": directional_votes,
        "active_vote_count": len(directional_votes),
        "volume_available": volume_available,
        "pressure": composite,
        "strength": strength,
        "bullish_votes": bullish,
        "bearish_votes": bearish,
    }


def _trend_component(
    close: pd.Series, atr_value: float, window: int = 20
) -> dict:
    values = close.tail(window).astype(float).to_numpy()
    if len(values) < window or not np.isfinite(atr_value) or atr_value <= 0:
        return {"direction": "NEUTRO", "slope_atr": 0.0, "strength": 0}

    x = np.arange(len(values), dtype=float)
    slope = float(np.polyfit(x, values, 1)[0])
    normalized = slope / atr_value
    direction = (
        "CALL" if normalized >= 0.015 else
        "PUT" if normalized <= -0.015 else
        "NEUTRO"
    )
    return {
        "direction": direction,
        "slope_atr": normalized,
        "strength": min(100, int(abs(normalized) * 100)),
    }


def _advanced_structure_v5(df: pd.DataFrame, atr_value: float) -> dict:
    empty = {
        "price_action_pattern": "NONE", "price_action_direction": "NEUTRO",
        "bos_choch": "NONE", "smc_structure_direction": "NEUTRO",
        "liquidity_sweep": "NONE", "liquidity_sweep_direction": "NEUTRO",
        "sweep_level": 0.0, "order_block": "NONE",
        "order_block_low": 0.0, "order_block_high": 0.0,
        "order_block_direction": "NEUTRO", "fvg": "NONE",
        "fvg_low": 0.0, "fvg_high": 0.0, "fvg_direction": "NEUTRO",
        "smc_score_call": 0, "smc_score_put": 0, "smc_score": 0,
        "smc_confluence": "NEUTRO",
    }
    if len(df) < 20 or not np.isfinite(atr_value) or atr_value <= 0:
        return empty

    o = df.open.astype(float).to_numpy()
    h = df.high.astype(float).to_numpy()
    l = df.low.astype(float).to_numpy()
    c = df.close.astype(float).to_numpy()
    n = len(df)
    last, prev = n - 1, n - 2
    tol = max(atr_value * 0.04, abs(c[last]) * 1e-7)

    ph, pl = [], []
    for k in range(max(2, n - 90), n - 2):
        if h[k] >= max(h[k-2:k]) and h[k] > max(h[k+1:k+3]):
            ph.append((k, h[k]))
        if l[k] <= min(l[k-2:k]) and l[k] < min(l[k+1:k+3]):
            pl.append((k, l[k]))
    last_hi = ph[-1][1] if ph else None
    last_lo = pl[-1][1] if pl else None

    out = dict(empty)
    body = abs(c[last] - o[last])
    rng = max(h[last] - l[last], 1e-12)
    upper = h[last] - max(o[last], c[last])
    lower = min(o[last], c[last]) - l[last]
    prev_body_low, prev_body_high = min(o[prev], c[prev]), max(o[prev], c[prev])
    if c[last] > o[last] and c[prev] < o[prev] and min(o[last], c[last]) <= prev_body_low and max(o[last], c[last]) >= prev_body_high:
        out["price_action_pattern"], out["price_action_direction"] = "BULLISH_ENGULFING", "CALL"
    elif c[last] < o[last] and c[prev] > o[prev] and min(o[last], c[last]) <= prev_body_low and max(o[last], c[last]) >= prev_body_high:
        out["price_action_pattern"], out["price_action_direction"] = "BEARISH_ENGULFING", "PUT"
    elif lower / rng >= 0.58 and body / rng <= 0.35 and c[last] >= o[last]:
        out["price_action_pattern"], out["price_action_direction"] = "BULLISH_PIN_BAR", "CALL"
    elif upper / rng >= 0.58 and body / rng <= 0.35 and c[last] <= o[last]:
        out["price_action_pattern"], out["price_action_direction"] = "BEARISH_PIN_BAR", "PUT"
    elif (h[prev] - l[prev]) < (h[prev-1] - l[prev-1]) and c[last] > h[prev]:
        out["price_action_pattern"], out["price_action_direction"] = "INSIDE_BAR_BREAK_UP", "CALL"
    elif (h[prev] - l[prev]) < (h[prev-1] - l[prev-1]) and c[last] < l[prev]:
        out["price_action_pattern"], out["price_action_direction"] = "INSIDE_BAR_BREAK_DOWN", "PUT"

    bullish_structure = len(ph) >= 2 and len(pl) >= 2 and ph[-1][1] > ph[-2][1] + tol and pl[-1][1] > pl[-2][1] + tol
    bearish_structure = len(ph) >= 2 and len(pl) >= 2 and ph[-1][1] < ph[-2][1] - tol and pl[-1][1] < pl[-2][1] - tol
    if last_hi is not None and c[last] > last_hi + tol:
        out["bos_choch"] = "BULLISH_CHOCH" if bearish_structure else "BULLISH_BOS"
        out["smc_structure_direction"] = "CALL"
    elif last_lo is not None and c[last] < last_lo - tol:
        out["bos_choch"] = "BEARISH_CHOCH" if bullish_structure else "BEARISH_BOS"
        out["smc_structure_direction"] = "PUT"

    if last_hi is not None and h[last] > last_hi + tol and c[last] < last_hi:
        out["liquidity_sweep"], out["liquidity_sweep_direction"] = "BUY_SIDE_SWEEP", "PUT"
        out["sweep_level"] = float(last_hi)
    elif last_lo is not None and l[last] < last_lo - tol and c[last] > last_lo:
        out["liquidity_sweep"], out["liquidity_sweep_direction"] = "SELL_SIDE_SWEEP", "CALL"
        out["sweep_level"] = float(last_lo)

    if l[last] > h[last-2] + tol:
        out["fvg"], out["fvg_low"], out["fvg_high"], out["fvg_direction"] = "BULLISH_FVG", float(h[last-2]), float(l[last]), "CALL"
    elif h[last] < l[last-2] - tol:
        out["fvg"], out["fvg_low"], out["fvg_high"], out["fvg_direction"] = "BEARISH_FVG", float(h[last]), float(l[last-2]), "PUT"

    search_start = max(1, last - 8)
    for k in range(last - 1, search_start - 1, -1):
        displacement = abs(c[last] - c[k])
        if displacement < atr_value * 1.0:
            continue
        if c[last] > c[k] and c[k] < o[k]:
            out["order_block"], out["order_block_direction"] = "BULLISH_ORDER_BLOCK", "CALL"
            out["order_block_low"], out["order_block_high"] = float(l[k]), float(h[k])
            break
        if c[last] < c[k] and c[k] > o[k]:
            out["order_block"], out["order_block_direction"] = "BEARISH_ORDER_BLOCK", "PUT"
            out["order_block_low"], out["order_block_high"] = float(l[k]), float(h[k])
            break

    scores = {"CALL": 0, "PUT": 0}
    for key, weight in (("price_action_direction", 2), ("smc_structure_direction", 3),
                        ("liquidity_sweep_direction", 3), ("order_block_direction", 1),
                        ("fvg_direction", 1)):
        side = out[key]
        if side in scores:
            scores[side] += weight
    out["smc_score_call"], out["smc_score_put"] = scores["CALL"], scores["PUT"]
    out["smc_score"] = scores["CALL"] - scores["PUT"]
    out["smc_confluence"] = "CALL" if scores["CALL"] >= scores["PUT"] + 2 else "PUT" if scores["PUT"] >= scores["CALL"] + 2 else "NEUTRO"
    return out


Direction = Literal["CALL", "PUT", "NEUTRO"]



def _independent_strategy_modules(df: pd.DataFrame) -> dict:
    """Calcula setups independentes em paralelo, inicialmente em modo observação.

    Cada módulo retorna sua própria direção. Não soma votos de estratégias
    correlacionadas nem altera o sinal operacional legado nesta fase de teste.
    """
    neutral = {"direction": "NEUTRO", "active": False}
    empty = {
        "liquidity_sweep_rsi_kdj": dict(neutral),
        "order_block_fvg": dict(neutral),
        "bos": dict(neutral),
        "ema_9_21": dict(neutral),
        "adx_dmi": dict(neutral),
        "macd": dict(neutral),
    }
    if len(df) < 102:
        return empty

    close, high, low = df.close, df.high, df.low
    opn = df.open
    rsi_series = rsi(close, 14)
    _, _, j_series = kdj_custom(high, low, close, 21)
    ema9_series, ema21_series = ema(close, 9), ema(close, 21)
    adx_series, plus_di, minus_di, atr_series = _adx(high, low, close, 14)
    macd_line, macd_signal, macd_hist = macd(close)
    atr_value = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else 0.0
    structure = _advanced_structure_v5(df, atr_value)

    rsi_now, rsi_prev = float(rsi_series.iloc[-1]), float(rsi_series.iloc[-2])
    j_now, j_prev = float(j_series.iloc[-1]), float(j_series.iloc[-2])
    rsi_up, rsi_down = rsi_now > rsi_prev, rsi_now < rsi_prev
    j_up, j_down = j_now > j_prev, j_now < j_prev

    # 1) Reversão: sweep + RSI saindo de extremo 90/10 + linha J apontando.
    recent_rsi = rsi_series.tail(6)
    call_exhaustion = float(recent_rsi.min()) <= 10.0
    put_exhaustion = float(recent_rsi.max()) >= 90.0
    sweep_side = structure["liquidity_sweep_direction"]
    reversal_side = "NEUTRO"
    if sweep_side == "CALL" and call_exhaustion and rsi_up and j_up:
        reversal_side = "CALL"
    elif sweep_side == "PUT" and put_exhaustion and rsi_down and j_down:
        reversal_side = "PUT"
    empty["liquidity_sweep_rsi_kdj"] = {
        "direction": reversal_side, "active": reversal_side != "NEUTRO",
        "liquidity_sweep": structure["liquidity_sweep"],
        "rsi": round(rsi_now, 2), "rsi_direction": "UP" if rsi_up else "DOWN" if rsi_down else "FLAT",
        "rsi_exhaustion_call": bool(call_exhaustion),
        "rsi_exhaustion_put": bool(put_exhaustion),
        "kdj_j": round(j_now, 2), "j_direction": "UP" if j_up else "DOWN" if j_down else "FLAT",
    }

    # 2) Zonas: OB e FVG na mesma direção, próximas/sobrepostas e retestadas.
    ob_side, fvg_side = structure["order_block_direction"], structure["fvg_direction"]
    ob_low, ob_high = float(structure["order_block_low"]), float(structure["order_block_high"])
    fvg_low, fvg_high = float(structure["fvg_low"]), float(structure["fvg_high"])
    last_low, last_high = float(low.iloc[-1]), float(high.iloc[-1])
    same_side = ob_side == fvg_side and ob_side in ("CALL", "PUT")
    zone_gap = max(0.0, max(ob_low, fvg_low) - min(ob_high, fvg_high))
    zones_near = atr_value > 0 and zone_gap <= atr_value * 0.35
    retest = (
        last_low <= max(ob_high, fvg_high) and last_high >= min(ob_low, fvg_low)
    ) if same_side else False
    bullish_reaction = float(close.iloc[-1]) > float(opn.iloc[-1])
    bearish_reaction = float(close.iloc[-1]) < float(opn.iloc[-1])
    ob_fvg_side = "NEUTRO"
    if same_side and zones_near and retest:
        if ob_side == "CALL" and bullish_reaction:
            ob_fvg_side = "CALL"
        elif ob_side == "PUT" and bearish_reaction:
            ob_fvg_side = "PUT"
    empty["order_block_fvg"] = {
        "direction": ob_fvg_side, "active": ob_fvg_side != "NEUTRO",
        "order_block": structure["order_block"], "fvg": structure["fvg"],
        "zones_near": bool(zones_near), "retest": bool(retest),
    }

    # 3) BOS puro: rompimento confirmado por candle de deslocamento.
    candle_range = max(float(high.iloc[-1]) - float(low.iloc[-1]), 1e-12)
    body_ratio = abs(float(close.iloc[-1]) - float(opn.iloc[-1])) / candle_range
    bos_side = structure["smc_structure_direction"]
    impulse = atr_value > 0 and candle_range >= atr_value * 1.10 and body_ratio >= 0.55
    bos_signal = bos_side if impulse and structure["bos_choch"].endswith("_BOS") else "NEUTRO"
    empty["bos"] = {
        "direction": bos_signal, "active": bos_signal != "NEUTRO",
        "structure": structure["bos_choch"], "impulse": bool(impulse),
        "body_ratio": round(body_ratio, 3),
    }

    # 4) Tendência pelas EMAs 9/21, sem usar MACD como porteiro.
    e9_now, e21_now = float(ema9_series.iloc[-1]), float(ema21_series.iloc[-1])
    e9_prev, e21_prev = float(ema9_series.iloc[-2]), float(ema21_series.iloc[-2])
    ema_side = "CALL" if e9_now > e21_now and e9_now > e9_prev and e21_now >= e21_prev else (
        "PUT" if e9_now < e21_now and e9_now < e9_prev and e21_now <= e21_prev else "NEUTRO"
    )
    empty["ema_9_21"] = {
        "direction": ema_side, "active": ema_side != "NEUTRO",
        "ema9": round(e9_now, 8), "ema21": round(e21_now, 8),
    }

    # 5) ADX mede força; DI+/- define o lado. Não é filtro dos outros módulos.
    adx_now = float(adx_series.iloc[-1]) if pd.notna(adx_series.iloc[-1]) else 0.0
    plus_now = float(plus_di.iloc[-1]) if pd.notna(plus_di.iloc[-1]) else 0.0
    minus_now = float(minus_di.iloc[-1]) if pd.notna(minus_di.iloc[-1]) else 0.0
    adx_side = "CALL" if adx_now >= 20 and plus_now > minus_now else (
        "PUT" if adx_now >= 20 and minus_now > plus_now else "NEUTRO"
    )
    empty["adx_dmi"] = {
        "direction": adx_side, "active": adx_side != "NEUTRO",
        "adx": round(adx_now, 2), "di_plus": round(plus_now, 2),
        "di_minus": round(minus_now, 2), "strength_threshold": 20,
    }

    # 6) MACD independente: linha/sinal e histograma acelerando na direção.
    line_now, line_prev = float(macd_line.iloc[-1]), float(macd_line.iloc[-2])
    signal_now = float(macd_signal.iloc[-1])
    hist_now, hist_prev = float(macd_hist.iloc[-1]), float(macd_hist.iloc[-2])
    macd_side = "CALL" if line_now > signal_now and hist_now > hist_prev else (
        "PUT" if line_now < signal_now and hist_now < hist_prev else "NEUTRO"
    )
    empty["macd"] = {
        "direction": macd_side, "active": macd_side != "NEUTRO",
        "line": round(line_now, 8), "signal": round(signal_now, 8),
        "histogram": round(hist_now, 8),
    }
    return empty


def analyze_candles(candles: list[dict]) -> dict:
    """Analisa o motor legado e expõe seis estratégias independentes em paralelo.

    Os novos módulos começam em OBSERVATION para comparar seus resultados
    históricos/demo sem alterar silenciosamente a autorização de ordens.
    """
    result = _analyze_legacy_filters(candles)
    if not result.get("ready"):
        return result

    indicators = dict(result.get("indicators") or {})
    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    valid = (df.high >= df[["open", "close", "low"]].max(axis=1)) & (
        df.low <= df[["open", "close", "high"]].min(axis=1)
    )
    df = df.loc[valid].reset_index(drop=True)

    modules = _independent_strategy_modules(df)
    active = [name for name, data in modules.items() if data.get("active")]
    indicators.update({
        "strategy_version": "V7_PARALLEL_MODULES_OBSERVATION",
        "primary_strategy": "PARALLEL_INDEPENDENT_STRATEGIES",
        "strategy_modules": modules,
        "strategy_modules_mode": "OBSERVATION",
        "strategy_modules_active": active,
        "strategy_modules_active_count": len(active),
        "strategy_modules_call_count": sum(modules[name]["direction"] == "CALL" for name in active),
        "strategy_modules_put_count": sum(modules[name]["direction"] == "PUT" for name in active),
        "macd_is_entry_confirmation": False,
        "adx_dmi_is_global_gate": False,
        "rsi_exhaustion_upper": 90,
        "rsi_exhaustion_lower": 10,
        "kdj_direction_source": "J_SLOPE",
    })
    result["indicators"] = indicators
    return result

