"""Purple Signal — estratégia consolidada v5 (Modificada).

Base: KDJ 21 com linha rápida direcional e extremos J 118-133/-33 a 3; RSI 14 com extremos 77/23 e direção de momentum. Períodos e demais parâmetros preservados. """
from __future__ import annotations

from typing import Literal
import time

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
    df: pd.DataFrame, trend_direction: str, ema20_value: float,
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
        ema_retest = abs(extreme - ema20_value) <= tolerance
        reversal = bullish_reversal and price > previous_close
    else:
        extreme = float(recent.high.max())
        ema_retest = abs(extreme - ema20_value) <= tolerance
        reversal = bearish_reversal and price < previous_close

    fib_retest = fib_zone in ("38.2", "50.0", "61.8")
    zone = (
        "EMA20_FIBONACCI" if ema_retest and fib_retest else
        "EMA20" if ema_retest else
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
    positive_directional_component = (100 * plus_sm / atr.replace(0, np.nan)).fillna(0)
    negative_directional_component = (100 * minus_sm / atr.replace(0, np.nan)).fillna(0)
    dx = (
        100 * (positive_directional_component - negative_directional_component).abs()
        / (positive_directional_component + negative_directional_component).replace(0, np.nan)
    ).fillna(0)
    adx = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().fillna(0)
    return adx, atr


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



def _analyze_filters_primary(candles: list[dict], strategy_config: dict | None = None) -> dict:
    """Estratégia principal sem RSI/KDJ: confluência de tendência, MACD,
    ADX/ATR, fluxo OHLCV, estrutura, SMC, candle e pullback.
    """
    if not isinstance(candles, (list, tuple)) or len(candles) < 100:
        return {"ready": False, "reason": "Candles insuficientes para EMA 100"}

    candle_rows = list(candles)
    # Se o broker informar o início do candle, nunca use o candle ainda aberto.
    candle_rows = list(candles)
    time_key = next((key for key in ("ts", "from", "start", "time") if key in candle_rows[-1]), None)
    if time_key:
        try:
            stamps = []
            for row in candle_rows[-8:]:
                value = float(row.get(time_key))
                if value > 1e12:
                    value /= 1000.0
                stamps.append(value)
            deltas = [b - a for a, b in zip(stamps, stamps[1:]) if b > a]
            interval = float(np.median(deltas)) if deltas else 0.0
            last_stamp = stamps[-1]
            if interval > 0 and last_stamp + interval > time.time():
                candle_rows = candle_rows[:-1]
        except (TypeError, ValueError, OverflowError):
            pass
    if len(candle_rows) < 100:
        return {"ready": False, "reason": "Aguardando fechamento do candle para confirmar o sinal"}

    df = pd.DataFrame(candle_rows).copy()
    for col in ("open", "high", "low", "close"):
        if col not in df:
            return {"ready": False, "reason": f"Campo obrigatório ausente: {col}"}
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    valid = (df.high >= df[["open", "close", "low"]].max(axis=1)) & (
        df.low <= df[["open", "close", "high"]].min(axis=1)
    )
    df = df.loc[valid].reset_index(drop=True)
    if len(df) < 100:
        return {"ready": False, "reason": "Candles válidos insuficientes para EMA 100"}

    close, high, low = df.close, df.high, df.low
    i, ip = len(df) - 1, len(df) - 2
    price = float(close.iloc[i])

    # RSI/KDJ são calculados aqui, mas só validam a direção no fim.
    # Exaustão é contexto de confirmação, não gatilho isolado:
    # RSI >80 + J >80 identifica sobrecompra; RSI <20 + J <20 identifica sobrevenda.
    rsi_series = rsi(close, 14)
    rsi_value = float(rsi_series.iloc[i])
    rsi_previous = float(rsi_series.iloc[ip])
    rsi_rising = rsi_value > rsi_previous
    rsi_falling = rsi_value < rsi_previous

    k_line, d_line, j_line = kdj_custom(high, low, close, 21)
    k_value, d_value, j_value = (
        float(series.iloc[i]) for series in (k_line, d_line, j_line)
    )
    k_previous = float(k_line.iloc[ip])
    d_previous = float(d_line.iloc[ip])
    j_previous = float(j_line.iloc[ip])
    j_rising = j_value > j_previous
    j_falling = j_value < j_previous
    kdj_cross_up = j_previous <= k_previous and j_value > k_value
    kdj_cross_down = j_previous >= k_previous and j_value < k_value

    rsi_overbought = rsi_value > 80
    rsi_oversold = rsi_value < 20
    kdj_overbought = j_value > 80
    kdj_oversold = j_value < 20
    overbought_exhaustion = rsi_overbought and kdj_overbought
    oversold_exhaustion = rsi_oversold and kdj_oversold

    ma9, ma20, ma50, ma100 = (ema(close, p) for p in (9, 20, 50, 100))
    e9, e20, e50, e100 = (float(x.iloc[i]) for x in (ma9, ma20, ma50, ma100))
    e9_prev, e20_prev, e50_prev, e100_prev = (
        float(x.iloc[ip]) for x in (ma9, ma20, ma50, ma100)
    )
    macd_line, macd_signal, macd_hist = macd_indicator(close, 12, 26, 9)
    ml, ms, mh = float(macd_line.iloc[i]), float(macd_signal.iloc[i]), float(macd_hist.iloc[i])
    mh_prev = float(macd_hist.iloc[ip])
    macd_side = "CALL" if ml > ms and mh > 0 and mh >= mh_prev else (
        "PUT" if ml < ms and mh < 0 and mh <= mh_prev else "NEUTRO"
    )

    adx_series, atr_series = _adx(high, low, close, 14)
    adx_value = float(adx_series.iloc[i])
    atr_value = float(atr_series.iloc[i])
    atr_reference = atr_series.tail(50).dropna()
    atr_median = float(atr_reference.median()) if len(atr_reference) else 0.0
    atr_ratio = atr_value / atr_median if atr_median > 0 else 1.0
    volatility_too_low = bool(atr_median > 0 and atr_ratio < 0.35)
    volatility_spike = bool(atr_median > 0 and atr_ratio > 2.50)
    sideways = adx_value < 16

    ema_call = e9 > e20 and e20 > e50 and price > e100 and e9 > e9_prev and e20 >= e20_prev
    ema_put = e9 < e20 and e20 < e50 and price < e100 and e9 < e9_prev and e20 <= e20_prev
    ema_side = "CALL" if ema_call else "PUT" if ema_put else "NEUTRO"

    flow_data = _flow_components(df)
    flow_side = flow_data["direction"]
    flow_pressure = float(flow_data["pressure"])
    trend_data = _trend_component(close, atr_value)
    trend_side = trend_data["direction"]
    diagnostics = _flow_diagnostics(df, atr_value)
    candle_side = diagnostics["candle_strength_direction"]
    structure = _market_structure_analysis(df, atr_value)
    advanced = _advanced_structure_v5(df, atr_value)

    last = df.iloc[i]
    previous_close = float(close.iloc[ip])
    rng = max(float(last.high - last.low), 1e-12)
    lower_wick = float(min(last.open, last.close) - last.low)
    upper_wick = float(last.high - max(last.open, last.close))
    bullish_candle = bool(last.close > last.open and (lower_wick / rng >= 0.25 or last.close > previous_close))
    bearish_candle = bool(last.close < last.open and (upper_wick / rng >= 0.25 or last.close < previous_close))

    fib_high, fib_low = float(high.tail(100).max()), float(low.tail(100).min())
    fib_range = fib_high - fib_low
    fib_zone, fib_direction = "NONE", "NEUTRO"
    fib_levels = {}
    if fib_range > 0:
        fib_levels = {
            "38.2": fib_high - fib_range * 0.382,
            "50.0": fib_high - fib_range * 0.500,
            "61.8": fib_high - fib_range * 0.618,
        }
        tolerance = max(atr_value * 0.20, abs(price) * 0.00005)
        nearest, level = min(fib_levels.items(), key=lambda x: abs(price - x[1]))
        if abs(price - level) <= tolerance:
            fib_zone = nearest
            if bullish_candle:
                fib_direction = "CALL"
            elif bearish_candle:
                fib_direction = "PUT"

    pullback_call = bool(
        ema_side == "CALL" and abs(float(df.tail(5).low.min()) - e20) <= max(atr_value * 0.45, abs(price) * 0.00005)
        and bullish_candle
    )
    pullback_put = bool(
        ema_side == "PUT" and abs(float(df.tail(5).high.max()) - e20) <= max(atr_value * 0.45, abs(price) * 0.00005)
        and bearish_candle
    )

    # RSI e KDJ têm peso próprio na confluência de entrada.
    # Se ambos discordarem, ou apontarem contra a direção candidata, aguarda.
    votes = {
        "CALL": {
            "ema_alignment": ema_side == "CALL",
            "macd_momentum": macd_side == "CALL",
            "trend_slope": trend_side == "CALL",
            "flow_pressure": flow_side == "CALL" or flow_pressure >= 0.08,
            "market_structure": structure["direction"] == "CALL",
            "smc_confluence": advanced["smc_confluence"] == "CALL",
            "candle_strength": diagnostics["candle_strength_direction"] == "CALL",
            "pullback": pullback_call,
            "fibonacci_rejection": fib_direction == "CALL",
        },
        "PUT": {
            "ema_alignment": ema_side == "PUT",
            "macd_momentum": macd_side == "PUT",
            "trend_slope": trend_side == "PUT",
            "flow_pressure": flow_side == "PUT" or flow_pressure <= -0.08,
            "market_structure": structure["direction"] == "PUT",
            "smc_confluence": advanced["smc_confluence"] == "PUT",
            "candle_strength": diagnostics["candle_strength_direction"] == "PUT",
            "pullback": pullback_put,
            "fibonacci_rejection": fib_direction == "PUT",
        },
    }
    weights = {
        "ema_alignment": 2, "macd_momentum": 2, "trend_slope": 2,
        "flow_pressure": 2, "market_structure": 2, "smc_confluence": 2,
        "candle_strength": 1, "pullback": 2, "fibonacci_rejection": 1,
    }
    scores = {
        side: sum(weights[k] for k, active in side_votes.items() if active)
        for side, side_votes in votes.items()
    }
    direction = "NEUTRO"
    # Mercado lateral exige confluência maior, mas não elimina automaticamente
    # oportunidades em que fluxo, tendência e estrutura já apontam juntos.
    if not volatility_too_low and not volatility_spike:
        minimum_score = 6 if sideways else 4
        minimum_edge = 2 if sideways else 1
        if scores["CALL"] >= minimum_score and scores["CALL"] - scores["PUT"] >= minimum_edge:
            direction = "CALL"
        elif scores["PUT"] >= minimum_score and scores["PUT"] - scores["CALL"] >= minimum_edge:
            direction = "PUT"

    # Confirmação final RSI/KDJ: aplicada somente depois da leitura
    # de preço, estrutura, fluxo, força da vela e tendência.
    previous = df.iloc[ip]
    previous_range = max(float(previous.high - previous.low), 1e-12)
    previous_body_pressure = float((previous.close - previous.open) / previous_range)
    previous_candle_strength = abs(previous_body_pressure)

    if overbought_exhaustion:
        rsi_side = "PUT" if rsi_falling else "NEUTRO"
        kdj_side = (
            "PUT" if kdj_cross_down and j_falling
            and previous_body_pressure >= 0.45 else "NEUTRO"
        )
        exhaustion_mode = "OVERBOUGHT_REVERSAL_PUT"
    elif oversold_exhaustion:
        rsi_side = "CALL" if rsi_rising else "NEUTRO"
        kdj_side = (
            "CALL" if kdj_cross_up and j_rising
            and previous_body_pressure <= -0.45 else "NEUTRO"
        )
        exhaustion_mode = "OVERSOLD_REVERSAL_CALL"
    else:
        # Continuação: venda D>K>J com RSI e K abaixo de 50;
        # compra J>K>D com RSI e K acima de 50.
        rsi_side = (
            "CALL" if rsi_value > 50 else
            "PUT" if rsi_value < 50 else "NEUTRO"
        )
        kdj_side = (
            "CALL" if j_value > k_value > d_value and k_value > 50 else
            "PUT" if d_value > k_value > j_value and k_value < 50 else
            "NEUTRO"
        )
        exhaustion_mode = "NONE"

    strategy_config = strategy_config or {}
    strategy_mode = str(strategy_config.get("strategy_mode") or "balanced").lower()
    valid_modes = {
        "balanced", "rsi_trend", "rsi_exhaustion", "macd_candle", "combo",
        "flow_only", "flow_trend", "rsi_kdj", "trend_rsi_kdj",
        "rsi_macd_flow", "trend_macd_flow",
    }
    if strategy_mode not in valid_modes:
        strategy_mode = "balanced"

    oscillator_conflict = bool(
        rsi_side in ("CALL", "PUT") and kdj_side in ("CALL", "PUT") and rsi_side != kdj_side
    )
    oscillator_support = bool(
        direction in ("CALL", "PUT") and rsi_side == direction and kdj_side == direction and not oscillator_conflict
    )
    strategy_votes = {}
    strategy_confirmations = 0
    strategy_required = 2
    strategy_reason = "Estratégia equilibrada original."

    if strategy_mode == "balanced":
        # A análise principal continua combinando fluxo, tendência, MACD,
        # estrutura/SMC e candle. RSI/KDJ são confirmações contextuais.
        strategy_votes = {
            "rsi": rsi_side, "kdj": kdj_side, "ema": ema_side,
            "macd": macd_side, "flow": flow_side, "trend": trend_side,
        }
        strategy_confirmations = int(bool(oscillator_support)) + int(direction in ("CALL", "PUT"))
        strategy_reason = (
            "Confluência principal de fluxo/tendência/MACD/estrutura; "
            "RSI e KDJ (exaustão 20/80) entram como confirmação contextual."
        )
    elif strategy_mode == "rsi_trend":
        rsi_trend_side = "CALL" if rsi_value > 50 else "PUT" if rsi_value < 50 else "NEUTRO"
        strategy_votes = {"rsi": rsi_trend_side, "kdj": kdj_side, "ema": ema_side}
        strategy_confirmations = sum(v == rsi_trend_side for v in strategy_votes.values()) if rsi_trend_side in {"CALL", "PUT"} else 0
        direction = rsi_trend_side if rsi_trend_side in {"CALL", "PUT"} and kdj_side == rsi_trend_side and ema_side == rsi_trend_side else "NEUTRO"
        oscillator_support = direction in {"CALL", "PUT"}
        strategy_reason = "Continuação: RSI, KDJ e médias alinhados."
    elif strategy_mode == "rsi_exhaustion":
        rsi_low = float(strategy_config.get("rsi_oversold", 20) or 20)
        rsi_high = float(strategy_config.get("rsi_overbought", 80) or 80)
        j_turns_up = j_now > max(k_now, d_now) and j_previous <= max(k_previous, d_previous)
        j_turns_down = j_now < min(k_now, d_now) and j_previous >= min(k_previous, d_previous)
        exhaustion_call = rsi_value <= rsi_low and rsi_rising and j_turns_up
        exhaustion_put = rsi_value >= rsi_high and rsi_falling and j_turns_down
        direction = "CALL" if exhaustion_call else "PUT" if exhaustion_put else "NEUTRO"
        strategy_confirmations = 3 if direction in {"CALL", "PUT"} else 0
        oscillator_support = direction in {"CALL", "PUT"}
        strategy_votes = {
            "rsi_exhaustion": "CALL" if exhaustion_call else "PUT" if exhaustion_put else "NEUTRO",
            "kdj_turn": "CALL" if j_turns_up else "PUT" if j_turns_down else "NEUTRO",
            "reversal_candle": "CALL" if bullish_candle else "PUT" if bearish_candle else "NEUTRO",
        }
        strategy_reason = f"Exaustão contextual RSI/KDJ ({rsi_low:.0f}/{rsi_high:.0f}); candle e qualidade continuam obrigatórios."
    elif strategy_mode == "macd_candle":
        aligned = macd_side in {"CALL", "PUT"} and candle_side == macd_side
        direction = macd_side if aligned and adx_value >= 16 else "NEUTRO"
        strategy_confirmations = int(macd_side in {"CALL", "PUT"}) + int(candle_side == macd_side) + int(adx_value >= 16)
        oscillator_support = direction in {"CALL", "PUT"}
        strategy_votes = {"macd": macd_side, "candle_strength": candle_side, "adx": "CALL" if adx_value >= 16 else "NEUTRO"}
        strategy_reason = "MACD alinhado à força da vela, com ADX mínimo de 16."
    else:
        components = {
            "rsi": "CALL" if rsi_value > 50 else "PUT" if rsi_value < 50 else "NEUTRO",
            "kdj": kdj_side,
            "ema": ema_side,
            "macd": macd_side,
            "flow": flow_side,
            "trend": trend_side,
            "candle_strength": candle_side,
            "price_action": advanced.get("price_action_direction", "NEUTRO"),
            "structure": structure.get("direction", "NEUTRO"),
        }
        presets = {
            "flow_only": (["flow"], 1, "Somente fluxo"),
            "flow_trend": (["flow", "trend"], 2, "Fluxo + tendência"),
            "rsi_kdj": (["rsi", "kdj"], 2, "RSI + KDJ"),
            "trend_rsi_kdj": (["trend", "rsi", "kdj"], 3, "Tendência + RSI + KDJ"),
            "rsi_macd_flow": (["rsi", "macd", "flow"], 3, "RSI + MACD + fluxo"),
            "trend_macd_flow": (["trend", "macd", "flow"], 3, "Tendência + MACD + fluxo"),
        }
        if strategy_mode in presets:
            selected, strategy_required, preset_label = presets[strategy_mode]
        else:
            allowed = set(components)
            selected = [
                str(x) for x in (
                    strategy_config.get("combo_indicators")
                    or ["flow", "trend", "rsi", "kdj", "ema", "macd", "candle_strength"]
                )
                if str(x) in allowed
            ]
            if not selected:
                selected = ["flow", "trend"]
            strategy_required = max(
                1,
                min(int(strategy_config.get("combo_min_confirmations") or 3), len(selected)),
            )
            preset_label = "Personalizada"

        strategy_votes = {name: components[name] for name in selected}
        calls = sum(v == "CALL" for v in strategy_votes.values())
        puts = sum(v == "PUT" for v in strategy_votes.values())
        strategy_confirmations = max(calls, puts)
        direction = (
            "CALL" if calls >= strategy_required and calls > puts else
            "PUT" if puts >= strategy_required and puts > calls else
            "NEUTRO"
        )
        oscillator_support = direction in {"CALL", "PUT"}
        strategy_reason = (
            f"{preset_label}: {strategy_confirmations}/{len(selected)} módulos alinhados; "
            f"mínimo {strategy_required}. RSI/KDJ 20/80 apenas identificam exaustão."
        )

    # Confirmação final por candle e ausência de pressão extrema contrária.
    aligned_strength = diagnostics["buyer_strength_score"] if direction == "CALL" else diagnostics["seller_strength_score"]
    opposing_strength = diagnostics["seller_strength_score"] if direction == "CALL" else diagnostics["buyer_strength_score"]
    candle_body_ratio = float(diagnostics["candle_body_ratio"])
    candle_side = diagnostics["candle_strength_direction"]
    opposing_force = bool(
        direction in ("CALL", "PUT")
        and candle_side == ("PUT" if direction == "CALL" else "CALL")
        and opposing_strength >= 45 and opposing_strength >= aligned_strength + 15
        and candle_body_ratio >= 0.25
    )
    candle_confirmed = bullish_candle if direction == "CALL" else bearish_candle if direction == "PUT" else False
    mode_extra_passed = strategy_mode not in {"combo", "flow_only", "flow_trend", "rsi_kdj", "trend_rsi_kdj", "rsi_macd_flow", "trend_macd_flow"} or strategy_confirmations >= strategy_required
    if strategy_mode == "macd_candle":
        mode_extra_passed = mode_extra_passed and strategy_confirmations >= 3

    # Um candle sem corpo direcional não deve apagar uma confluência já formada.
    # A dispensa do candle colorido só vale com 3+ módulos independentes alinhados,
    # pontuação forte, ADX funcional e sem pressão extrema contrária.
    selected_votes = strategy_votes or {}
    aligned_module_count = sum(
        1 for vote in selected_votes.values()
        if direction in {"CALL", "PUT"} and str(vote).upper() == direction
    )
    aligned_primary_count = sum(
        1 for key in ("flow_pressure", "trend_slope", "ema_alignment",
                      "macd_momentum", "market_structure", "smc_confluence")
        if votes.get(direction, {}).get(key)
    ) if direction in {"CALL", "PUT"} else 0
    strong_directional_confluence = bool(
        strategy_mode == "balanced"
        and direction in {"CALL", "PUT"}
        and not sideways and adx_value >= 16
        and aligned_primary_count >= 3
        and scores[direction] >= 6
    )
    candle_or_confluence = candle_confirmed or strong_directional_confluence
    final_passed = bool(
        direction in ("CALL", "PUT")
        and candle_or_confluence
        and not opposing_force
        and mode_extra_passed
    )
    if not final_passed:
        direction = "NEUTRO"
    candidate_direction = direction

    score = (scores["CALL"] if direction == "CALL" else scores["PUT"] if direction == "PUT" else 0) if strategy_mode == "balanced" else strategy_confirmations
    if direction == "NEUTRO":
        confidence = 0
    elif strategy_mode == "balanced":
        confidence = min(97, 35 + score * 5 + (5 if adx_value >= 25 else 0))
    else:
        confidence = min(97, 40 + score * 7 + (5 if adx_value >= 25 else 0))
    module_labels = {
        "flow": "Fluxo estimado",
        "trend": "Tendência",
        "rsi": "RSI",
        "kdj": "KDJ",
        "ema": "Médias móveis",
        "macd": "MACD",
        "candle_strength": "Força do candle",
        "price_action": "Price Action",
        "structure": "Estrutura de mercado",
        "rsi_exhaustion": "Exaustão RSI",
        "kdj_turn": "Virada KDJ",
        "reversal_candle": "Candle de reversão",
        "adx": "Força da tendência (ADX)",
    }
    module_values = {
        "flow": f"{flow_side} · pressão {flow_pressure:.2f} · força {flow_data.get('strength', 0)} · fonte OHLCV estimado",
        "trend": f"{trend_side} · força {trend_data.get('strength', 0)}",
        "rsi": f"{rsi_value:.2f} · {'acima de 50' if rsi_value > 50 else 'abaixo de 50' if rsi_value < 50 else 'em 50'} · direção {rsi_side}",
        "kdj": f"K {k_now:.2f} · D {d_now:.2f} · J {j_now:.2f} · direção {kdj_side}",
        "ema": f"{ema_side} · EMA9 {e9:.8f} · EMA20 {e20:.8f} · EMA100 {e100:.8f}",
        "macd": f"{macd_side} · histograma {mh:.6f}",
        "candle_strength": f"{candle_side} · corpo {candle_body_ratio:.2f} · força compradora {diagnostics.get('buyer_strength_score', 0):.0f}/100 · vendedora {diagnostics.get('seller_strength_score', 0):.0f}/100",
        "price_action": f"{advanced.get('price_action_direction', 'NEUTRO')} · padrão {advanced.get('price_action_pattern', 'N/D')}",
        "structure": f"{structure.get('direction', 'NEUTRO')} · {structure.get('structure', 'N/D')}",
        "rsi_exhaustion": f"RSI {rsi_value:.2f} · limiares {float(strategy_config.get('rsi_oversold', 20) or 20):.0f}/{float(strategy_config.get('rsi_overbought', 80) or 80):.0f}",
        "kdj_turn": f"K {k_now:.2f} · D {d_now:.2f} · J {j_now:.2f}",
        "reversal_candle": f"{candle_side} · pavio superior {diagnostics.get('upper_wick_ratio', 0):.2f} · inferior {diagnostics.get('lower_wick_ratio', 0):.2f}",
        "adx": f"{adx_value:.2f} · {'forte' if adx_value >= 25 else 'moderado' if adx_value >= 20 else 'fraco'}",
    }
    selected_modules = list(strategy_votes.keys())
    strategy_explanation = []
    for module_name in selected_modules:
        vote = str(strategy_votes.get(module_name, "NEUTRO")).upper()
        aligned = vote == direction and direction in {"CALL", "PUT"}
        status_label = "ALINHADO COM A ENTRADA" if aligned else "CONTRÁRIO À ENTRADA" if vote in {"CALL", "PUT"} else "SEM DIREÇÃO CONFIRMADA"
        strategy_explanation.append({
            "module": module_name,
            "label": module_labels.get(module_name, module_name.replace("_", " ").title()),
            "direction": vote,
            "aligned": bool(aligned),
            "status": status_label,
            "value": module_values.get(module_name, "Sem leitura numérica disponível"),
        })
    if direction in {"CALL", "PUT"}:
        strategy_explanation.append({
            "module": "final_candle_check",
            "label": "Confirmação final do candle",
            "direction": candle_side,
            "aligned": bool(candle_confirmed),
            "status": "CONFIRMOU A ENTRADA" if candle_confirmed else "NÃO CONFIRMOU",
            "value": (
                f"Corpo {candle_body_ratio:.2f} · pavio superior {diagnostics.get('upper_wick_ratio', 0):.2f} "
                f"· pavio inferior {diagnostics.get('lower_wick_ratio', 0):.2f} · "
                f"força a favor {aligned_strength:.0f}/100 · força contrária {opposing_strength:.0f}/100"
            ),
        })
        strategy_explanation.append({
            "module": "opposing_force_check",
            "label": "Pressão contrária",
            "direction": "NEUTRO" if not opposing_force else ("PUT" if direction == "CALL" else "CALL"),
            "aligned": not opposing_force,
            "status": "SEM PRESSÃO CONTRÁRIA EXTREMA" if not opposing_force else "PRESSÃO CONTRÁRIA DETECTADA",
            "value": "A análise final não identificou força oposta extrema." if not opposing_force else "Foi identificada força oposta extrema.",
        })
    strategy_reason = (
        f"Modo {strategy_mode}: {strategy_reason} "
        f"Direção final {direction}; {strategy_confirmations} confirmação(ões) de módulo, "
        f"mínimo configurado {strategy_required}; candle final "
        f"{'confirmado' if candle_confirmed else 'não confirmado'}; "
        f"força contrária {'detectada' if opposing_force else 'não detectada'}."
    )

    indicators = {
        "strategy_version": "V10_SELECTABLE_FLOW_TREND_COMBINATIONS",
        "strategy_mode": strategy_mode,
        "strategy_votes": strategy_votes,
        "strategy_confirmations": int(strategy_confirmations),
        "strategy_required_confirmations": int(strategy_required),
        "strategy_reason": strategy_reason,
        "strategy_explanation": strategy_explanation,
        "strategy_selected_modules": selected_modules,
        "strategy_mode_label": strategy_mode.replace("_", " ").upper(),
        "strategy_rsi_oversold_threshold": float(strategy_config.get("rsi_oversold", 20) or 20),
        "strategy_rsi_overbought_threshold": float(strategy_config.get("rsi_overbought", 80) or 80),
        "signal_mode": "FILTERS_RSI_KDJ_CONFLUENCE" if direction != "NEUTRO" else "NONE",
        "rsi14": round(rsi_value, 2),
        "rsi14_previous": round(rsi_previous, 2),
        "rsi_direction": rsi_side,
        "kdj_k": round(k_value, 2),
        "kdj_d": round(d_value, 2),
        "kdj_j": round(j_value, 2),
        "kdj_j_previous": round(j_previous, 2),
        "kdj_k_previous": round(k_previous, 2),
        "kdj_d_previous": round(d_previous, 2),
        "kdj_cross_up": bool(kdj_cross_up),
        "kdj_cross_down": bool(kdj_cross_down),
        "exhaustion_mode": exhaustion_mode,
        "previous_candle_body_pressure": round(previous_body_pressure, 3),
        "previous_candle_strength": round(previous_candle_strength, 3),
        "kdj_direction": kdj_side,
        "oscillator_conflict": oscillator_conflict,
        "rsi_overbought": rsi_overbought,
        "rsi_overbought_threshold": 80,
        "rsi_oversold": rsi_oversold,
        "rsi_oversold_threshold": 20,
        "kdj_overbought": kdj_overbought,
        "kdj_overbought_threshold": 80,
        "kdj_oversold_threshold": 20,
        "kdj_oversold": kdj_oversold,
        "overbought_exhaustion": overbought_exhaustion,
        "oversold_exhaustion": oversold_exhaustion,
        "oscillator_support": oscillator_support,
        "candidate_direction": direction,
        "candidate_score_call": scores["CALL"],
        "candidate_score_put": scores["PUT"],
        "candidate_conditions_call": votes["CALL"],
        "candidate_conditions_put": votes["PUT"],
        "rsi_kdj_confirmation": {
            "rsi_direction": rsi_side,
            "kdj_direction": kdj_side,
            "conflict": oscillator_conflict,
            "supported": oscillator_support,
        },
        "entry_confirmations": (sum(votes[direction].values()) if strategy_mode == "balanced" else int(strategy_confirmations)) if direction != "NEUTRO" else 0,
        "entry_filter_passed": final_passed,
        "final_entry_confirmation": "APPROVED" if final_passed else "WAIT",
        "final_entry_confirmation_passed": final_passed,
        "final_entry_confirmation_reason": (
            "CANDLE_CONFIRMADO_E_CONFLUENCIA" if candle_confirmed
            else "CONFLUENCIA_FORTE_SEM_CANDLE_DIRECIONAL" if strong_directional_confluence and final_passed
            else "AGUARDANDO_CONFLUENCIA_OU_CANDLE"
        ),
        "strong_directional_confluence": strong_directional_confluence,
        "aligned_primary_modules": int(aligned_primary_count),
        "aligned_strategy_modules": int(aligned_module_count),
        "balanced_minimum_score": int(6 if sideways else 4),
        "market_sideways": bool(sideways),
        "volatility_too_low": bool(volatility_too_low),
        "volatility_spike": bool(volatility_spike),
        "opposing_force_detected": opposing_force,
        "ema9": round(e9, 8), "ema20": round(e20, 8),
        "ema50": round(e50, 8), "ema100": round(e100, 8),
        "ema_direction": ema_side, "macd_direction": macd_side,
        "macd": ml, "macd_signal": ms, "macd_histogram": mh,
        "adx": round(adx_value, 2), "adx_status": "FORTE" if adx_value >= 25 else "MODERADO" if adx_value >= 20 else "FRACO",
        "trend_direction": trend_side, "trend_strength": trend_data["strength"],
        "flow_direction": flow_side, "flow_pressure": round(flow_pressure, 3),
        "flow_strength": flow_data["strength"], "flow_source": "ESTIMADO_OHLCV",
        "market_structure_direction": structure["direction"],
        "market_structure": structure["structure"],
        "smc_confluence": advanced["smc_confluence"],
        "smc_score_call": advanced["smc_score_call"],
        "smc_score_put": advanced["smc_score_put"],
        "price_action_pattern": advanced["price_action_pattern"],
        "price_action_direction": advanced["price_action_direction"],
        "liquidity_sweep": advanced["liquidity_sweep"],
        "liquidity_sweep_direction": advanced["liquidity_sweep_direction"],
        "order_block": advanced["order_block"],
        "fvg": advanced["fvg"],
        "fibonacci_zone": fib_zone, "fibonacci_direction": fib_direction,
        "pullback_call": pullback_call, "pullback_put": pullback_put,
        "volatility_too_low": volatility_too_low, "volatility_spike": volatility_spike,
        "sideways_market": sideways, "atr_value": round(atr_value, 8),
        "candidate_stage": "IDENTIFICADO" if final_passed else "EM_FORMACAO" if direction != "NEUTRO" else "SEM_CONFLUENCIA",
        **diagnostics,
    }
    return {
        "ready": True, "direction": direction,
        "candidate_direction": direction, "confidence": confidence,
        "price": price, "indicators": indicators,
    }

def analyze_candles(candles: list[dict]) -> dict:
    if not isinstance(candles, (list, tuple)) or len(candles) < 100:
        return {"ready": False, "reason": "Candles insuficientes para EMA 100"}

    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        if col not in df:
            return {"ready": False, "reason": f"Campo obrigatório ausente: {col}"}
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "volume" not in df:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(
        df["volume"], errors="coerce"
    ).fillna(0.0).clip(lower=0.0)

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    valid = (
        (df.high >= df[["open", "close", "low"]].max(axis=1))
        & (df.low <= df[["open", "close", "high"]].min(axis=1))
    )
    df = df.loc[valid].reset_index(drop=True)

    if len(df) < 100:
        return {"ready": False, "reason": "Candles válidos insuficientes para EMA 100"}

    close, high, low = df.close, df.high, df.low
    ma9, ma20, ma100 = ema(close, 9), ema(close, 20), ema(close, 100)
    
    rsi14 = rsi(close, 14)
    cog_series = center_of_gravity(close, period=10)
    k, d, j = kdj_custom(high, low, close, period=21)
    fast_stoch, slow_stoch = dual_stochastic(df, fast_p=5, slow_p=21)
    
    i, ip = len(df) - 1, len(df) - 2
    price = float(close.iloc[i])
    atr = (high - low).rolling(14).mean()
    atr_value = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0

    ma9_value, ma20_value, ma100_value = float(ma9.iloc[i]), float(ma20.iloc[i]), float(ma100.iloc[i])
    rsi_value = float(rsi14.iloc[i])
    rsi_previous = float(rsi14.iloc[ip])
    cog_value = float(cog_series.iloc[i])
    k_now, d_now, j_now = float(k.iloc[i]), float(d.iloc[i]), float(j.iloc[i])
    k_previous, d_previous, j_previous = (
        float(k.iloc[ip]), float(d.iloc[ip]), float(j.iloc[ip])
    )
    rsi_rising = rsi_value > rsi_previous
    rsi_falling = rsi_value < rsi_previous
    j_rising = j_now > j_previous
    j_falling = j_now < j_previous
    fast_stoch_val, slow_stoch_val = float(fast_stoch.iloc[i]), float(slow_stoch.iloc[i])
    
    flow_data = _flow_components(df)
    trend_data = _trend_component(close, atr_value)
    flow_direction = flow_data["direction"]
    trend_direction = trend_data["direction"]
    flow = flow_data["pressure"]
    flow_strength = flow_data["strength"]

    direction_votes = [trend_direction] + flow_data["directional_votes"]
    direction_bullish_votes = direction_votes.count("CALL")
    direction_bearish_votes = direction_votes.count("PUT")
    direction_majority = len(direction_votes) // 2 + 1

    direction: Direction = (
        "CALL" if direction_bullish_votes >= direction_majority else
        "PUT" if direction_bearish_votes >= direction_majority else
        "NEUTRO"
    )
    direction_strength = min(
        100,
        int(
            abs(
                sum(
                    1 if v == "CALL" else -1 if v == "PUT" else 0
                    for v in direction_votes
                ) / len(direction_votes)
            ) * 100
        ),
    )

    ma9_previous = float(ma9.iloc[i - 3])
    ma20_previous = float(ma20.iloc[i - 3])

    ema100_previous = float(ma100.iloc[i - 3])
    ema100_direction = (
        "CALL" if price > ma100_value and ma100_value > ema100_previous else
        "PUT" if price < ma100_value and ma100_value < ema100_previous else
        "NEUTRO"
    )
    ema100_bull = ema100_direction == "CALL"
    ema100_bear = ema100_direction == "PUT"

    ema_spread_atr = (
        abs(ma9_value - ma20_value) / atr_value if atr_value > 0 else 0.0
    )
    ema_slope_atr = (
        abs(ma9_value - ma9_previous) / atr_value if atr_value > 0 else 0.0
    )
    
    adx_series, _ = _adx(high, low, close, 14)
    adx_value = float(adx_series.iloc[i])
    sideways = bool(adx_value < 16)

    atr_reference = atr.tail(50).dropna()
    atr_median = float(atr_reference.median()) if len(atr_reference) else 0.0
    atr_ratio = atr_value / atr_median if atr_median > 0 else 1.0
    volatility_too_low = bool(atr_median > 0 and atr_ratio < 0.35)
    volatility_spike = bool(atr_median > 0 and atr_ratio > 2.50)

    trend_strength = (
        "FORTE" if adx_value >= 25 else
        "MODERADA" if adx_value >= 20 else
        "FRACA" if adx_value >= 16 else
        "LATERAL"
    )

    
    rsi_bull = rsi_value <= 10 or (rsi_value < 45 and cog_value > 0)
    rsi_bear = rsi_value >= 90 or (rsi_value > 55 and cog_value < 0)
    adx_confirms = adx_value >= 16

    ma_bull = (
        ma9_value > ma20_value
        and ma9_value > ma9_previous
        and ma20_value > ma20_previous
    )
    ma_bear = (
        ma9_value < ma20_value
        and ma9_value < ma9_previous
        and ma20_value < ma20_previous
    )
    ema_direction = "CALL" if ma_bull else ("PUT" if ma_bear else "NEUTRO")

    kdj_bull = (j_now <= 10 or (d_now > 20 and j_now > d_now)) and slow_stoch_val > 20
    kdj_bear = (j_now >= 90 or (d_now < 80 and j_now < d_now)) and slow_stoch_val < 80
    kdj_direction = "CALL" if kdj_bull else ("PUT" if kdj_bear else "NEUTRO")

    confirms_for = {
        "CALL": [
            rsi_bull, adx_confirms,
            kdj_bull, ma_bull, ema100_bull,
        ],
        "PUT": [
            rsi_bear, adx_confirms,
            kdj_bear, ma_bear, ema100_bear,
        ],
    }
    confirm_count = (
        sum(bool(x) for x in confirms_for[direction])
        if direction != "NEUTRO" else 0
    )

    distance_from_ema20_atr = (
        (price - ma20_value) / atr_value if atr_value > 0 else 0.0
    )
    previous_price = float(close.iloc[ip])
    last_open = float(df.open.iloc[i])
    last_close = float(df.close.iloc[i])
    last_high = float(df.high.iloc[i])
    last_low = float(df.low.iloc[i])
    candle_range = max(last_high - last_low, 1e-12)
    lower_wick = min(last_open, last_close) - last_low
    upper_wick = last_high - max(last_open, last_close)

    bullish_reversal_candle = (
        last_close > last_open
        and (
            lower_wick / candle_range >= 0.25
            or last_close > previous_price
        )
    )
    bearish_reversal_candle = (
        last_close < last_open
        and (
            upper_wick / candle_range >= 0.25
            or last_close < previous_price
        )
    )

    fib_window = min(100, len(df))
    fib_high = float(high.tail(fib_window).max())
    fib_low = float(low.tail(fib_window).min())
    fib_range = fib_high - fib_low
    fib_levels = {}
    fib_zone = "NONE"
    fib_position = 0.0
    fib_confirmation = False
    fib_direction = "NEUTRO"
    fib_tolerance = max(atr_value * 0.20, abs(price) * 0.00005)

    if fib_range > 0:
        fib_up = {
            "38.2": fib_high - fib_range * 0.382,
            "50.0": fib_high - fib_range * 0.500,
            "61.8": fib_high - fib_range * 0.618,
        }
        fib_down = {
            "38.2": fib_low + fib_range * 0.382,
            "50.0": fib_low + fib_range * 0.500,
            "61.8": fib_low + fib_range * 0.618,
        }
        fib_levels = fib_up if trend_direction == "CALL" else fib_down
        nearest_fib_name, nearest_fib_price = min(
            fib_levels.items(), key=lambda item: abs(price - item[1])
        )
        fib_position = (price - fib_low) / fib_range

        if abs(price - nearest_fib_price) <= fib_tolerance:
            fib_zone = nearest_fib_name
            fib_confirmation = (
                (trend_direction == "CALL" and bullish_reversal_candle)
                or (trend_direction == "PUT" and bearish_reversal_candle)
            )
            if fib_confirmation:
                fib_direction = trend_direction
                if direction == fib_direction:
                    confirm_count += 1

    pullback_data = _pullback_analysis(
        df=df,
        trend_direction=trend_direction,
        ema20_value=ma20_value,
        atr_value=atr_value,
        fib_zone=fib_zone,
        bullish_reversal=bullish_reversal_candle,
        bearish_reversal=bearish_reversal_candle,
    )
    if pullback_data["detected"] and direction == pullback_data["direction"]:
        confirm_count += 1

    mean_reversion_direction = "NEUTRO"
    mean_reversion_confirmations = 0

    if (
        atr_value > 0
        and distance_from_ema20_atr <= -1.0
        and bullish_reversal_candle
    ):
        mean_reversion_confirmations = sum(
            [rsi_value < 50, kdj_bull]
        )
        if mean_reversion_confirmations >= 2:
            mean_reversion_direction = "CALL"

    elif (
        atr_value > 0
        and distance_from_ema20_atr >= 1.0
        and bearish_reversal_candle
    ):
        mean_reversion_confirmations = sum(
            [rsi_value > 50, kdj_bear]
        )
        if mean_reversion_confirmations >= 2:
            mean_reversion_direction = "PUT"

    signal_mode = "FLOW"
    if mean_reversion_direction != "NEUTRO":
        reversal_sign = 1.0 if mean_reversion_direction == "CALL" else -1.0
        strong_opposing_flow = flow * reversal_sign <= -0.35
        if (
            direction == "NEUTRO"
            or direction == mean_reversion_direction
            or not strong_opposing_flow
        ):
            direction = mean_reversion_direction
            signal_mode = "MEAN_REVERSION"
            confirm_count = mean_reversion_confirmations

    # Confirmações técnicas não anulam a direção principal; apenas pontuam.

    diagnostics = _flow_diagnostics(df, atr_value)

    # Reversão prioritária: J cruza K e D, com RSI extremo virando na mesma direção.
    ema_stack_bull = bool(ma9_value > ma20_value > ma100_value)
    ema_stack_bear = bool(ma9_value < ma20_value < ma100_value)

    rsi_overbought_now = bool(rsi_value >= 90.0)
    rsi_oversold_now = bool(rsi_value <= 10.0)

    j_crosses_down_kd = bool(
        j_previous >= max(k_previous, d_previous)
        and j_now < min(k_now, d_now)
    )
    j_crosses_up_kd = bool(
        j_previous <= min(k_previous, d_previous)
        and j_now > max(k_now, d_now)
    )

    put_reversal_trigger_now = bool(
        rsi_overbought_now and rsi_falling and j_crosses_down_kd
    )
    call_reversal_trigger_now = bool(
        rsi_oversold_now and rsi_rising and j_crosses_up_kd
    )
    put_reversal_trigger_previous = False
    call_reversal_trigger_previous = False

    reversal_alert_direction = (
        "PUT" if put_reversal_trigger_now
        else "CALL" if call_reversal_trigger_now
        else "NEUTRO"
    )
    reversal_alert_active = reversal_alert_direction in ("CALL", "PUT")
    reversal_alert_confirmed = reversal_alert_active
    reversal_alert_waiting_next_candle = False
    reversal_alert_confirmations = 2 if reversal_alert_active else 0
    reversal_alert_evidence = {
        "rsi_extreme": bool(reversal_alert_active),
        "rsi_direction": (
            "DOWN" if put_reversal_trigger_now
            else "UP" if call_reversal_trigger_now
            else "FLAT"
        ),
        "kdj_j_crossed_k_and_d": bool(reversal_alert_active),
        "kdj_j_direction": (
            "DOWN" if j_falling else "UP" if j_rising else "FLAT"
        ),
        "next_candle_price_confirmation": False,
    }
    reversal_priority_active = reversal_alert_active

    if reversal_priority_active:
        direction = reversal_alert_direction
        signal_mode = "RSI_KDJ_J_REVERSAL"
        mean_reversion_direction = reversal_alert_direction
        mean_reversion_confirmations = 2
        confirm_count = 2
        entry_conflict = False

    last_candle_direction = (
        "CALL" if last_close > last_open else
        "PUT" if last_close < last_open else
        "NEUTRO"
    )
    absorption_conflict = (
        diagnostics["absorption_detected"]
        and direction != "NEUTRO"
        and last_candle_direction not in ("NEUTRO", direction)
    )

    structure_bonus, _private_structure_tag = _hidden_structure_confluence(
        df, direction, atr_value
    )
    market_structure = _market_structure_analysis(df, atr_value)
    brain_score = 0
    if direction != "NEUTRO":
        brain_score = (
            35
            + min(20, flow_strength // 3)
            + min(25, confirm_count * 5)
        )
        brain_score += (
            10 if adx_value >= 25 else
            5 if adx_value >= 20 else
            0
        )
        brain_score += structure_bonus
        if market_structure["direction"] == direction:
            brain_score += 5
        elif market_structure["direction"] in ("CALL", "PUT"):
            brain_score -= 5
        if pullback_data["detected"] and pullback_data["direction"] == direction:
            brain_score += 4
        brain_score -= 15 if absorption_conflict else 0
        brain_score -= 10 if diagnostics["absorption_detected"] else 0
        if signal_mode in ("MEAN_REVERSION", "DIRECTIONAL_REVERSAL_ALERT"):
            brain_score += 3
        brain_score = max(0, min(97, brain_score))
        # Absorção contrária reduz a confiança, mas não veta o candidato.
    entry_filter_reasons = []
    entry_context_warnings = []
    if absorption_conflict:
        entry_context_warnings.append("ABSORCAO_CONTRA_DIRECAO_PENALIZADA")
    if direction != "NEUTRO":
        if market_structure["direction"] not in ("NEUTRO", direction):
            entry_context_warnings.append("ESTRUTURA_CONTRARIA")
        if market_structure["direction"] == direction:
            entry_context_warnings.append("ESTRUTURA_ALINHADA")
        if pullback_data["detected"] and pullback_data["direction"] == direction:
            entry_context_warnings.append("PULLBACK_CONFIRMADO")

        # EMA100, ADX, fluxo, estrutura e volatilidade
        # qualificam a confiança; não anulam uma direção já identificada.
        direction_sign = 1.0 if direction == "CALL" else -1.0
        if confirm_count < 2:
            entry_context_warnings.append("POUCAS_CONFIRMACOES_PONTUAM_MENOS")
        if volatility_too_low:
            entry_context_warnings.append("VOLATILIDADE_BAIXA_PONTUADA")
            brain_score -= 3
        if volatility_spike:
            entry_context_warnings.append("PICO_DE_VOLATILIDADE_PONTUADO")
            brain_score -= 4
        if adx_value < 12:
            entry_context_warnings.append("ADX_FRACO_PONTUADO")
            brain_score -= 3
        if trend_direction != direction:
            entry_context_warnings.append("TENDENCIA_DIVERGENTE_PONTUADA")
            brain_score -= 4
        if ema100_direction != direction:
            entry_context_warnings.append("EMA100_DIVERGENTE_PONTUADA")
            brain_score -= 3
        aligned_flow_pressure = flow * direction_sign
        if aligned_flow_pressure <= -0.20:
            entry_context_warnings.append("FLUXO_CONTRARIO_PONTUADO")
            brain_score -= 5
        elif flow_direction != direction:
            entry_context_warnings.append("FLUXO_SEM_MAIORIA_PONTUADO")
            brain_score -= 2
        if sideways:
            entry_context_warnings.append("ADX_EM_FAIXA_LATERAL_PONTUADO")
            brain_score -= 3
        brain_score = max(0, min(97, brain_score))
    else:
        entry_filter_reasons.append(
            "AGUARDANDO_CANDLE_SEGUINTE_PARA_REVERSAO"
            if reversal_alert_waiting_next_candle
            else "DIRECAO_NAO_CONFIRMADA"
        )
    if reversal_alert_active:
        entry_context_warnings.append(
            "REVERSAO_CONFIRMADA_NO_CANDLE_SEGUINTE"
            if reversal_alert_confirmed
            else "REVERSAO_AGUARDANDO_FECHAMENTO_DO_PROXIMO_CANDLE"
        )

    candidate_direction = direction
    final_confirmation_status = "NOT_REQUIRED"
    final_confirmation_reason = "SEM_FORCA_CONTRARIA_RELEVANTE"
    opposing_force_detected = False
    final_confirmation_passed = direction != "NEUTRO"

    if reversal_priority_active:
        # Reversão alinhada RSI + J tem prioridade sobre fluxo, candles e médias.
        final_confirmation_status = "APPROVED"
        final_confirmation_reason = "REVERSAO_RSI_KDJ_J_PRIORITARIA"
        opposing_force_detected = False
        final_confirmation_passed = True
    elif direction in ("CALL", "PUT"):
        opposite_direction = "PUT" if direction == "CALL" else "CALL"
        aligned_strength = (
            diagnostics["buyer_strength_score"]
            if direction == "CALL" else diagnostics["seller_strength_score"]
        )
        opposing_strength = (
            diagnostics["seller_strength_score"]
            if direction == "CALL" else diagnostics["buyer_strength_score"]
        )
        candle_body_ratio = float(diagnostics["candle_body_ratio"])
        candle_strength_direction = diagnostics["candle_strength_direction"]

        opposing_force_detected = bool(
            candle_strength_direction == opposite_direction
            and opposing_strength >= 35
            and opposing_strength >= aligned_strength + 10
            and candle_body_ratio >= 0.20
        )

        if opposing_force_detected:
            resumed_in_candidate_direction = bool(
                last_candle_direction == direction
                and candle_body_ratio >= 0.15
                and aligned_strength >= opposing_strength + 5
                and candle_strength_direction == direction
            )
            if resumed_in_candidate_direction:
                final_confirmation_status = "CONFIRMED_AFTER_OPPOSING_FORCE"
                final_confirmation_reason = "RETOMADA_CONFIRMADA_NO_CANDLE_FECHADO"
                final_confirmation_passed = True
            else:
                final_confirmation_status = "WAIT"
                final_confirmation_reason = "FORCA_CONTRARIA_AGUARDANDO_FECHAMENTO_E_RETOMADA"
                final_confirmation_passed = False
                entry_filter_reasons.append("CONFIRMACAO_FINAL_AGUARDANDO_VELA")
                direction = "NEUTRO"
        elif direction != "NEUTRO":
            final_confirmation_status = "APPROVED"
            final_confirmation_reason = "SEM_CONFLITO_DE_FORCA_CONTRARIA"
            final_confirmation_passed = True
    else:
        final_confirmation_status = "NO_CANDIDATE"
        final_confirmation_reason = "SEM_SINAL_PRINCIPAL_PARA_CONFIRMAR"

    final_entry_filter_passed = not bool(entry_filter_reasons) and final_confirmation_passed
    advanced_structure = _advanced_structure_v5(df, atr_value)
    if direction in ("CALL", "PUT"):
        smc_side = advanced_structure["smc_confluence"]
        if smc_side == direction:
            brain_score = min(97, brain_score + 4)
        elif smc_side in ("CALL", "PUT") and smc_side != direction:
            brain_score = max(0, brain_score - 3)
        if advanced_structure["liquidity_sweep_direction"] == direction:
            brain_score = min(97, brain_score + 2)
    confidence = int(brain_score) if direction != "NEUTRO" else 0

    indicators = {
        "strategy_version": "V5_CLEAN_INDICATORS",
        "price_action_pattern": advanced_structure["price_action_pattern"],
        "price_action_direction": advanced_structure["price_action_direction"],
        "bos_choch": advanced_structure["bos_choch"],
        "smc_structure_direction": advanced_structure["smc_structure_direction"],
        "liquidity_sweep": advanced_structure["liquidity_sweep"],
        "liquidity_sweep_direction": advanced_structure["liquidity_sweep_direction"],
        "liquidity_sweep_level": round(float(advanced_structure["sweep_level"]), 8),
        "order_block": advanced_structure["order_block"],
        "order_block_direction": advanced_structure["order_block_direction"],
        "order_block_low": round(float(advanced_structure["order_block_low"]), 8),
        "order_block_high": round(float(advanced_structure["order_block_high"]), 8),
        "fvg": advanced_structure["fvg"],
        "fvg_direction": advanced_structure["fvg_direction"],
        "fvg_low": round(float(advanced_structure["fvg_low"]), 8),
        "fvg_high": round(float(advanced_structure["fvg_high"]), 8),
        "smc_score_call": int(advanced_structure["smc_score_call"]),
        "smc_score_put": int(advanced_structure["smc_score_put"]),
        "smc_score": int(advanced_structure["smc_score"]),
        "smc_confluence": advanced_structure["smc_confluence"],
        "flow_direction": flow_direction,
        "flow_pressure": round(flow, 3),
        "flow_strength": flow_strength,
        "flow_source": "ESTIMADO_OHLCV",
        "flow_volume_available": bool(flow_data["volume_available"]),
        "flow_active_vote_count": int(flow_data["active_vote_count"]),
        "market_flow": round(flow_data["market_flow"], 3),
        "candle_flow": round(flow_data["candle_flow"], 3),
        "candle_body_flow": round(flow_data["candle_body_flow"], 3),
        "candle_wick_flow": round(flow_data["candle_wick_flow"], 3),
        "candle_volume_flow": round(flow_data["candle_volume_flow"], 3),
        "market_volume_flow": round(flow_data["market_volume_flow"], 3),
        "flow_bullish_votes": int(flow_data["bullish_votes"]),
        "flow_bearish_votes": int(flow_data["bearish_votes"]),
        "trend_direction": trend_direction,
        "trend_slope_atr": round(trend_data["slope_atr"], 4),
        "trend_component_strength": int(trend_data["strength"]),
        "direction_trend_vote": trend_direction,
        "direction_bullish_votes": int(direction_bullish_votes),
        "direction_bearish_votes": int(direction_bearish_votes),
        "direction_vote_count": int(len(direction_votes)),
        "direction_strength": int(direction_strength),
        "trend_strength": trend_strength,
        "market_structure": market_structure["structure"],
        "market_structure_direction": market_structure["direction"],
        "structure_higher_high": market_structure["higher_high"],
        "structure_higher_low": market_structure["higher_low"],
        "structure_lower_high": market_structure["lower_high"],
        "structure_lower_low": market_structure["lower_low"],
        "structure_breakout": market_structure["breakout"],
        "last_swing_high": market_structure["last_swing_high"],
        "last_swing_low": market_structure["last_swing_low"],
        "pullback_detected": bool(pullback_data["detected"]),
        "pullback_direction": pullback_data["direction"],
        "pullback_zone": pullback_data["zone"],
        "pullback_strength": int(pullback_data["strength"]),
        "sideways_market": sideways,
        "atr_value": round(atr_value, 8),
        "atr_median_50": round(atr_median, 8),
        "atr_relative_ratio": round(atr_ratio, 3),
        "volatility_too_low": volatility_too_low,
        "volatility_spike": volatility_spike,
        "entry_filter_passed": final_entry_filter_passed,
        "candidate_direction": candidate_direction,
        "final_entry_confirmation": final_confirmation_status,
        "final_entry_confirmation_passed": bool(final_confirmation_passed),
        "final_entry_confirmation_reason": final_confirmation_reason,
        "opposing_force_detected": bool(opposing_force_detected),
        "entry_filter_reasons": entry_filter_reasons,
        "entry_context_warnings": entry_context_warnings,
        "ema_spread_atr": round(ema_spread_atr, 3),
        "ema_slope_atr": round(ema_slope_atr, 3),
        "ema9": round(ma9_value, 6),
        "ema20": round(ma20_value, 6),
        "ema100": round(ma100_value, 6),
        "ema_confirmation": ema_direction,
        "ema_stack_direction": (
            "CALL" if ema_stack_bull else "PUT" if ema_stack_bear else "NEUTRO"
        ),
        "ema_stack_bullish": ema_stack_bull,
        "ema_stack_bearish": ema_stack_bear,
        "reversal_alert_active": reversal_alert_active,
        "reversal_alert_direction": reversal_alert_direction,
        "reversal_alert_status": (
            "CONFIRMED" if reversal_alert_confirmed
            else "WAIT_NEXT_CANDLE" if reversal_alert_active else "INACTIVE"
        ),
        "reversal_alert_confirmations": int(reversal_alert_confirmations),
        "reversal_alert_evidence": reversal_alert_evidence,
        "ema100_direction": ema100_direction,
        "ema100_filter": ema100_direction,
        "kdj_k": round(k_now, 2),
        "kdj_d": round(d_now, 2),
        "kdj_j": round(j_now, 2),
        "kdj_direction": kdj_direction,
        "kdj_j_direction": "UP" if j_rising else "DOWN" if j_falling else "FLAT",
        "kdj_j_crossed_k_and_d": bool(reversal_priority_active),
        "rsi_direction": "UP" if rsi_rising else "DOWN" if rsi_falling else "FLAT",
        "kdj_cross_down": bool(j_crosses_down_kd),
        "kdj_cross_up": bool(j_crosses_up_kd),
        "rsi_overbought_trigger": bool(put_reversal_trigger_now or put_reversal_trigger_previous),
        "rsi_oversold_trigger": bool(call_reversal_trigger_now or call_reversal_trigger_previous),
        "reversal_alert_direction": reversal_alert_direction,
        "reversal_alert_status": (
            "CONFIRMED" if reversal_alert_confirmed
            else "WAIT_NEXT_CANDLE" if reversal_alert_waiting_next_candle
            else "NOT_CONFIRMED" if reversal_alert_active
            else "INACTIVE"
        ),
        "reversal_alert_evidence": reversal_alert_evidence,
        "rsi": round(rsi_value, 2),
        "rsi_status": (
            "SOBRECOMPRA" if rsi_value >= 90 else
            "SOBREVENDA" if rsi_value <= 10 else
            "COMPRA" if rsi_bull else
            "VENDA" if rsi_bear else
            "NEUTRO"
        ),
        "rsi_period": 14,
        "rsi_overbought": 90,
        "rsi_oversold": 10,
        "adx": round(adx_value, 2),
        "adx_status": (
            "FORTE" if adx_value >= 25 else
            "MODERADO" if adx_value >= 20 else
            "FRACO"
        ),
        "entry_confirmations": int(confirm_count),
        "brain_score": int(brain_score),
        "signal_mode": signal_mode if direction != "NEUTRO" else "NONE",
        "mean_reversion_direction": mean_reversion_direction,
        "mean_reversion_distance_atr": round(distance_from_ema20_atr, 3),
        "mean_reversion_threshold_atr": 1.0,
        "mean_reversion_confirmations": int(mean_reversion_confirmations),
        "fibonacci_zone": fib_zone,
        "fibonacci_direction": fib_direction,
        "fibonacci_confirmation": bool(fib_confirmation),
        "fibonacci_position": round(fib_position, 4),
        "fibonacci_38_2": round(float(fib_levels.get("38.2", 0.0)), 6),
        "fibonacci_50": round(float(fib_levels.get("50.0", 0.0)), 6),
        "fibonacci_61_8": round(float(fib_levels.get("61.8", 0.0)), 6),
        "fibonacci_tolerance": round(fib_tolerance, 6),
        "fibonacci_lookback": int(fib_window),
        "absorption_source": "ESTIMADO_OHLCV",
        "center_of_gravity": round(cog_value, 4),
        "fast_stochastic": round(fast_stoch_val, 2),
        "slow_stochastic": round(slow_stoch_val, 2),
        **diagnostics,
    }

    return {
        "ready": True,
        "direction": direction,
        "candidate_direction": candidate_direction,
        "confidence": confidence,
        "price": price,
        "indicators": indicators,
    }



def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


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


def dual_stochastic(df: pd.DataFrame, fast_p: int = 5, slow_p: int = 21):
    low_fast = df.low.rolling(fast_p, min_periods=fast_p).min()
    high_fast = df.high.rolling(fast_p, min_periods=fast_p).max()
    spread_fast = (high_fast - low_fast).replace(0, np.nan)
    fast_k = (
        (100 * (df.close - low_fast) / spread_fast).fillna(50).rolling(3).mean()
    )

    low_slow = df.low.rolling(slow_p, min_periods=slow_p).min()
    high_slow = df.high.rolling(slow_p, min_periods=slow_p).max()
    spread_slow = (high_slow - low_slow).replace(0, np.nan)
    slow_k = (
        (100 * (df.close - low_slow) / spread_slow).fillna(50).rolling(3).mean()
    )

    return fast_k, slow_k


def center_of_gravity(series: pd.Series, period: int = 10) -> pd.Series:
    weights = np.arange(1, period + 1)
    cog = series.rolling(period).apply(
        lambda w: np.dot(w[::-1], weights) / w.sum(), raw=True
    )
    return cog.bfill().fillna(series)


def _estimated_flow(df: pd.DataFrame, window: int = 12) -> float:
    spread = (df.high - df.low).replace(0, np.nan)
    pressure = ((df.close - df.open) / spread).clip(-1, 1).fillna(0)
    volume = (
        pd.to_numeric(
            df.get("volume", pd.Series(0, index=df.index)),
            errors="coerce",
        )
        .fillna(0)
        .clip(lower=0)
    )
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
        if highs[i] >= max(highs[i - 2 : i]) and highs[i] > max(
            highs[i + 1 : i + 3]
        ):
            piv_hi.append(highs[i])
        if lows[i] <= min(lows[i - 2 : i]) and lows[i] < min(
            lows[i + 1 : i + 3]
        ):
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
        float(
            pd.to_numeric(df.volume, errors="coerce").fillna(0).tail(20).mean()
        )
        if "volume" in df
        else 0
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
        "direction": "NEUTRO",
        "structure": "INDEFINIDA",
        "higher_high": False,
        "higher_low": False,
        "lower_high": False,
        "lower_low": False,
        "last_swing_high": 0.0,
        "last_swing_low": 0.0,
        "breakout": "NONE",
    }
    if len(df) < 12 or not np.isfinite(atr_value) or atr_value <= 0:
        return empty

    highs = df.high.astype(float).to_numpy()
    lows = df.low.astype(float).to_numpy()
    pivot_highs, pivot_lows = [], []
    for idx in range(max(2, len(df) - 80), len(df) - 2):
        if highs[idx] >= max(highs[idx - 2 : idx]) and highs[idx] > max(
            highs[idx + 1 : idx + 3]
        ):
            pivot_highs.append((idx, float(highs[idx])))
        if lows[idx] <= min(lows[idx - 2 : idx]) and lows[idx] < min(
            lows[idx + 1 : idx + 3]
        ):
            pivot_lows.append((idx, float(lows[idx])))

    tolerance = max(
        atr_value * 0.08, abs(float(df.close.iloc[-1])) * 0.00001
    )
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
        "direction": direction,
        "structure": structure,
        "higher_high": bool(hh),
        "higher_low": bool(hl),
        "lower_high": bool(lh),
        "lower_low": bool(ll),
        "last_swing_high": round(last_high, 8),
        "last_swing_low": round(last_low, 8),
        "breakout": breakout,
    }


def _pullback_analysis(
    df: pd.DataFrame,
    trend_direction: str,
    ema20_value: float,
    atr_value: float,
    fib_zone: str,
    bullish_reversal: bool,
    bearish_reversal: bool,
) -> dict:
    result = {
        "detected": False,
        "direction": "NEUTRO",
        "zone": "NONE",
        "strength": 0,
    }
    if len(df) < 5 or atr_value <= 0 or trend_direction not in ("CALL", "PUT"):
        return result

    recent = df.tail(5)
    price = float(df.close.iloc[-1])
    previous_close = float(df.close.iloc[-2])
    tolerance = atr_value * 0.45

    if trend_direction == "CALL":
        extreme = float(recent.low.min())
        ema_retest = abs(extreme - ema20_value) <= tolerance
        reversal = bullish_reversal and price > previous_close
    else:
        extreme = float(recent.high.max())
        ema_retest = abs(extreme - ema20_value) <= tolerance
        reversal = bearish_reversal and price < previous_close

    fib_retest = fib_zone in ("38.2", "50.0", "61.8")
    zone = (
        "EMA20_FIBONACCI"
        if ema_retest and fib_retest
        else "EMA20"
        if ema_retest
        else "FIBONACCI"
        if fib_retest
        else "NONE"
    )
    detected = zone != "NONE" and reversal
    if detected:
        strength = 55 + (20 if ema_retest else 0) + (15 if fib_retest else 0)
        return {
            "detected": True,
            "direction": trend_direction,
            "zone": zone,
            "strength": min(100, strength),
        }
    result["zone"] = zone
    return result


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)

    atr = wilder_atr(high, low, close, period)
    plus_sm = (
        plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    )
    minus_sm = (
        minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    )
    positive_directional_component = (100 * plus_sm / atr.replace(0, np.nan)).fillna(0)
    negative_directional_component = (100 * minus_sm / atr.replace(0, np.nan)).fillna(0)
    dx = (
        100
        * (positive_directional_component - negative_directional_component).abs()
        / (positive_directional_component + negative_directional_component).replace(0, np.nan)
    ).fillna(0)
    adx = (
        dx.ewm(alpha=1 / period, adjust=False, min_periods=period)
        .mean()
        .fillna(0)
    )
    return adx, atr


def _flow_diagnostics(
    df: pd.DataFrame, atr_value: float, window: int = 20
) -> dict:
    recent = df.tail(window).copy()
    spread = (recent.high - recent.low).replace(0, np.nan)
    body_ratio = ((recent.close - recent.open).abs() / spread).clip(0, 1).fillna(0)
    candle_top = recent[["open", "close"]].max(axis=1)
    candle_bottom = recent[["open", "close"]].min(axis=1)
    upper_wick_ratio = ((recent.high - candle_top) / spread).clip(0, 1).fillna(0)
    lower_wick_ratio = ((candle_bottom - recent.low) / spread).clip(0, 1).fillna(0)
    wick_rejection = (lower_wick_ratio - upper_wick_ratio).clip(-1, 1)
    volume = (
        pd.to_numeric(
            recent.get("volume", pd.Series(0, index=recent.index)),
            errors="coerce",
        )
        .fillna(0)
        .clip(lower=0)
    )

    vol_ref = float(volume.median()) if len(volume) else 0.0
    last_vol = float(volume.iloc[-1]) if len(volume) else 0.0
    last_body = float(body_ratio.iloc[-1]) if len(body_ratio) else 0.0
    volume_ratio = last_vol / vol_ref if vol_ref > 0 else 0.0
    absorption = bool(vol_ref > 0 and volume_ratio >= 1.5 and last_body <= 0.30)
    last_range = (
        float(spread.iloc[-1])
        if len(spread) and pd.notna(spread.iloc[-1])
        else 0.0
    )
    displacement_atr = last_range / atr_value if atr_value > 0 else 0.0
    impact = (
        (last_range / atr_value) / max(volume_ratio, 0.25)
        if atr_value > 0
        else 0.0
    )

    last_signed_body = (
        float((recent.close.iloc[-1] - recent.open.iloc[-1]) / spread.iloc[-1])
        if len(recent) and pd.notna(spread.iloc[-1])
        else 0.0
    )
    last_upper = float(upper_wick_ratio.iloc[-1]) if len(upper_wick_ratio) else 0.0
    last_lower = float(lower_wick_ratio.iloc[-1]) if len(lower_wick_ratio) else 0.0
    buyer_strength = min(
        100,
        max(0, int(max(last_signed_body, 0.0) * 70 + last_lower * 30)),
    )
    seller_strength = min(
        100, max(0, int(max(-last_signed_body, 0.0) * 70 + last_upper * 30))
    )
    if buyer_strength - seller_strength >= 15:
        candle_strength_direction, candle_strength_label = (
            "CALL",
            "FORCA_COMPRADORA",
        )
    elif seller_strength - buyer_strength >= 15:
        candle_strength_direction, candle_strength_label = (
            "PUT",
            "FORCA_VENDEDORA",
        )
    elif last_lower - last_upper >= 0.20:
        candle_strength_direction, candle_strength_label = (
            "CALL",
            "REJEICAO_COMPRADORA",
        )
    elif last_upper - last_lower >= 0.20:
        candle_strength_direction, candle_strength_label = (
            "PUT",
            "REJEICAO_VENDEDORA",
        )
    else:
        candle_strength_direction, candle_strength_label = "NEUTRO", "EQUILIBRIO"

    return {
        "absorption_detected": absorption,
        "absorption_strength": round(
            min(100.0, volume_ratio * (1 - last_body) * 35), 1
        ),
        "volume_ratio": round(volume_ratio, 2),
        "candle_body_ratio": round(last_body, 3),
        "candle_upper_wick_ratio": round(last_upper, 3),
        "candle_lower_wick_ratio": round(last_lower, 3),
        "candle_wick_rejection": round(
            float(wick_rejection.iloc[-1]), 3
        )
        if len(wick_rejection)
        else 0.0,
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
    body_pressure = ((recent.close - recent.open) / spread).clip(-1, 1).fillna(0.0)

    candle_top = recent[["open", "close"]].max(axis=1)
    candle_bottom = recent[["open", "close"]].min(axis=1)
    upper_wick = ((recent.high - candle_top) / spread).clip(0, 1).fillna(0.0)
    lower_wick = ((candle_bottom - recent.low) / spread).clip(0, 1).fillna(0.0)
    wick_pressure = (lower_wick - upper_wick).clip(-1, 1)
    candle_pressure = (0.70 * body_pressure + 0.30 * wick_pressure).clip(-1, 1)

    volume = (
        pd.to_numeric(
            recent.get("volume", pd.Series(0.0, index=recent.index)),
            errors="coerce",
        )
        .fillna(0.0)
        .clip(lower=0.0)
    )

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
        signed_volume / float(volume.sum()) if volume_available else market_flow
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
        "CALL" if value >= 0.08 else "PUT" if value <= -0.08 else "NEUTRO"
        for value in active_values
    ]
    bullish = directional_votes.count("CALL")
    bearish = directional_votes.count("PUT")
    majority = len(directional_votes) // 2 + 1

    direction = (
        "CALL"
        if bullish >= majority
        else "PUT"
        if bearish >= majority
        else "NEUTRO"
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
        "CALL"
        if normalized >= 0.015
        else "PUT"
        if normalized <= -0.015
        else "NEUTRO"
    )
    return {
        "direction": direction,
        "slope_atr": normalized,
        "strength": min(100, int(abs(normalized) * 100)),
    }


def _advanced_structure_v5(df: pd.DataFrame, atr_value: float) -> dict:
    empty = {
        "price_action_pattern": "NONE",
        "price_action_direction": "NEUTRO",
        "bos_choch": "NONE",
        "smc_structure_direction": "NEUTRO",
        "liquidity_sweep": "NONE",
        "liquidity_sweep_direction": "NEUTRO",
        "sweep_level": 0.0,
        "order_block": "NONE",
        "order_block_low": 0.0,
        "order_block_high": 0.0,
        "order_block_direction": "NEUTRO",
        "fvg": "NONE",
        "fvg_low": 0.0,
        "fvg_high": 0.0,
        "fvg_direction": "NEUTRO",
        "smc_score_call": 0,
        "smc_score_put": 0,
        "smc_score": 0,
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
        if h[k] >= max(h[k - 2 : k]) and h[k] > max(h[k + 1 : k + 3]):
            ph.append((k, h[k]))
        if l[k] <= min(l[k - 2 : k]) and l[k] < min(l[k + 1 : k + 3]):
            pl.append((k, l[k]))
    last_hi = ph[-1][1] if ph else None
    last_lo = pl[-1][1] if pl else None

    out = dict(empty)
    body = abs(c[last] - o[last])
    rng = max(h[last] - l[last], 1e-12)
    upper = h[last] - max(o[last], c[last])
    lower = min(o[last], c[last]) - l[last]
    prev_body_low, prev_body_high = min(o[prev], c[prev]), max(o[prev], c[prev])
    if (
        c[last] > o[last]
        and c[prev] < o[prev]
        and min(o[last], c[last]) <= prev_body_low
        and max(o[last], c[last]) >= prev_body_high
    ):
        out["price_action_pattern"], out["price_action_direction"] = (
            "BULLISH_ENGULFING",
            "CALL",
        )
    elif (
        c[last] < o[last]
        and c[prev] > o[prev]
        and min(o[last], c[last]) <= prev_body_low
        and max(o[last], c[last]) >= prev_body_high
    ):
        out["price_action_pattern"], out["price_action_direction"] = (
            "BEARISH_ENGULFING",
            "PUT",
        )
    elif lower / rng >= 0.58 and body / rng <= 0.35 and c[last] >= o[last]:
        out["price_action_pattern"], out["price_action_direction"] = (
            "BULLISH_PIN_BAR",
            "CALL",
        )
    elif upper / rng >= 0.58 and body / rng <= 0.35 and c[last] <= o[last]:
        out["price_action_pattern"], out["price_action_direction"] = (
            "BEARISH_PIN_BAR",
            "PUT",
        )
    elif (h[prev] - l[prev]) < (h[prev - 1] - l[prev - 1]) and c[last] > h[prev]:
        out["price_action_pattern"], out["price_action_direction"] = (
            "INSIDE_BAR_BREAK_UP",
            "CALL",
        )
    elif (h[prev] - l[prev]) < (h[prev - 1] - l[prev - 1]) and c[last] < l[prev]:
        out["price_action_pattern"], out["price_action_direction"] = (
            "INSIDE_BAR_BREAK_DOWN",
            "PUT",
        )

    bullish_structure = (
        len(ph) >= 2
        and len(pl) >= 2
        and ph[-1][1] > ph[-2][1] + tol
        and pl[-1][1] > pl[-2][1] + tol
    )
    bearish_structure = (
        len(ph) >= 2
        and len(pl) >= 2
        and ph[-1][1] < ph[-2][1] - tol
        and pl[-1][1] < pl[-2][1] - tol
    )
    if last_hi is not None and c[last] > last_hi + tol:
        out["bos_choch"] = (
            "BULLISH_CHOCH" if bearish_structure else "BULLISH_BOS"
        )
        out["smc_structure_direction"] = "CALL"
    elif last_lo is not None and c[last] < last_lo - tol:
        out["bos_choch"] = (
            "BEARISH_CHOCH" if bullish_structure else "BEARISH_BOS"
        )
        out["smc_structure_direction"] = "PUT"

    if last_hi is not None and h[last] > last_hi + tol and c[last] < last_hi:
        out["liquidity_sweep"], out["liquidity_sweep_direction"] = (
            "BUY_SIDE_SWEEP",            "PUT",
        )
        out["sweep_level"] = float(last_hi)
    elif last_lo is not None and l[last] < last_lo - tol and c[last] > last_lo:
        out["liquidity_sweep"], out["liquidity_sweep_direction"] = (
            "SELL_SIDE_SWEEP",
            "CALL",
        )
        out["sweep_level"] = float(last_lo)

    if l[last] > h[last - 2] + tol:
        out["fvg"], out["fvg_low"], out["fvg_high"], out["fvg_direction"] = (
            "BULLISH_FVG",
            float(h[last - 2]),
            float(l[last]),
            "CALL",
        )
    elif h[last] < l[last - 2] - tol:
        out["fvg"], out["fvg_low"], out["fvg_high"], out["fvg_direction"] = (
            "BEARISH_FVG",
            float(h[last]),
            float(l[last - 2]),
            "PUT",
        )

    search_start = max(1, last - 8)
    for k in range(last - 1, search_start - 1, -1):
        displacement = abs(c[last] - c[k])
        if displacement < atr_value * 1.0:
            continue
        if c[last] > c[k] and c[k] < o[k]:
            out["order_block"], out["order_block_direction"] = (
                "BULLISH_ORDER_BLOCK",
                "CALL",
            )
            out["order_block_low"], out["order_block_high"] = float(
                l[k]
            ), float(h[k])
            break
        if c[last] < c[k] and c[k] > o[k]:
            out["order_block"], out["order_block_direction"] = (
                "BEARISH_ORDER_BLOCK",
                "PUT",
            )
            out["order_block_low"], out["order_block_high"] = float(
                l[k]
            ), float(h[k])
            break

    scores = {"CALL": 0, "PUT": 0}
    for key, weight in (
        ("price_action_direction", 2),
        ("smc_structure_direction", 3),
        ("liquidity_sweep_direction", 3),
        ("order_block_direction", 1),
        ("fvg_direction", 1),
    ):
        side = out[key]
        if side in scores:
            scores[side] += weight
    out["smc_score_call"], out["smc_score_put"] = scores["CALL"], scores["PUT"]
    out["smc_score"] = scores["CALL"] - scores["PUT"]
    out["smc_confluence"] = (
        "CALL"
        if scores["CALL"] >= scores["PUT"] + 2
        else "PUT"
        if scores["PUT"] >= scores["CALL"] + 2
        else "NEUTRO"
    )
    return out


def macd_indicator(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD padrão 12/26/9; reutiliza a EMA já definida no módulo."""
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = macd_line.ewm(
        span=signal, adjust=False, min_periods=signal
    ).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


Direction = Literal["CALL", "PUT", "NEUTRO"]


def _analyze_breakout_ma_rsi(candles: list[dict]) -> dict:
    """Estratégia de rompimento confirmada por médias móveis e RSI.

    Usa somente candles fechados recebidos pelo chamador. O rompimento é
    medido contra a máxima/mínima das 20 velas anteriores, sem incluir
    a vela avaliada. Mantém o contrato de retorno usado pelo server.py.
    """
    if not isinstance(candles, (list, tuple)) or len(candles) < 102:
        return {
            "ready": False,
            "reason": "Candles insuficientes para EMA 100 e rompimento.",
            "direction": "NEUTRO",
            "candidate_direction": "NEUTRO",
            "confidence": 0,
            "price": 0.0,
            "indicators": {},
        }

    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        if col not in df:
            return {
                "ready": False,
                "reason": f"Campo obrigatório ausente: {col}",
                "direction": "NEUTRO",
                "candidate_direction": "NEUTRO",
                "confidence": 0,
                "price": 0.0,
                "indicators": {},
            }
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    valid = (
        (df.high >= df[["open", "close", "low"]].max(axis=1))
        & (df.low <= df[["open", "close", "high"]].min(axis=1))
    )
    df = df.loc[valid].reset_index(drop=True)
    if len(df) < 102:
        return {
            "ready": False,
            "reason": "Candles válidos insuficientes para EMA 100.",
            "direction": "NEUTRO",
            "candidate_direction": "NEUTRO",
            "confidence": 0,
            "price": float(df.close.iloc[-1]) if len(df) else 0.0,
            "indicators": {},
        }

    close, high, low = df.close, df.high, df.low
    ema9, ema20, ema100 = ema(close, 9), ema(close, 20), ema(close, 100)
    rsi14 = rsi(close, 14)
    i = len(df) - 1
    price = float(close.iloc[i])
    previous_close = float(close.iloc[i - 1])
    e9, e20, e100 = float(ema9.iloc[i]), float(ema20.iloc[i]), float(ema100.iloc[i])
    e9_prev, e20_prev = float(ema9.iloc[i - 1]), float(ema20.iloc[i - 1])
    e100_prev = float(ema100.iloc[i - 3])
    rsi_value = float(rsi14.iloc[i])

    # A janela de referência termina na vela anterior: evita usar a própria
    # vela de rompimento para definir a resistência/suporte.
    lookback = 20
    # Exclui as três velas mais recentes da faixa de referência. Assim,
    # a confirmação permanece estável durante a janela de consenso 2-de-3
    # do scanner, sem contar a vela avaliada como resistência/suporte.
    reference_end = i - 2
    reference_start = reference_end - lookback
    prior_high = float(high.iloc[reference_start:reference_end].max())
    prior_low = float(low.iloc[reference_start:reference_end].min())
    bullish_breakout = price > prior_high
    bearish_breakout = price < prior_low

    ma_bull = e9 > e20 and e20 > e100 and e9 > e9_prev and e20 > e20_prev
    ma_bear = e9 < e20 and e20 < e100 and e9 < e9_prev and e20 < e20_prev
    # RSI confirma momentum, mas evita entradas já muito esticadas.
    rsi_bull = 52.0 <= rsi_value <= 72.0
    rsi_bear = 28.0 <= rsi_value <= 48.0

    direction = "NEUTRO"
    breakout = "NONE"
    if bullish_breakout and ma_bull and rsi_bull:
        direction, breakout = "CALL", "ROMPIMENTO_ALTA"
    elif bearish_breakout and ma_bear and rsi_bear:
        direction, breakout = "PUT", "ROMPIMENTO_BAIXA"

    confirmations = sum((
        bullish_breakout if direction == "CALL" else bearish_breakout if direction == "PUT" else False,
        ma_bull if direction == "CALL" else ma_bear if direction == "PUT" else False,
        rsi_bull if direction == "CALL" else rsi_bear if direction == "PUT" else False,
    ))
    breakout_distance = (
        (price - prior_high) / max(abs(prior_high), 1e-12) * 10000
        if direction == "CALL"
        else (prior_low - price) / max(abs(prior_low), 1e-12) * 10000
        if direction == "PUT"
        else 0.0
    )
    confidence = (
        min(95, 62 + int(min(max(breakout_distance, 0.0), 20) * 0.8)
            + (8 if abs(e9 - e20) > 0 else 0)
            + (5 if (58 <= rsi_value <= 68 if direction == "CALL"
                     else 32 <= rsi_value <= 42) else 0))
        if direction != "NEUTRO" else 0
    )

    indicators = {
        "strategy_version": "BREAKOUT_MA_RSI_V1",
        "breakout": breakout,
        "breakout_lookback": lookback,
        "breakout_resistance": round(prior_high, 8),
        "breakout_support": round(prior_low, 8),
        "breakout_distance_bps": round(breakout_distance, 2),
        "ema9": round(e9, 8),
        "ema20": round(e20, 8),
        "ema100": round(e100, 8),
        "ema_confirmation": "CALL" if ma_bull else "PUT" if ma_bear else "NEUTRO",
        "ema100_direction": "CALL" if price > e100 and e100 > e100_prev
                            else "PUT" if price < e100 and e100 < e100_prev else "NEUTRO",
        "rsi": round(rsi_value, 2),
        "rsi_period": 14,
        "rsi_status": "COMPRA" if rsi_bull else "VENDA" if rsi_bear else "NEUTRO",
        "rsi_overbought": 72,
        "rsi_oversold": 28,
        "entry_confirmations": int(confirmations),
        "entry_filter_passed": direction in ("CALL", "PUT"),
        "candidate_direction": direction,
        "final_entry_confirmation": "APPROVED" if direction in ("CALL", "PUT") else "NO_CANDIDATE",
        "final_entry_confirmation_passed": direction in ("CALL", "PUT"),
        "final_entry_confirmation_reason": (
            "ROMPIMENTO_MA_RSI_CONFIRMADOS" if direction in ("CALL", "PUT")
            else "AGUARDANDO_ROMPIMENTO_COM_TENDENCIA_E_RSI_ALINHADOS"
        ),
        "entry_filter_reasons": [] if direction in ("CALL", "PUT") else [
            "ROMPIMENTO_MA_RSI_NAO_ALINHADOS"
        ],
        "flow_direction": "NAO_UTILIZADO",
        "signal_mode": "BREAKOUT" if direction in ("CALL", "PUT") else "NONE",
        "brain_score": int(confidence),
    }
    return {
        "ready": True,
        "direction": direction,
        "candidate_direction": direction,
        "confidence": int(confidence),
        "price": price,
        "indicators": indicators,
    }

def _analyze_legacy_filters(candles: list[dict]) -> dict:
    # Estado padrão defensivo: scanner nunca deve falhar por variável de
    # reversão não inicializada, mesmo em caminhos sem gatilho RSI/KDJ.
    reversal_alert_waiting_next_candle = False
    reversal_alert_active = False
    reversal_alert_confirmed = False
    reversal_alert_direction = "NEUTRO"

    if not isinstance(candles, (list, tuple)) or len(candles) < 100:
        return {"ready": False, "reason": "Candles insuficientes para EMA 100"}

    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        if col not in df:
            return {"ready": False, "reason": f"Campo obrigatório ausente: {col}"}
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "volume" not in df:
        df["volume"] = 0.0
    df["volume"] = (
        pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(
        drop=True
    )
    valid = (df.high >= df[["open", "close", "low"]].max(axis=1)) & (
        df.low <= df[["open", "close", "high"]].min(axis=1)
    )
    df = df.loc[valid].reset_index(drop=True)

    if len(df) < 100:
        return {
            "ready": False,
            "reason": "Candles válidos insuficientes para EMA 100",
        }

    close, high, low = df.close, df.high, df.low
    # Médias 9/20/50 definem alinhamento e EMA 100 fornece contexto macro.
    ma9, ma20, ma50, ma100 = (
        ema(close, 9), ema(close, 20), ema(close, 50), ema(close, 100)
    )
    macd_line, macd_signal, macd_histogram = macd_indicator(
        close, fast=12, slow=26, signal=9
    )

    rsi14 = rsi(close, 14)
    cog_series = center_of_gravity(close, period=10)
    k, d, j = kdj_custom(high, low, close, period=21)
    fast_stoch, slow_stoch = dual_stochastic(df, fast_p=5, slow_p=21)

    adx_series, atr_series = _adx(high, low, close, 14)

    i, ip = len(df) - 1, len(df) - 2
    price = float(close.iloc[i])
    atr_value = (
        float(atr_series.iloc[i]) if pd.notna(atr_series.iloc[i]) else 0.0
    )

    ma9_value, ma20_value, ma50_value, ma100_value = (
        float(ma9.iloc[i]),
        float(ma20.iloc[i]),
        float(ma50.iloc[i]),
        float(ma100.iloc[i]),
    )
    ma50_previous_bar = float(ma50.iloc[ip])
    ema50_bull = bool(price > ma50_value and ma50_value >= ma50_previous_bar)
    ema50_bear = bool(price < ma50_value and ma50_value <= ma50_previous_bar)

    macd_value = float(macd_line.iloc[i])
    macd_signal_value = float(macd_signal.iloc[i])
    macd_hist_value = float(macd_histogram.iloc[i])
    macd_hist_previous = float(macd_histogram.iloc[ip])
    macd_bull = bool(
        np.isfinite(macd_value) and np.isfinite(macd_signal_value)
        and macd_value > macd_signal_value and macd_hist_value > 0
        and macd_hist_value >= macd_hist_previous
    )
    macd_bear = bool(
        np.isfinite(macd_value) and np.isfinite(macd_signal_value)
        and macd_value < macd_signal_value and macd_hist_value < 0
        and macd_hist_value <= macd_hist_previous
    )
    macd_direction = "CALL" if macd_bull else "PUT" if macd_bear else "NEUTRO"
    rsi_value = float(rsi14.iloc[i])
    rsi_previous = float(rsi14.iloc[ip])
    rsi_before_previous = float(rsi14.iloc[i - 2])
    cog_value = float(cog_series.iloc[i])
    k_now, d_now, j_now = float(k.iloc[i]), float(d.iloc[i]), float(j.iloc[i])
    k_previous, d_previous = float(k.iloc[ip]), float(d.iloc[ip])
    k_before_previous = float(k.iloc[i - 2])
    j_previous = float(j.iloc[ip])
    j_before_previous = float(j.iloc[i - 2])
    j_crosses_up_kd = bool(
        j_previous <= min(k_previous, d_previous)
        and j_now > max(k_now, d_now)
    )
    j_crosses_down_kd = bool(
        j_previous >= max(k_previous, d_previous)
        and j_now < min(k_now, d_now)
    )
    fast_stoch_val, slow_stoch_val = float(fast_stoch.iloc[i]), float(
        slow_stoch.iloc[i]
    )

    flow_data = _flow_components(df)
    trend_data = _trend_component(close, atr_value)
    flow_direction = flow_data["direction"]
    trend_direction = trend_data["direction"]
    flow = flow_data["pressure"]
    flow_strength = flow_data["strength"]

    direction_votes = [trend_direction] + flow_data["directional_votes"]
    direction_bullish_votes = direction_votes.count("CALL")
    direction_bearish_votes = direction_votes.count("PUT")
    direction_majority = len(direction_votes) // 2 + 1

    direction: Direction = (
        "CALL"
        if direction_bullish_votes >= direction_majority
        else "PUT"
        if direction_bearish_votes >= direction_majority
        else "NEUTRO"
    )
    direction_strength = min(
        100,
        int(
            abs(
                sum(
                    1 if v == "CALL" else -1 if v == "PUT" else 0
                    for v in direction_votes
                )
                / len(direction_votes)
            )
            * 100
        ),
    )

    ma9_previous = float(ma9.iloc[i - 3])
    ma20_previous = float(ma20.iloc[i - 3])

    ema100_previous = float(ma100.iloc[i - 3])
    ema100_direction = (
        "CALL"
        if price > ma100_value and ma100_value > ema100_previous
        else "PUT"
        if price < ma100_value and ma100_value < ema100_previous
        else "NEUTRO"
    )
    ema100_bull = ema100_direction == "CALL"
    ema100_bear = ema100_direction == "PUT"

    ema_spread_atr = (
        abs(ma9_value - ma20_value) / atr_value if atr_value > 0 else 0.0
    )
    ema_slope_atr = (
        abs(ma9_value - ma9_previous) / atr_value if atr_value > 0 else 0.0
    )

    adx_value = float(adx_series.iloc[i])
    sideways = bool(adx_value < 16)

    atr_reference = atr_series.tail(50).dropna()
    atr_median = float(atr_reference.median()) if len(atr_reference) else 0.0
    atr_ratio = atr_value / atr_median if atr_median > 0 else 1.0
    volatility_too_low = bool(atr_median > 0 and atr_ratio < 0.35)
    volatility_spike = bool(atr_median > 0 and atr_ratio > 2.50)

    trend_strength = (
        "FORTE"
        if adx_value >= 25
        else "MODERADA"
        if adx_value >= 20
        else "FRACA"
        if adx_value >= 16
        else "LATERAL"
    )


    # RSI 14 preservado. Entre 20 e 28, a direção é avaliada:
    # subindo favorece CALL; caindo permanece em observação perto da sobrevenda,
    # sem ser convertido automaticamente em sinal de PUT.
    rsi_rising = rsi_value > rsi_previous
    rsi_falling = rsi_value < rsi_previous
    rsi_ma = sma(rsi14, 9)
    rsi_ma_value = float(rsi_ma.iloc[i])
    rsi_ma_previous = float(rsi_ma.iloc[ip])
    rsi_ma_rising = bool(
        np.isfinite(rsi_ma_value)
        and np.isfinite(rsi_ma_previous)
        and rsi_ma_value > rsi_ma_previous
    )
    rsi_ma_falling = bool(
        np.isfinite(rsi_ma_value)
        and np.isfinite(rsi_ma_previous)
        and rsi_ma_value < rsi_ma_previous
    )
    rsi_near_oversold = bool(20.0 <= rsi_value <= 28.0)
    rsi_near_oversold_falling = bool(rsi_near_oversold and rsi_falling)
    rsi_near_oversold_rising = bool(rsi_near_oversold and rsi_rising)
    # A faixa de 50 é uma condição especial: só vira CALL quando o KDJ
    # está em sobrevenda, a linha K sobe e a média do RSI também aponta para cima.
    rsi_at_50_zone = bool(49.5 <= rsi_value <= 50.5)
    rsi_bear = bool((rsi_value >= 50.0 and rsi_falling) or (rsi_value >= 77.0 and rsi_falling))
    adx_confirms = adx_value >= 16

    ma9_previous_bar = float(ma9.iloc[ip])
    ma20_previous_bar = float(ma20.iloc[ip])
    ema_cross_up = bool(ma9_previous_bar <= ma20_previous_bar and ma9_value > ma20_value)
    ema_cross_down = bool(ma9_previous_bar >= ma20_previous_bar and ma9_value < ma20_value)
    ema_gap_now = ma9_value - ma20_value
    ema_gap_previous = ma9_previous_bar - ma20_previous_bar
    ema_gap_signed_atr = ema_gap_now / atr_value if atr_value > 0 else 0.0
    ema_gap_expansion_atr = (
        (abs(ema_gap_now) - abs(ema_gap_previous)) / atr_value
        if atr_value > 0 else 0.0
    )
    ma_bull = (
        ma9_value > ma20_value
        and ma9_value > ma9_previous_bar
        and ma20_value >= ma20_previous_bar
    )
    ma_bear = (
        ma9_value < ma20_value
        and ma9_value < ma9_previous_bar
        and ma20_value <= ma20_previous_bar
    )
    ema_flow_bull = (
        ma9_value > ma9_previous_bar
        and ma20_value >= ma20_previous_bar
        and (ma9_value >= ma20_value or ema_gap_now > ema_gap_previous)
    )
    ema_flow_bear = (
        ma9_value < ma9_previous_bar
        and ma20_value <= ma20_previous_bar
        and (ma9_value <= ma20_value or ema_gap_now < ema_gap_previous)
    )
    ema_direction = "CALL" if ma_bull else ("PUT" if ma_bear else "NEUTRO")

    # A linha rápida K define o gatilho direcional; não exige cruzamento K/D.
    kdj_flow_bull = bool(k_now > k_previous)
    kdj_flow_bear = bool(k_now < k_previous)
    # A linha J identifica os extremos próprios do KDJ.
    kdj_overbought = bool(118.0 <= j_now <= 133.0)
    kdj_oversold = bool(-33.0 <= j_now <= 3.0)
    kdj_bull = kdj_flow_bull
    kdj_bear = kdj_flow_bear
    kdj_direction = "CALL" if kdj_bull else ("PUT" if kdj_bear else "NEUTRO")

    # Gatilho prioritário de reversão nos extremos do RSI.
    # A média rápida precisa começar a virar; não exige cruzamento EMA 9/20
    # nem que os candles anteriores já tenham mudado de direção.
    fast_ma_turning_up = bool(ma9_value > ma9_previous_bar)
    fast_ma_turning_down = bool(ma9_value < ma9_previous_bar)
    rsi_extreme_call_trigger = bool(
        rsi_value <= 23.0 and rsi_rising and kdj_flow_bull and fast_ma_turning_up
    )
    rsi_extreme_put_trigger = bool(
        rsi_value >= 77.0 and rsi_falling and kdj_flow_bear and fast_ma_turning_down
    )
    rsi_50_call_aligned = bool(
        rsi_at_50_zone and kdj_oversold and kdj_flow_bull and rsi_ma_rising
    )
    # Na faixa de 50, K descendente + média do RSI descendente indica pressão
    # vendedora de curto prazo, mesmo que a tendência maior ainda seja de alta.
    rsi_50_put_aligned = bool(
        rsi_at_50_zone and kdj_flow_bear and rsi_ma_falling
    )
    rsi_bull = bool(
        rsi_50_call_aligned
        if rsi_at_50_zone
        else ((rsi_value < 49.5 and rsi_rising) or (rsi_value <= 23.0 and rsi_rising))
    )
    rsi_bear = bool(
        rsi_50_put_aligned
        if rsi_at_50_zone
        else ((rsi_value > 50.5 and rsi_falling) or (rsi_value >= 77.0 and rsi_falling))
    )

    # O alinhamento bruto é refinado depois da leitura do candle: a inclinação
    # simultânea de RSI/KDJ, sozinha, não deve disparar um sinal antecipado.
    rsi_kdj_bullish_alignment = False
    rsi_kdj_bearish_alignment = False

    confirms_for = {
        "CALL": [
            rsi_bull,
            adx_confirms,
            kdj_bull,
            ma_bull,
            ema100_bull,
        ],
        "PUT": [
            rsi_bear,
            adx_confirms,
            kdj_bear,
            ma_bear,
            ema100_bear,
        ],
    }
    confirm_count = (
        sum(bool(x) for x in confirms_for[direction])
        if direction != "NEUTRO"
        else 0
    )

    distance_from_ema20_atr = (
        (price - ma20_value) / atr_value if atr_value > 0 else 0.0
    )
    previous_price = float(close.iloc[ip])
    last_open = float(df.open.iloc[i])
    last_close = float(df.close.iloc[i])
    last_high = float(df.high.iloc[i])
    last_low = float(df.low.iloc[i])
    candle_range = max(last_high - last_low, 1e-12)
    lower_wick = min(last_open, last_close) - last_low
    upper_wick = last_high - max(last_open, last_close)

    bullish_reversal_candle = last_close > last_open and (
        lower_wick / candle_range >= 0.25 or last_close > previous_price
    )
    bearish_reversal_candle = last_close < last_open and (
        upper_wick / candle_range >= 0.25 or last_close < previous_price
    )

    # Três leituras complementares: reversão antecipada RSI/KDJ, pullback
    # à EMA20 na direção da tendência e rejeição da região central do RSI (50).
    # A EMA20 é tratada como zona, com tolerância proporcional ao ATR.
    ema20_retest_tolerance = max(atr_value * 0.45, abs(price) * 0.00005)
    recent_five = df.tail(5)
    recent_high_five = float(recent_five.high.max())
    recent_low_five = float(recent_five.low.min())
    price_rejecting_ema20_put = bool(
        trend_direction == "PUT"
        and abs(recent_high_five - ma20_value) <= ema20_retest_tolerance
        and price < ma20_value
        and (bearish_reversal_candle or price < previous_price)
    )
    price_rejecting_ema20_call = bool(
        trend_direction == "CALL"
        and abs(recent_low_five - ma20_value) <= ema20_retest_tolerance
        and price > ma20_value
        and (bullish_reversal_candle or price > previous_price)
    )
    pullback_ema20_put = bool(price_rejecting_ema20_put and kdj_flow_bear)
    pullback_ema20_call = bool(price_rejecting_ema20_call and kdj_flow_bull)

    rsi_recent_before = rsi14.iloc[max(0, i - 3):i]
    rsi_recent_touched_50 = bool(
        len(rsi_recent_before) and
        ((rsi_recent_before >= 47.0) & (rsi_recent_before <= 53.0)).any()
    )
    rsi50_rejection_put = bool(
        rsi_recent_touched_50
        and rsi_value < 49.5
        and rsi_falling
        and kdj_flow_bear
        and price_rejecting_ema20_put
    )
    rsi50_rejection_call = bool(
        rsi_recent_touched_50
        and rsi_value > 50.5
        and rsi_rising
        and kdj_flow_bull
        and price_rejecting_ema20_call
    )

    # Gatilho principal: RSI e linha J precisam concordar.
    # J deve cruzar K e D juntos; não há exigência de RSI em 10/90,
    # nem confirmação por candle, EMA ou fluxo.
    rsi_kdj_bullish_alignment = bool(rsi_rising and j_crosses_up_kd)
    rsi_kdj_bearish_alignment = bool(rsi_falling and j_crosses_down_kd)
    rsi_kdj_j_priority = bool(
        rsi_kdj_bullish_alignment or rsi_kdj_bearish_alignment
    )

    # Divergência forte entre EMA e momentum: bloqueia a direção das médias
    # no primeiro momento e exige confirmação pelo candle seguinte para virar.
    ema_bull_with_bearish_momentum = bool(ma_bull and rsi_falling and kdj_flow_bear)
    ema_bear_with_bullish_momentum = bool(ma_bear and rsi_rising and kdj_flow_bull)

    ma9_two_bars_ago = float(ma9.iloc[i - 2])
    ma20_two_bars_ago = float(ma20.iloc[i - 2])
    prior_ma_bull = bool(
        ma9.iloc[ip] > ma20.iloc[ip]
        and ma9.iloc[ip] > ma9_two_bars_ago
        and ma20.iloc[ip] >= ma20_two_bars_ago
    )
    prior_ma_bear = bool(
        ma9.iloc[ip] < ma20.iloc[ip]
        and ma9.iloc[ip] < ma9_two_bars_ago
        and ma20.iloc[ip] <= ma20_two_bars_ago
    )
    prior_rsi_falling = bool(rsi14.iloc[ip] < rsi14.iloc[i - 2])
    prior_rsi_rising = bool(rsi14.iloc[ip] > rsi14.iloc[i - 2])
    prior_kdj_falling = bool(k.iloc[ip] < k.iloc[i - 2])
    prior_kdj_rising = bool(k.iloc[ip] > k.iloc[i - 2])
    prior_bull_ema_bearish_momentum = bool(
        prior_ma_bull and prior_rsi_falling and prior_kdj_falling
    )
    prior_bear_ema_bullish_momentum = bool(
        prior_ma_bear and prior_rsi_rising and prior_kdj_rising
    )
    bearish_reversal_confirmed_after_bull_ema = bool(
        prior_bull_ema_bearish_momentum
        and bearish_reversal_candle
        and price < previous_price
    )
    bullish_reversal_confirmed_after_bear_ema = bool(
        prior_bear_ema_bullish_momentum
        and bullish_reversal_candle
        and price > previous_price
    )

    fib_window = min(100, len(df))
    fib_high = float(high.tail(fib_window).max())
    fib_low = float(low.tail(fib_window).min())
    fib_range = fib_high - fib_low
    fib_levels = {}
    fib_zone = "NONE"
    fib_position = 0.0
    fib_confirmation = False
    fib_direction = "NEUTRO"
    fib_tolerance = max(atr_value * 0.20, abs(price) * 0.00005)

    if fib_range > 0:
        fib_up = {
            "38.2": fib_high - fib_range * 0.382,
            "50.0": fib_high - fib_range * 0.500,
            "61.8": fib_high - fib_range * 0.618,
        }
        fib_down = {
            "38.2": fib_low + fib_range * 0.382,
            "50.0": fib_low + fib_range * 0.500,
            "61.8": fib_low + fib_range * 0.618,
        }
        fib_levels = fib_up if trend_direction == "CALL" else fib_down
        nearest_fib_name, nearest_fib_price = min(
            fib_levels.items(), key=lambda item: abs(price - item[1])
        )
        fib_position = (price - fib_low) / fib_range

        if abs(price - nearest_fib_price) <= fib_tolerance:
            fib_zone = nearest_fib_name
            fib_confirmation = (
                trend_direction == "CALL" and bullish_reversal_candle
            ) or (trend_direction == "PUT" and bearish_reversal_candle)
            if fib_confirmation:
                fib_direction = trend_direction
                if direction == fib_direction:
                    confirm_count += 1

    pullback_data = _pullback_analysis(
        df=df,
        trend_direction=trend_direction,
        ema20_value=ma20_value,
        atr_value=atr_value,
        fib_zone=fib_zone,
        bullish_reversal=bullish_reversal_candle,
        bearish_reversal=bearish_reversal_candle,
    )
    if pullback_data["detected"] and direction == pullback_data["direction"]:
        confirm_count += 1

    market_structure = _market_structure_analysis(df, atr_value)

    # A EMA 9/20 orienta o contexto, mas não bloqueia a exceção RSI 50 + KDJ
    # em sobrevenda: com RSI alinhado e KDJ virando para cima, libera CALL
    # mesmo que as EMAs ainda estejam neutras ou apontando para baixo.
    rsi_50_kdj_call_override = bool(rsi_50_call_aligned)
    rsi_kdj_ema_call_trigger = bool(
        (ma_bull and kdj_flow_bull and rsi_bull)
        or rsi_50_kdj_call_override
    )
    rsi_kdj_ema_put_trigger = bool(ma_bear and kdj_flow_bear and rsi_bear)
    flow_call_conditions = {
        "ema9_20_rsi_kdj_aligned": rsi_kdj_ema_call_trigger,
        "kdj_fast_turning_up": bool(kdj_flow_bull),
        "ema9_20_turning_up": bool(ema_flow_bull),
        "ema100_uptrend": bool(ema100_bull),
    }
    flow_put_conditions = {
        "ema9_20_rsi_kdj_aligned": rsi_kdj_ema_put_trigger,
        "kdj_fast_turning_down": bool(kdj_flow_bear),
        "ema9_20_turning_down": bool(ema_flow_bear),
        "ema100_downtrend": bool(ema100_bear),
    }
    flow_call_confirmations = sum(flow_call_conditions.values())
    flow_put_confirmations = sum(flow_put_conditions.values())
    # Quatro leituras de fluxo passam a compor a confiança, não um veto.
    # Condição de fluxo é uma confluência, não uma trava de 3/4.
    # Duas evidências alinhadas já formam candidato; a qualidade final
    # continua sendo ponderada por preço, estrutura, fluxo e consenso 2-de-3.
    flow_call = flow_call_confirmations >= 2
    flow_put = flow_put_confirmations >= 2

    # Reversão direcional: avalia CALL e PUT em paralelo, sem exigir que
    # todos os filtros coincidam. RSI, KDJ, pilha EMA, preço/estrutura e
    # fluxo/volume são evidências; o fluxo OHLCV é estimado, não book real.
    # Retorno à média: RSI extremo alinhado ao extremo J do KDJ e à direção da linha K.
    kdj_reversal_put = bool(kdj_flow_bear and kdj_overbought)
    kdj_reversal_call = bool(kdj_flow_bull and kdj_oversold)
    rsi_reversal_put = bool(rsi_value >= 77.0 and rsi_falling)
    rsi_reversal_call = bool(rsi_value <= 23.0 and rsi_rising)
    ema_stack_bull = bool(ma9_value > ma20_value > ma100_value)
    ema_stack_bear = bool(ma9_value < ma20_value < ma100_value)

    # A reversão é disparada no candle anterior (RSI extremo + cruzamento K/D)
    # e só é confirmada pelo candle seguinte, fechado na direção contrária.
    rsi_overbought_trigger_previous = bool(
        rsi_previous >= 77.0 and rsi_previous < rsi_before_previous
    )
    rsi_oversold_trigger_previous = bool(
        rsi_previous <= 23.0 and rsi_previous > rsi_before_previous
    )
    kdj_cross_down_previous = bool(
        k_previous < k_before_previous and 104.0 <= j_previous <= 134.0
    )
    kdj_cross_up_previous = bool(
        k_previous > k_before_previous and j_previous <= 2.0
    )
    ema_stack_bull_previous = bool(
        float(ma9.iloc[ip]) > float(ma20.iloc[ip]) > float(ma100.iloc[ip])
    )
    ema_stack_bear_previous = bool(
        float(ma9.iloc[ip]) < float(ma20.iloc[ip]) < float(ma100.iloc[ip])
    )
    next_candle_confirms_put = bool(
        last_close < last_open and last_close < previous_price
    )
    next_candle_confirms_call = bool(
        last_close > last_open and last_close > previous_price
    )

    structure_tolerance = max(atr_value * 0.65, abs(price) * 0.0001)
    last_swing_high = float(market_structure["last_swing_high"])
    last_swing_low = float(market_structure["last_swing_low"])
    near_resistance = bool(
        last_swing_high > 0
        and -structure_tolerance <= last_swing_high - price <= structure_tolerance
    )
    near_support = bool(
        last_swing_low > 0
        and -structure_tolerance <= price - last_swing_low <= structure_tolerance
    )
    last_three = df.tail(3)
    bearish_sequence = bool(
        len(last_three) == 3
        and int((last_three.close < last_three.open).sum()) >= 2
    )
    bullish_sequence = bool(
        len(last_three) == 3
        and int((last_three.close > last_three.open).sum()) >= 2
    )
    bearish_price_evidence = bool(bearish_reversal_candle or bearish_sequence)
    bullish_price_evidence = bool(bullish_reversal_candle or bullish_sequence)
    bearish_structure_evidence = bool(
        near_resistance or market_structure["lower_high"]
        or market_structure["lower_low"]
        or market_structure["direction"] == "PUT"
    )
    bullish_structure_evidence = bool(
        near_support or market_structure["higher_low"]
        or market_structure["higher_high"]
        or market_structure["direction"] == "CALL"
    )
    bearish_flow_evidence = bool(
        flow_direction == "PUT" or flow <= -0.08
        or flow_data["market_flow"] <= -0.08
    )
    bullish_flow_evidence = bool(
        flow_direction == "CALL" or flow >= 0.08
        or flow_data["market_flow"] >= 0.08
    )
    bearish_volume_evidence = bool(
        flow_data["volume_available"]
        and (
            flow_data["candle_volume_flow"] <= -0.08
            or flow_data["market_volume_flow"] <= -0.08
        )
    )
    bullish_volume_evidence = bool(
        flow_data["volume_available"]
        and (
            flow_data["candle_volume_flow"] >= 0.08
            or flow_data["market_volume_flow"] >= 0.08
        )
    )

    reversal_put_conditions = {
        "kdj_fast_down_in_overbought_extreme": kdj_reversal_put,
        "rsi_77_plus_turning_down": rsi_reversal_put,
        "ema9_20_100_bull_stack": ema_stack_bull,
        "bearish_price_or_structure": bool(
            bearish_price_evidence or bearish_structure_evidence
        ),
        "bearish_flow_or_volume": bool(
            bearish_flow_evidence or bearish_volume_evidence
        ),
    }
    reversal_call_conditions = {
        "kdj_fast_up_in_oversold_extreme": kdj_reversal_call,
        "rsi_23_or_lower_turning_up": rsi_reversal_call,
        "ema9_20_100_bear_stack": ema_stack_bear,
        "bullish_price_or_structure": bool(
            bullish_price_evidence or bullish_structure_evidence
        ),
        "bullish_flow_or_volume": bool(
            bullish_flow_evidence or bullish_volume_evidence
        ),
    }
    reversal_put_confirmations = sum(reversal_put_conditions.values())
    reversal_call_confirmations = sum(reversal_call_conditions.values())
    # 3 de 5, com KDJ + evidência de preço/estrutura + fluxo/volume.
    reversal_put = bool(
        reversal_put_confirmations >= 3
        and kdj_reversal_put
        and (bearish_price_evidence or bearish_structure_evidence)
    )
    reversal_call = bool(
        reversal_call_confirmations >= 3
        and kdj_reversal_call
        and (bullish_price_evidence or bullish_structure_evidence)
    )
    reversal_alert_active = bool(
        (ema_stack_bull_previous and rsi_overbought_trigger_previous and kdj_cross_down_previous)
        or (ema_stack_bear_previous and rsi_oversold_trigger_previous and kdj_cross_up_previous)
    )
    reversal_alert_direction = (
        "PUT" if ema_stack_bull_previous and rsi_overbought_trigger_previous and kdj_cross_down_previous
        else "CALL" if ema_stack_bear_previous and rsi_oversold_trigger_previous and kdj_cross_up_previous
        else "NEUTRO"
    )
    reversal_alert_confirmed = bool(
        (reversal_alert_direction == "PUT" and next_candle_confirms_put)
        or (reversal_alert_direction == "CALL" and next_candle_confirms_call)
    )
    reversal_alert_waiting_next_candle = bool(
        reversal_alert_active and not reversal_alert_confirmed
    )
    if reversal_alert_confirmed and reversal_alert_direction == "PUT":
        reversal_put = True
    elif reversal_alert_confirmed and reversal_alert_direction == "CALL":
        reversal_call = True

    mean_reversion_direction = "NEUTRO"
    mean_reversion_confirmations = 0
    signal_mode = "NONE"
    entry_conflict = bool((flow_call and reversal_put) or (flow_put and reversal_call))
    staged_opposite_reversal_waiting = bool(
        ema_bull_with_bearish_momentum or ema_bear_with_bullish_momentum
    )
    staged_opposite_reversal_confirmed = bool(
        bearish_reversal_confirmed_after_bull_ema
        or bullish_reversal_confirmed_after_bear_ema
    )
    if rsi_kdj_bullish_alignment:
        direction = "CALL"
        signal_mode = "RSI_KDJ_J_CROSS"
        confirm_count = 2
    elif rsi_kdj_bearish_alignment:
        direction = "PUT"
        signal_mode = "RSI_KDJ_J_CROSS"
        confirm_count = 2
    elif rsi_extreme_call_trigger or rsi_extreme_put_trigger:
        direction = "CALL" if rsi_extreme_call_trigger else "PUT"
        signal_mode = "RSI_EXTREME_KDJ_FAST_MA_REVERSAL"
        confirm_count = 3
        mean_reversion_direction = direction
    elif staged_opposite_reversal_confirmed:
        direction = (
            "PUT" if bearish_reversal_confirmed_after_bull_ema else "CALL"
        )
        signal_mode = "EMA_MOMENTUM_CONFLICT_REVERSAL"
        confirm_count = 3
        mean_reversion_direction = direction
    elif staged_opposite_reversal_waiting:
        # Não abre a direção sugerida pelas médias enquanto RSI e KDJ
        # apontarem juntos para o lado oposto; aguarda o candle confirmador.
        direction = "NEUTRO"
        signal_mode = "WAIT_OPPOSITE_REVERSAL"
        confirm_count = 0
        reversal_alert_waiting_next_candle = True
    elif reversal_alert_confirmed:
        direction = reversal_alert_direction
        signal_mode = "DIRECTIONAL_REVERSAL_ALERT"
        mean_reversion_direction = reversal_alert_direction
        confirm_count = (
            reversal_put_confirmations if reversal_alert_direction == "PUT"
            else reversal_call_confirmations
        )
    elif rsi50_rejection_put:
        direction = "PUT"
        signal_mode = "RSI50_EMA20_REJECTION"
        confirm_count = 3
    elif rsi50_rejection_call:
        direction = "CALL"
        signal_mode = "RSI50_EMA20_REJECTION"
        confirm_count = 3
    elif pullback_ema20_call:
        direction = "CALL"
        signal_mode = "EMA20_PULLBACK"
        confirm_count = 2
    elif pullback_ema20_put:
        direction = "PUT"
        signal_mode = "EMA20_PULLBACK"
        confirm_count = 2
    elif flow_call and not reversal_put:
        direction = "CALL"
        signal_mode = "FLOW"
        confirm_count = flow_call_confirmations
    elif flow_put and not reversal_call:
        direction = "PUT"
        signal_mode = "FLOW"
        confirm_count = flow_put_confirmations
    elif reversal_call and not reversal_put:
        direction = "CALL"
        signal_mode = "MEAN_REVERSION"
        mean_reversion_direction = "CALL"
        mean_reversion_confirmations = reversal_call_confirmations
        confirm_count = reversal_call_confirmations
    elif reversal_put and not reversal_call:
        direction = "PUT"
        signal_mode = "MEAN_REVERSION"
        mean_reversion_direction = "PUT"
        mean_reversion_confirmations = reversal_put_confirmations
        confirm_count = reversal_put_confirmations
    else:
        # Preserva a direção consensual como candidato de menor confiança
        # quando não há setup completo de fluxo ou reversão.
        if direction in ("CALL", "PUT"):
            signal_mode = "FLOW_CONTEXT"
            confirm_count = (
                flow_call_confirmations if direction == "CALL"
                else flow_put_confirmations
            )
        else:
            direction = "NEUTRO"
            confirm_count = 0


    diagnostics = _flow_diagnostics(df, atr_value)
    last_candle_direction = (
        "CALL"
        if last_close > last_open
        else "PUT"
        if last_close < last_open
        else "NEUTRO"
    )
    absorption_conflict = (
        diagnostics["absorption_detected"]
        and direction != "NEUTRO"
        and last_candle_direction not in ("NEUTRO", direction)
    )

    structure_bonus, _private_structure_tag = _hidden_structure_confluence(
        df, direction, atr_value
    )
    brain_score = 0
    if direction != "NEUTRO":
        brain_score = 30 + min(20, flow_strength // 3) + min(20, confirm_count * 4)

        # ADX e volatilidade qualificam a confiança, sem anular a direção.
        brain_score += (
            6 if adx_value >= 25 else
            3 if adx_value >= 20 else
            1 if adx_value >= 12 else
            -4
        )
        if volatility_too_low:
            brain_score -= 3
        if volatility_spike:
            brain_score -= 5
        if sideways:
            brain_score -= 4

        # EMA 50 e MACD são confirmações graduais, não bloqueios de entrada.
        if (direction == "CALL" and ema50_bull) or (direction == "PUT" and ema50_bear):
            brain_score += 2
        elif (direction == "CALL" and ema50_bear) or (direction == "PUT" and ema50_bull):
            brain_score -= 1
        if (direction == "CALL" and macd_bull) or (direction == "PUT" and macd_bear):
            brain_score += 3
        elif (direction == "CALL" and macd_bear) or (direction == "PUT" and macd_bull):
            brain_score -= 2

        # Expansão do afastamento EMA 9/20 confirma aceleração na direção.
        gap_aligned = ema_gap_signed_atr * (1 if direction == "CALL" else -1)
        if gap_aligned > 0 and ema_gap_expansion_atr > 0.015:
            brain_score += min(7, max(1, int(ema_gap_expansion_atr * 100)))
        elif gap_aligned > 0 and ema_gap_expansion_atr < -0.015:
            brain_score -= 3
        else:
            brain_score -= 2

        # Corpo e sombras do candle entram como evidência direcional.
        candle_balance = (
            diagnostics["buyer_strength_score"] - diagnostics["seller_strength_score"]
        ) * (1 if direction == "CALL" else -1)
        if candle_balance >= 15:
            brain_score += min(7, max(1, int(candle_balance / 10)))
        elif candle_balance <= -15:
            brain_score -= min(7, max(1, int(abs(candle_balance) / 10)))

        # Confirmações adicionais aumentam a nota sem mínimo obrigatório.
        brain_score += min(6, max(0, confirm_count * 2))
        brain_score += structure_bonus
        if market_structure["direction"] == direction:
            brain_score += 5
        elif market_structure["direction"] in ("CALL", "PUT"):
            brain_score -= 5
        if pullback_data["detected"] and pullback_data["direction"] == direction:
            brain_score += 4
        brain_score -= 15 if absorption_conflict else 0
        brain_score -= 10 if diagnostics["absorption_detected"] else 0
        if signal_mode in ("MEAN_REVERSION", "DIRECTIONAL_REVERSAL_ALERT"):
            brain_score += 3
        brain_score = max(0, min(97, brain_score))

    entry_filter_reasons = []
    # Pontuação bilateral de condições: o ativo continua no ranking mesmo
    # quando algumas leituras divergem. A confirmação de entrada é separada.
    candidate_conditions = {
        "CALL": {
            "flow_setup": bool(flow_call),
            "reversal_setup": bool(reversal_call or reversal_alert_direction == "CALL"),
            "ema9_20": bool(ma_bull),
            "rsi": bool(rsi_bull), "kdj": bool(kdj_bull),
            "ema100": ema100_direction == "CALL",
            "trend": trend_direction == "CALL",
            "flow_pressure": flow_direction == "CALL" or flow >= 0.08,
            "structure": market_structure["direction"] == "CALL",
            "candle_pressure": diagnostics["candle_strength_direction"] == "CALL",
            "pullback": bool(pullback_data["detected"] and pullback_data["direction"] == "CALL"),
        },
        "PUT": {
            "flow_setup": bool(flow_put),
            "reversal_setup": bool(reversal_put or reversal_alert_direction == "PUT"),
            "ema9_20": bool(ma_bear),
            "rsi": bool(rsi_bear), "kdj": bool(kdj_bear),
            "ema100": ema100_direction == "PUT",
            "trend": trend_direction == "PUT",
            "flow_pressure": flow_direction == "PUT" or flow <= -0.08,
            "structure": market_structure["direction"] == "PUT",
            "candle_pressure": diagnostics["candle_strength_direction"] == "PUT",
            "pullback": bool(pullback_data["detected"] and pullback_data["direction"] == "PUT"),
        },
    }
    candidate_weights = {
        "flow_setup": 2, "reversal_setup": 2, "ema9_20": 2,
        "rsi": 1, "kdj": 1, "ema100": 1, "trend": 2,
        "flow_pressure": 2, "structure": 2, "candle_pressure": 1,
        "pullback": 1,
    }
    candidate_scores = {
        side: sum(candidate_weights[key] for key, active in conditions.items() if active)
        for side, conditions in candidate_conditions.items()
    }
    if direction == "NEUTRO" and not reversal_alert_waiting_next_candle:
        call_score, put_score = candidate_scores["CALL"], candidate_scores["PUT"]
        if max(call_score, put_score) >= 4 and abs(call_score - put_score) >= 2:
            direction = "CALL" if call_score > put_score else "PUT"
            signal_mode = "CONFLUENCE_FORMING"
            confirm_count = sum(candidate_conditions[direction].values())
            brain_score = max(brain_score, min(88, 30 + candidate_scores[direction] * 4))

    # Alerta ainda não confirmado é informativo: não bloqueia o scanner nem
    # apaga o candidato principal. Quando a reversão confirma, ela prevalece.
    entry_context_warnings = []
    if entry_conflict and not (reversal_put or reversal_call):
        entry_context_warnings.append("CONFLITO_ENTRE_FLUXO_E_REVERSAO_PONTUADO")
    if rsi_kdj_bullish_alignment and (
        ma_bear or flow_direction == "PUT" or flow <= -0.08
    ):
        entry_context_warnings.append("RSI_KDJ_COMPRADORES_PRIORIZADOS_SOBRE_EMA_FLUXO_VENDEDOR")
    if rsi_kdj_bearish_alignment and (
        ma_bull or flow_direction == "CALL" or flow >= 0.08
    ):
        entry_context_warnings.append("RSI_KDJ_VENDEDORES_PRIORIZADOS_SOBRE_EMA_FLUXO_COMPRADOR")
    if reversal_alert_active:
        entry_context_warnings.append(
            "ALERTA_DIRECIONAL_POSSIVEL_REVERSAO_" + reversal_alert_direction
        )
        if not reversal_alert_confirmed:
            entry_context_warnings.append("ALERTA_AGUARDANDO_CONFIRMacao_PRECO_FLUXO")
    if direction != "NEUTRO":
        if market_structure["direction"] not in ("NEUTRO", direction):
            entry_context_warnings.append("ESTRUTURA_CONTRARIA")
        if market_structure["direction"] == direction:
            entry_context_warnings.append("ESTRUTURA_ALINHADA")
        if pullback_data["detected"] and pullback_data["direction"] == direction:
            entry_context_warnings.append("PULLBACK_CONFIRMADO")
    if (
        staged_opposite_reversal_waiting
        and not staged_opposite_reversal_confirmed
        and not rsi_kdj_j_priority
    ):
        entry_filter_reasons.append("DIVERGENCIA_EMA_RSI_KDJ_AGUARDANDO_CANDLE_CONFIRMADOR")
    if reversal_alert_active and not reversal_alert_confirmed and not rsi_kdj_j_priority:
        # Durante o candle de confirmação, não autoriza nem a direção original
        # nem a reversão antecipada: aguarda o fechamento do próximo candle.
        entry_filter_reasons.append("REVERSAO_AGUARDANDO_FECHAMENTO_DO_PROXIMO_CANDLE")
    if direction == "NEUTRO":
        entry_filter_reasons.append("DIRECAO_NAO_CONFIRMADA")
    else:
        direction_sign = 1.0 if direction == "CALL" else -1.0

        if confirm_count < 2:
            entry_context_warnings.append("POUCAS_CONFIRMACOES_PONTUAM_MENOS")
        if volatility_too_low:
            entry_context_warnings.append("VOLATILIDADE_BAIXA_PONTUADA")
        if volatility_spike:
            entry_context_warnings.append("PICO_DE_VOLATILIDADE_PONTUADO")
        if adx_value < 12:
            entry_context_warnings.append("ADX_FRACO_PONTUADO")

        if signal_mode in ("MEAN_REVERSION", "DIRECTIONAL_REVERSAL_ALERT"):
            if trend_direction != direction:
                entry_context_warnings.append("REVERSAO_CONTRA_TENDENCIA")
            if ema100_direction != direction:
                brain_score -= 5
                entry_context_warnings.append("EMA100_CONTRARIA_A_REVERSAO")
            if flow * direction_sign <= -0.35:
                brain_score -= 8
                entry_context_warnings.append("FLUXO_CONTRARIO_A_REVERSAO_PENALIZADO")
        else:
            if trend_direction != direction:
                brain_score -= 8
                entry_context_warnings.append("TENDENCIA_DIVERGENTE_PENALIZADA")
            if ema100_direction != direction:
                brain_score -= 5
                entry_context_warnings.append("EMA100_DIVERGENTE_PENALIZADA")
            aligned_flow_pressure = flow * direction_sign
            if aligned_flow_pressure <= -0.20:
                brain_score -= 10
                entry_context_warnings.append("FLUXO_CONTRARIO_PENALIZADO")
            elif flow_direction != direction:
                brain_score -= 3
                entry_context_warnings.append("FLUXO_SEM_MAIORIA_DIRECIONAL")

        brain_score = max(0, min(97, brain_score))

    candidate_direction = direction
    final_confirmation_status = "NOT_REQUIRED"
    final_confirmation_reason = "SEM_FORCA_CONTRARIA_RELEVANTE"
    opposing_force_detected = False
    final_confirmation_passed = direction != "NEUTRO"

    if direction in ("CALL", "PUT"):
        opposite_direction = "PUT" if direction == "CALL" else "CALL"
        aligned_strength = (
            diagnostics["buyer_strength_score"]
            if direction == "CALL"
            else diagnostics["seller_strength_score"]
        )
        opposing_strength = (
            diagnostics["seller_strength_score"]
            if direction == "CALL"
            else diagnostics["buyer_strength_score"]
        )
        candle_body_ratio = float(diagnostics["candle_body_ratio"])
        candle_strength_direction = diagnostics["candle_strength_direction"]

        opposing_force_detected = bool(
            candle_strength_direction == opposite_direction
            and opposing_strength >= 35
            and opposing_strength >= aligned_strength + 10
            and candle_body_ratio >= 0.20
        )

        if opposing_force_detected:
            # Força oposta reduz a confiança e aparece como aviso; não é trava.
            brain_score = max(0, brain_score - 8)
            entry_context_warnings.append("FORCA_CONTRARIA_PONTUADA")
            final_confirmation_status = "APPROVED"
            final_confirmation_reason = "FORCA_CONTRARIA_PONTUADA_SEM_BLOQUEIO"
            final_confirmation_passed = True
        elif direction != "NEUTRO":
            final_confirmation_status = "APPROVED"
            final_confirmation_reason = "SEM_CONFLITO_DE_FORCA_CONTRARIA"
            final_confirmation_passed = True
    else:
        final_confirmation_status = "NO_CANDIDATE"
        final_confirmation_reason = "SEM_SINAL_PRINCIPAL_PARA_CONFIRMAR"

    if entry_filter_reasons:
        final_confirmation_passed = False
        if final_confirmation_status not in {"WAIT", "NO_CANDIDATE"}:
            final_confirmation_status = "WAIT"
            final_confirmation_reason = "CONDICOES_TECNICAS_EM_FORMACAO"
    final_entry_filter_passed = (
        not bool(entry_filter_reasons) and final_confirmation_passed
    )
    advanced_structure = _advanced_structure_v5(df, atr_value)
    if direction in ("CALL", "PUT"):
        smc_side = advanced_structure["smc_confluence"]
        if smc_side == direction:
            brain_score = min(97, brain_score + 4)
        elif smc_side in ("CALL", "PUT") and smc_side != direction:
            brain_score = max(0, brain_score - 3)
        if advanced_structure["liquidity_sweep_direction"] == direction:
            brain_score = min(97, brain_score + 2)
    confidence = int(brain_score) if direction != "NEUTRO" else 0
    indicators = {
        "strategy_version": "V5_KDJ21_RSI14_EMA_MACD_FLOW_SMC",
        "price_action_pattern": advanced_structure["price_action_pattern"],
        "price_action_direction": advanced_structure["price_action_direction"],
        "bos_choch": advanced_structure["bos_choch"],
        "smc_structure_direction": advanced_structure["smc_structure_direction"],
        "liquidity_sweep": advanced_structure["liquidity_sweep"],
        "liquidity_sweep_direction": advanced_structure[
            "liquidity_sweep_direction"
        ],
        "liquidity_sweep_level": round(
            float(advanced_structure["sweep_level"]), 8
        ),
        "order_block": advanced_structure["order_block"],
        "order_block_direction": advanced_structure["order_block_direction"],
        "order_block_low": round(
            float(advanced_structure["order_block_low"]), 8
        ),
        "order_block_high": round(
            float(advanced_structure["order_block_high"]), 8
        ),
        "fvg": advanced_structure["fvg"],
        "fvg_direction": advanced_structure["fvg_direction"],
        "fvg_low": round(float(advanced_structure["fvg_low"]), 8),
        "fvg_high": round(float(advanced_structure["fvg_high"]), 8),
        "smc_score_call": int(advanced_structure["smc_score_call"]),
        "smc_score_put": int(advanced_structure["smc_score_put"]),
        "smc_score": int(advanced_structure["smc_score"]),
        "smc_confluence": advanced_structure["smc_confluence"],
        "flow_direction": flow_direction,
        "flow_pressure": round(flow, 3),
        "flow_strength": flow_strength,
        "flow_source": "ESTIMADO_OHLCV",
        "flow_volume_available": bool(flow_data["volume_available"]),
        "flow_active_vote_count": int(flow_data["active_vote_count"]),
        "market_flow": round(flow_data["market_flow"], 3),
        "candle_flow": round(flow_data["candle_flow"], 3),
        "candle_body_flow": round(flow_data["candle_body_flow"], 3),
        "candle_wick_flow": round(flow_data["candle_wick_flow"], 3),
        "candle_volume_flow": round(flow_data["candle_volume_flow"], 3),
        "market_volume_flow": round(flow_data["market_volume_flow"], 3),
        "flow_bullish_votes": int(flow_data["bullish_votes"]),
        "flow_bearish_votes": int(flow_data["bearish_votes"]),
        "direction_atr": round(atr_value, 8),
        "volatility_too_low": volatility_too_low,
        "volatility_spike": volatility_spike,
        "entry_filter_passed": final_entry_filter_passed,
        "candidate_direction": candidate_direction,
        "final_entry_confirmation": final_confirmation_status,
        "final_entry_confirmation_passed": bool(final_confirmation_passed),
        "final_entry_confirmation_reason": final_confirmation_reason,
        "opposing_force_detected": bool(opposing_force_detected),
        "entry_filter_reasons": entry_filter_reasons,
        "entry_context_warnings": entry_context_warnings,
        "candidate_score_call": int(candidate_scores["CALL"]),
        "candidate_score_put": int(candidate_scores["PUT"]),
        "candidate_conditions_call": candidate_conditions["CALL"],
        "candidate_conditions_put": candidate_conditions["PUT"],
        "candidate_stage": (
            "SEM_CONFLUENCIA" if direction not in ("CALL", "PUT")
            else "IDENTIFICADO" if final_entry_filter_passed else "EM_FORMACAO"
        ),
        "ema_spread_atr": round(ema_spread_atr, 3),
        "ema_gap_signed_atr": round(ema_gap_signed_atr, 4),
        "ema_gap_expansion_atr": round(ema_gap_expansion_atr, 4),
        "ema_gap_expanding": bool(ema_gap_expansion_atr > 0.015),
        "candle_directional_balance": int(
            diagnostics["buyer_strength_score"] - diagnostics["seller_strength_score"]
        ),
        "strength_inputs_are_soft_scores": True,
        "ema_slope_atr": round(ema_slope_atr, 3),
        "ema9": round(ma9_value, 6),
        "ema20": round(ma20_value, 6),
        "ema50": round(ma50_value, 6),
        "ema50_direction": "CALL" if ema50_bull else "PUT" if ema50_bear else "NEUTRO",
        "ema100": round(ma100_value, 6),
        "macd": round(macd_value, 8) if np.isfinite(macd_value) else None,
        "macd_signal": round(macd_signal_value, 8) if np.isfinite(macd_signal_value) else None,
        "macd_histogram": round(macd_hist_value, 8) if np.isfinite(macd_hist_value) else None,
        "macd_direction": macd_direction,
        "macd_confirmation": bool(macd_bull if candidate_direction == "CALL" else macd_bear if candidate_direction == "PUT" else False),
        "ema_confirmation": ema_direction,
        "ema_confirmation_passed": bool(
            ma_bull if candidate_direction == "CALL"
            else ma_bear if candidate_direction == "PUT"
            else False
        ),
        "ema100_direction": ema100_direction,
        "ema100_filter": ema100_direction,
        "kdj_k": round(k_now, 2),
        "kdj_d": round(d_now, 2),
        "kdj_j": round(j_now, 2),
        "kdj_direction": kdj_direction,
        "rsi": round(rsi_value, 2),
        "rsi_ma": round(rsi_ma_value, 2) if np.isfinite(rsi_ma_value) else None,
        "rsi_ma_direction": "UP" if rsi_ma_rising else "DOWN",
        "rsi_50_call_aligned": bool(rsi_50_call_aligned),
        "rsi_50_put_aligned": bool(rsi_50_put_aligned),
        "rsi50_rejection_call": bool(rsi50_rejection_call),
        "rsi50_rejection_put": bool(rsi50_rejection_put),
        "ema20_pullback_call": bool(pullback_ema20_call),
        "ema20_pullback_put": bool(pullback_ema20_put),
        "ema20_retest_tolerance": round(ema20_retest_tolerance, 8),
        "early_rsi_kdj_reversal_call": bool(rsi_kdj_bullish_alignment),
        "early_rsi_kdj_reversal_put": bool(rsi_kdj_bearish_alignment),
        "rsi_kdj_j_cross_priority": bool(rsi_kdj_j_priority),
        "kdj_j_cross_up_k_and_d": bool(j_crosses_up_kd),
        "kdj_j_cross_down_k_and_d": bool(j_crosses_down_kd),
        "rsi_extreme_call_trigger": bool(rsi_extreme_call_trigger),
        "rsi_extreme_put_trigger": bool(rsi_extreme_put_trigger),
        "fast_ma_turning_up": bool(fast_ma_turning_up),
        "fast_ma_turning_down": bool(fast_ma_turning_down),
        "ema_bull_with_bearish_momentum": bool(ema_bull_with_bearish_momentum),
        "ema_bear_with_bullish_momentum": bool(ema_bear_with_bullish_momentum),
        "staged_opposite_reversal_waiting": bool(
            staged_opposite_reversal_waiting and not staged_opposite_reversal_confirmed
        ),
        "staged_opposite_reversal_confirmed": bool(staged_opposite_reversal_confirmed),
        "staged_opposite_reversal_direction": (
            "PUT" if bearish_reversal_confirmed_after_bull_ema else
            "CALL" if bullish_reversal_confirmed_after_bear_ema else "NEUTRO"
        ),
        "rsi_status": (
            "SOBRECOMPRA" if rsi_value >= 77 else
            "SOBREVENDA" if rsi_value <= 23 else
            "COMPRA" if rsi_near_oversold_rising else
            "PROXIMO_SOBREVENDA_AVALIAR" if rsi_near_oversold_falling else
            "COMPRA" if rsi_bull else
            "VENDA" if rsi_bear else "NEUTRO"
        ),
        "rsi_near_oversold": rsi_near_oversold,
        "rsi_near_oversold_direction": (
            "UP" if rsi_near_oversold_rising else
            "DOWN" if rsi_near_oversold_falling else "FLAT"
        ),
        "rsi_period": 14,
        "rsi_overbought": 77,
        "rsi_oversold": 23,
        "rsi_direction": "UP" if rsi_rising else "DOWN" if rsi_falling else "FLAT",
        "kdj_fast_direction": "UP" if kdj_flow_bull else "DOWN" if kdj_flow_bear else "FLAT",
        "rsi_kdj_bullish_alignment": bool(rsi_kdj_bullish_alignment),
        "rsi_kdj_bearish_alignment": bool(rsi_kdj_bearish_alignment),
        "rsi_kdj_directional_priority": bool(
            rsi_kdj_bullish_alignment or rsi_kdj_bearish_alignment
        ),
        "kdj_overbought": bool(kdj_overbought),
        "kdj_oversold": bool(kdj_oversold),
        "kdj_overbought_range": [118, 133],
        "kdj_oversold_range": [-33, 3],
        "rsi_overbought_range": [77, 100],
        "rsi_oversold_range": [0, 23],
        "adx": round(adx_value, 2),
        "adx_status": (
            "FORTE"
            if adx_value >= 25
            else "MODERADO"
            if adx_value >= 20
            else "FRACO"
        ),
        "entry_confirmations": int(confirm_count),
        "brain_score": int(brain_score),
        "signal_mode": signal_mode if direction != "NEUTRO" else "NONE",
        "flow_call_conditions": flow_call_conditions,
        "flow_put_conditions": flow_put_conditions,
        "flow_call_confirmations": int(flow_call_confirmations),
        "flow_put_confirmations": int(flow_put_confirmations),
        "reversal_call_conditions": reversal_call_conditions,
        "reversal_put_conditions": reversal_put_conditions,
        "reversal_call_confirmations": int(reversal_call_confirmations),
        "reversal_put_confirmations": int(reversal_put_confirmations),
        "reversal_alert_active": bool(reversal_alert_active),
        "rsi_overbought_trigger_previous": rsi_overbought_trigger_previous,
        "rsi_oversold_trigger_previous": rsi_oversold_trigger_previous,
        "kdj_cross_down_previous": kdj_cross_down_previous,
        "kdj_cross_up_previous": kdj_cross_up_previous,
        "next_candle_confirms_put": next_candle_confirms_put,
        "next_candle_confirms_call": next_candle_confirms_call,
        "reversal_alert_direction": reversal_alert_direction,
        "reversal_alert_status": (
            "CONFIRMED" if reversal_alert_confirmed
            else "WAIT" if reversal_alert_active else "INACTIVE"
        ),
        "reversal_alert_confirmations": int(
            reversal_put_confirmations if reversal_alert_direction == "PUT"
            else reversal_call_confirmations if reversal_alert_direction == "CALL"
            else 0
        ),
        "reversal_alert_evidence": (
            reversal_put_conditions if reversal_alert_direction == "PUT"
            else reversal_call_conditions if reversal_alert_direction == "CALL"
            else {}
        ),
        "reversal_near_support": bool(near_support),
        "reversal_near_resistance": bool(near_resistance),
        "mean_reversion_direction": mean_reversion_direction,
        "mean_reversion_distance_atr": round(distance_from_ema20_atr, 3),
        "mean_reversion_threshold_atr": 1.0,
        "mean_reversion_confirmations": int(mean_reversion_confirmations),
        "fibonacci_zone": fib_zone,
        "fibonacci_direction": fib_direction,
        "fibonacci_confirmation": bool(fib_confirmation),
        "fibonacci_position": round(fib_position, 4),
        "fibonacci_38_2": round(float(fib_levels.get("38.2", 0.0)), 6),
        "fibonacci_50": round(float(fib_levels.get("50.0", 0.0)), 6),
        "fibonacci_61_8": round(float(fib_levels.get("61.8", 0.0)), 6),
        "fibonacci_tolerance": round(fib_tolerance, 6),
        "fibonacci_lookback": int(fib_window),
        "absorption_source": "ESTIMADO_OHLCV",
        "center_of_gravity": round(cog_value, 4),
        "fast_stochastic": round(fast_stoch_val, 2),
        "slow_stochastic": round(slow_stoch_val, 2),
        **diagnostics,
    }

    return {
        "ready": True,
        "direction": direction,
        "candidate_direction": candidate_direction,
        "confidence": confidence,
        "price": price,
        "indicators": indicators,
    }




def _consolidated_kdj_rsi_ema_setup(candles: list[dict]) -> dict:
    """Gatilho consolidado: KDJ 9-3-3 + RSI 7 + EMA 20/50 + vela/volume."""
    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(df) < 51:
        return {"direction": "NEUTRO", "reason": "HISTORICO_INSUFICIENTE_SETUP_20_50"}

    ema20 = ema(df.close, 20)
    ema50 = ema(df.close, 50)
    rsi7 = rsi(df.close, 7)
    k, d, j = kdj_custom(df.high, df.low, df.close, period=9)
    i = len(df) - 1
    p = i - 1

    candle_range = float(df.high.iloc[i] - df.low.iloc[i])
    body_ratio = (
        abs(float(df.close.iloc[i] - df.open.iloc[i])) / candle_range
        if candle_range > 0 else 0.0
    )
    bullish_candle = float(df.close.iloc[i]) > float(df.open.iloc[i])
    bearish_candle = float(df.close.iloc[i]) < float(df.open.iloc[i])

    # Compara o volume do candle atual com a média dos 20 candles anteriores.
    prior_volumes = df.volume.iloc[max(0, i - 20):i]
    volume_average = float(prior_volumes.mean()) if len(prior_volumes) == 20 else 0.0
    current_volume = float(df.volume.iloc[i])
    volume_confirmed = volume_average > 0 and current_volume > volume_average

    price = float(df.close.iloc[i])
    ema20_now, ema50_now = float(ema20.iloc[i]), float(ema50.iloc[i])
    rsi_now, rsi_prev = float(rsi7.iloc[i]), float(rsi7.iloc[p])
    k_now, d_now = float(k.iloc[i]), float(d.iloc[i])
    k_prev, d_prev = float(k.iloc[p]), float(d.iloc[p])
    kdj_cross_up = k_prev <= d_prev and k_now > d_now
    kdj_cross_down = k_prev >= d_prev and k_now < d_now
    rsi_up, rsi_down = rsi_now > rsi_prev, rsi_now < rsi_prev

    # Evita consolidação: EMAs quase sem inclinação, muito próximas ou
    # cruzando repetidamente. A inclinação é normalizada pelo ATR.
    atr_series = (df.high - df.low).rolling(14, min_periods=14).mean()
    atr_now = float(atr_series.iloc[i]) if pd.notna(atr_series.iloc[i]) else 0.0
    slope_lookback = 5
    ema20_slope = (
        (float(ema20.iloc[i]) - float(ema20.iloc[i - slope_lookback])) / slope_lookback
        if i >= slope_lookback else 0.0
    )
    ema50_slope = (
        (float(ema50.iloc[i]) - float(ema50.iloc[i - slope_lookback])) / slope_lookback
        if i >= slope_lookback else 0.0
    )
    ema20_slope_atr = abs(ema20_slope) / atr_now if atr_now > 0 else 0.0
    ema50_slope_atr = abs(ema50_slope) / atr_now if atr_now > 0 else 0.0
    emas_horizontal = (
        atr_now > 0 and ema20_slope_atr < 0.02 and ema50_slope_atr < 0.02
    )
    ema_gap_atr = abs(ema20_now - ema50_now) / atr_now if atr_now > 0 else float("inf")
    recent_spread = (ema20.iloc[max(1, i - 5):i + 1] - ema50.iloc[max(1, i - 5):i + 1])
    recent_crosses = int((recent_spread.shift(1) * recent_spread < 0).sum())
    emas_intertwined = (
        atr_now > 0 and ema_gap_atr <= 0.10
    ) or recent_crosses >= 2
    consolidation = bool(emas_horizontal or emas_intertwined)

    # Pavio superior longo rejeita continuação compradora; pavio inferior
    # longo rejeita continuação vendedora.
    candle_open = float(df.open.iloc[i])
    candle_high = float(df.high.iloc[i])
    candle_low = float(df.low.iloc[i])
    candle_close = float(df.close.iloc[i])
    upper_wick_ratio = (
        (candle_high - max(candle_open, candle_close)) / candle_range
        if candle_range > 0 else 0.0
    )
    lower_wick_ratio = (
        (min(candle_open, candle_close) - candle_low) / candle_range
        if candle_range > 0 else 0.0
    )
    buy_rejection_wick = upper_wick_ratio >= 0.25
    sell_rejection_wick = lower_wick_ratio >= 0.25
    buy_rsi_exhausted = rsi_now > 75
    sell_rsi_exhausted = rsi_now < 25

    buy = (
        not consolidation
        and not buy_rsi_exhausted and not buy_rejection_wick
        and price > ema20_now and price > ema50_now and ema20_now > ema50_now
        and kdj_cross_up and rsi_up and bullish_candle
        and body_ratio >= 0.60 and volume_confirmed
    )
    sell = (
        not consolidation
        and not sell_rsi_exhausted and not sell_rejection_wick
        and price < ema20_now and price < ema50_now and ema20_now < ema50_now
        and kdj_cross_down and rsi_down and bearish_candle
        and body_ratio >= 0.60 and volume_confirmed
    )
    direction = "CALL" if buy else "PUT" if sell else "NEUTRO"

    reasons = []
    if consolidation:
        reasons.append("CONSOLIDACAO_EMAS_HORIZONTAIS_OU_ENTRELAÇADAS")
    if buy_rsi_exhausted:
        reasons.append("RSI7_ACIMA_75_EXAUSTAO_COMPRA")
    if sell_rsi_exhausted:
        reasons.append("RSI7_ABAIXO_25_EXAUSTAO_VENDA")
    if buy_rejection_wick:
        reasons.append("PAVIO_SUPERIOR_LONGO_REJEICAO_COMPRA")
    if sell_rejection_wick:
        reasons.append("PAVIO_INFERIOR_LONGO_REJEICAO_VENDA")
    if not (price > ema20_now and price > ema50_now and ema20_now > ema50_now):
        reasons.append("FILTRO_EMA20_50_COMPRA_NAO_ALINHADO")
    if not (price < ema20_now and price < ema50_now and ema20_now < ema50_now):
        reasons.append("FILTRO_EMA20_50_VENDA_NAO_ALINHADO")
    if direction == "NEUTRO":
        if not (kdj_cross_up or kdj_cross_down):
            reasons.append("KDJ_SEM_CRUZAMENTO_NA_VELA_ATUAL")
        if not (rsi_up or rsi_down):
            reasons.append("RSI7_SEM_DIRECAO")
        if body_ratio < 0.60:
            reasons.append("CORPO_DA_VELA_INFERIOR_A_60_PORCENTO")
        if not volume_confirmed:
            reasons.append("VOLUME_NAO_SUPERA_MEDIA_20")
    return {
        "direction": direction,
        "price": price,
        "ema20": ema20_now,
        "ema50": ema50_now,
        "rsi7": rsi_now,
        "rsi7_previous": rsi_prev,
        "kdj_k": k_now,
        "kdj_d": d_now,
        "kdj_j": float(j.iloc[i]),
        "kdj_k_previous": k_prev,
        "kdj_d_previous": d_prev,
        "kdj_cross_up": bool(kdj_cross_up),
        "kdj_cross_down": bool(kdj_cross_down),
        "rsi_rising": bool(rsi_up),
        "rsi_falling": bool(rsi_down),
        "candle_body_ratio": round(body_ratio, 4),
        "candle_direction": "CALL" if bullish_candle else "PUT" if bearish_candle else "NEUTRO",
        "volume": current_volume,
        "volume_average_20": volume_average,
        "volume_confirmed": bool(volume_confirmed),
        "ema20_slope_atr": round(ema20_slope_atr, 5),
        "ema50_slope_atr": round(ema50_slope_atr, 5),
        "ema_gap_atr": round(ema_gap_atr, 5) if np.isfinite(ema_gap_atr) else None,
        "emas_horizontal": bool(emas_horizontal),
        "emas_intertwined": bool(emas_intertwined),
        "consolidation_detected": bool(consolidation),
        "upper_wick_ratio": round(upper_wick_ratio, 4),
        "lower_wick_ratio": round(lower_wick_ratio, 4),
        "buy_rejection_wick": bool(buy_rejection_wick),
        "sell_rejection_wick": bool(sell_rejection_wick),
        "buy_rsi_exhausted": bool(buy_rsi_exhausted),
        "sell_rsi_exhausted": bool(sell_rsi_exhausted),
        "buy_setup": bool(buy),
        "sell_setup": bool(sell),
        "reasons": reasons,
    }


def analyze_candles(candles: list[dict], strategy_config: dict | None = None) -> dict:
    """Motor principal com perfil de comportamento selecionável pelo usuário."""
    return _analyze_filters_primary(candles, strategy_config)
