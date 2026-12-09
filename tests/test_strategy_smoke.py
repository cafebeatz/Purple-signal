import math

import pandas as pd

import strategy
from strategy import analyze_candles, rsi


def sample_candles(count: int = 120) -> list[dict]:
    candles = []
    previous_close = 100.0
    for index in range(count):
        base = 100.0 + index * 0.025 + math.sin(index / 4.0) * 0.18
        open_price = previous_close
        close_price = base + 0.025 * math.cos(index / 3.0)
        high = max(open_price, close_price) + 0.08
        low = min(open_price, close_price) - 0.08
        candles.append({
            "ts": 1_700_000_000 + index * 60,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close_price,
            "volume": 1000 + (index % 9) * 25,
        })
        previous_close = close_price
    return candles


def test_strategy_smoke_with_valid_ohlcv():
    result = analyze_candles(sample_candles())
    assert result["ready"] is True
    assert result["direction"] in {"CALL", "PUT", "NEUTRO"}
    assert result["candidate_direction"] in {"CALL", "PUT", "NEUTRO"}
    assert isinstance(result["confidence"], int)
    indicators = result["indicators"]
    assert indicators["analysis_timeframe"] == "M1"
    assert indicators["strategy_version"].startswith("M1_RSI_KDJ")
    assert indicators["final_entry_confirmation"] in {"APPROVED", "WAIT"}
    assert isinstance(indicators["confirmation_details"], dict)
    assert indicators["entry_filter_passed"] == (result["direction"] in {"CALL", "PUT"})


def test_strategy_rejects_history_below_100_valid_candles():
    result = analyze_candles(sample_candles(99))
    assert result["ready"] is False
    assert "insuficientes" in result["reason"].lower()


def test_missing_volume_does_not_break_indicator_calculation():
    candles = sample_candles()
    for candle in candles:
        candle.pop("volume", None)

    result = analyze_candles(candles)
    assert result["ready"] is True
    assert result["indicators"]["flow_source"] == "ESTIMADO_PELAS_VELAS_OHLCV"


def test_invalid_ohlc_rows_are_not_used_as_valid_history():
    candles = sample_candles()
    for candle in candles[:75]:
        candle["high"] = candle["low"] - 1

    result = analyze_candles(candles)
    assert result["ready"] is False
    assert "válidos insuficientes" in result["reason"].lower()


def test_rsi_handles_monotonic_and_flat_series():
    rising = pd.Series([float(value) for value in range(1, 40)])
    falling = pd.Series([float(value) for value in range(40, 1, -1)])
    flat = pd.Series([10.0] * 40)
    assert float(rsi(rising, 14).iloc[-1]) == 100.0
    assert float(rsi(falling, 14).iloc[-1]) == 0.0
    assert float(rsi(flat, 14).iloc[-1]) == 50.0


def test_confluence_fallback_runs_without_uninitialized_direction(monkeypatch):
    candles = sample_candles()
    index = pd.RangeIndex(len(candles))
    neutral = pd.Series(50.0, index=index)

    monkeypatch.setattr(strategy, "rsi", lambda close, period=14: neutral)
    monkeypatch.setattr(
        strategy,
        "kdj_custom",
        lambda high, low, close, period=21: (neutral, neutral, neutral),
    )
    monkeypatch.setattr(
        strategy,
        "_flow_components",
        lambda df: {
            "direction": "CALL",
            "pressure": 0.2,
            "market_flow": 0.2,
            "strength": 60,
        },
    )
    monkeypatch.setattr(
        strategy,
        "_flow_diagnostics",
        lambda df, atr: {
            "candle_strength_direction": "CALL",
            "absorption_detected": False,
            "absorption_strength": 0.0,
            "buyer_strength_score": 60,
            "seller_strength_score": 0,
            "candle_body_ratio": 0.5,
            "candle_upper_wick_ratio": 0.1,
            "candle_lower_wick_ratio": 0.1,
            "volume_ratio": 0.0,
        },
    )
    monkeypatch.setattr(
        strategy,
        "_trend_component",
        lambda close, atr: {"direction": "CALL", "strength": 60},
    )
    monkeypatch.setattr(
        strategy,
        "_market_structure_analysis",
        lambda df, atr: {"direction": "NEUTRO", "structure": "INDEFINIDA"},
    )
    monkeypatch.setattr(
        strategy,
        "_advanced_structure_v5",
        lambda df, atr: {
            "smc_confluence": "NEUTRO",
            "smc_score_call": 0,
            "smc_score_put": 0,
            "price_action_pattern": "NONE",
            "price_action_direction": "NEUTRO",
            "liquidity_sweep": "NONE",
            "liquidity_sweep_direction": "NEUTRO",
            "order_block": "NONE",
            "fvg": "NONE",
        },
    )

    result = analyze_candles(candles)
    assert result["ready"] is True
    assert result["candidate_direction"] == "CALL"
    assert result["indicators"]["signal_mode"] == "MULTI_INDICATOR_CONFLUENCE"
