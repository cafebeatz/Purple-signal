import math

import pandas as pd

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
    assert isinstance(result["ready"], bool)
    if result["ready"]:
        assert result["direction"] in {"CALL", "PUT"}
        assert result["candidate_direction"] in {"CALL", "PUT"}
        assert isinstance(result["confidence"], int)
        assert result["indicators"]["strategy_version"] == (
            "V10_EMA_EXHAUSTION_REJECTION_NO_NEUTRAL"
        )
    else:
        assert result["reason"] == "AGUARDANDO_TENDENCIA_EXAUSTAO_E_REJEICAO"
        assert "direction" not in result


def test_strategy_rejects_history_below_50_closed_candles():
    result = analyze_candles(sample_candles(49))
    assert result["ready"] is False
    assert result["reason"] == "Candles insuficientes para EMA 50"


def test_missing_volume_does_not_break_indicator_calculation():
    candles = sample_candles()
    for candle in candles:
        candle.pop("volume", None)

    result = analyze_candles(candles)
    assert isinstance(result["ready"], bool)
    if result["ready"]:
        assert result["direction"] in {"CALL", "PUT"}
    else:
        assert result["reason"] == "AGUARDANDO_TENDENCIA_EXAUSTAO_E_REJEICAO"


def test_invalid_ohlc_rows_are_not_used_as_valid_history():
    candles = sample_candles()
    for candle in candles[:75]:
        candle["high"] = candle["low"] - 1

    result = analyze_candles(candles)
    assert result["ready"] is False
    assert result["reason"] == "Candles válidos insuficientes para EMA 50"


def test_rsi_handles_one_directional_series_extremes():
    rising = pd.Series([float(value) for value in range(1, 40)])
    falling = pd.Series([float(value) for value in range(40, 1, -1)])
    assert float(rsi(rising, 14).iloc[-1]) == 100.0
    assert float(rsi(falling, 14).iloc[-1]) == 0.0
