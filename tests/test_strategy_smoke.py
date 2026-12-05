import math

from strategy import analyze_candles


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
    assert indicators["strategy_version"] == "PURPLE_ANALYST_BOLLINGER_RSI_KDJ_EXTREME_REVERSAL_V2"
    assert indicators["bollinger_period"] == 20
    assert indicators["bollinger_deviation"] == 2.0
    assert indicators["rsi_buy_zone_min"] == 10
    assert indicators["rsi_buy_zone_max"] == 22
    assert indicators["rsi_sell_zone_min"] == 73
    assert indicators["rsi_sell_zone_max"] == 90
    assert indicators["moving_average_filter_applied"] is False
    assert indicators["trend_filter_applied"] is False
    assert indicators["entry_requires_volume_confirmation"] is False
    assert indicators["rsi_period"] == 14
    assert indicators["confirmation_wait_candles"] == 0
    assert "kdj_j_cross_up" in indicators
    assert "kdj_j_cross_down" in indicators
    assert "candle_force_direction" in indicators
    assert indicators["volatility_filter_applied"] is False
    assert indicators["volatility_filter_applied"] is False


def test_strategy_rejects_history_below_55_closed_candles():
    result = analyze_candles(sample_candles(54))
    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"
    assert result["reason"] == "HISTORICO_INSUFICIENTE_55_CANDLES"


def test_missing_volume_does_not_break_indicator_calculation():
    candles = sample_candles()
    for candle in candles:
        candle.pop("volume", None)

    result = analyze_candles(candles)
    assert result["ready"] is True
    assert result["indicators"]["strategy_version"] == "PURPLE_ANALYST_BOLLINGER_RSI_KDJ_EXTREME_REVERSAL_V2"


def test_invalid_ohlc_rows_are_not_used_as_valid_history():
    candles = sample_candles()
    for candle in candles[:75]:
        candle["high"] = candle["low"] - 1

    result = analyze_candles(candles)
    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"
    assert result["reason"] == "HISTORICO_VALIDO_INSUFICIENTE_55_CANDLES"
