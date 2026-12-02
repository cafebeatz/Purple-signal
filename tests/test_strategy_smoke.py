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
    assert isinstance(result["confidence"], int)
    indicators = result["indicators"]
    assert indicators["strategy_version"] == "V10_UNIFIED_RSI_KDJ_EMA920"
    assert indicators["primary_strategy"] == "RSI14_KDJ_K_SLOPE_EMA9_20_CONTEXT"
    assert indicators["rsi_period"] == 14
    assert indicators["kdj_k_period"] == 21
    assert indicators["kdj_k_smoothing"] == 3
    assert indicators["kdj_d_period"] == 9
    assert indicators["kdj_direction_source"] == "K_SLOPE"
    assert indicators["ema20"] > 0
    assert set(indicators["strategy_modules"]) == {
        "liquidity_sweep_rsi_kdj",
        "order_block_fvg",
        "bos",
        "ema_9_20",
        "adx_strength",
    }
    assert "di_plus" not in indicators
    assert "di_minus" not in indicators
    assert indicators["strategy_modules"]["adx_strength"]["direction"] == "NEUTRO"


def test_final_direction_requires_rsi_and_fast_k_alignment():
    result = analyze_candles(sample_candles())
    indicators = result["indicators"]

    if indicators["rsi_kdj_call_trigger"]:
        assert result["direction"] == "CALL"
    elif indicators["rsi_kdj_put_trigger"]:
        assert result["direction"] == "PUT"
    else:
        assert result["direction"] == "NEUTRO"


def test_strategy_rejects_insufficient_history():
    result = analyze_candles(sample_candles(99))

    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"
