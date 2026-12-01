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
        candles.append(
            {
                "ts": 1_700_000_000 + index * 60,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close_price,
                "volume": 1000 + (index % 9) * 25,
            }
        )
        previous_close = close_price
    return candles


def test_strategy_smoke_with_valid_ohlcv():
    result = analyze_candles(sample_candles())

    assert result["ready"] is True
    assert result["direction"] in {"CALL", "PUT", "NEUTRO"}
    assert isinstance(result["confidence"], int)
    assert "strategy_version" in result["indicators"]
    assert "reversal_alert_status" in result["indicators"]
    assert result["indicators"]["strategy_version"] == "V7_PARALLEL_MODULES_OBSERVATION"
    assert result["indicators"]["strategy_modules_mode"] == "OBSERVATION"
    assert set(result["indicators"]["strategy_modules"]) == {
        "liquidity_sweep_rsi_kdj", "order_block_fvg", "bos",
        "ema_9_21", "adx_dmi", "macd",
    }
    assert result["indicators"]["strategy_version"] == "V7_PARALLEL_MODULES_OBSERVATION"
    assert result["indicators"]["strategy_modules_mode"] == "OBSERVATION"
    assert set(result["indicators"]["strategy_modules"]) == {
        "liquidity_sweep_rsi_kdj", "order_block_fvg", "bos",
        "ema_9_21", "adx_dmi", "macd",
    }


def test_strategy_rejects_insufficient_history():
    result = analyze_candles(sample_candles(99))

    assert result["ready"] is False
