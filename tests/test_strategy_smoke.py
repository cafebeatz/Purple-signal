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
    # O contrato atual é o motor V11 de fusão simultânea.
    assert indicators["strategy_version"] == "V11_SIMULTANEOUS_MULTI_STRATEGY_FUSION"
    assert indicators["primary_strategy"] == "SIMULTANEOUS_FEATURE_FUSION"
    assert indicators["fusion_mode"] == "SIMULTANEOUS_NO_VOTING_NO_FIXED_GATE"
    assert indicators["ema_confirmation_role"] == "NON_BLOCKING_CONFIDENCE_ONLY"
    assert isinstance(indicators["ema_confirmation_bonus"], int)
    assert isinstance(indicators["fusion_score"], (int, float))
    assert isinstance(indicators["fusion_group_scores"], dict)
    assert indicators["strategy_modules_mode"] == "SIMULTANEOUS_FUSION_INPUTS"


def test_final_direction_requires_rsi_and_fast_k_alignment():
    result = analyze_candles(sample_candles())
    indicators = result["indicators"]

    if indicators["rsi_kdj_call_trigger"]:
        assert result["direction"] == "CALL"
    elif indicators["rsi_kdj_put_trigger"]:
        assert result["direction"] == "PUT"
    else:
        assert result["direction"] == "NEUTRO"


def test_strategy_rejects_history_below_50_closed_candles():
    result = analyze_candles(sample_candles(49))

    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"
