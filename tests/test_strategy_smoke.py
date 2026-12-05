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
    assert indicators["strategy_version"].endswith("ENTRY_FLOW_FIX")
    assert indicators["bollinger_period"] == 20
    assert indicators["bollinger_deviation"] == 2.0
    assert indicators["ema9"] is not None
    assert indicators["ema20"] is not None
    assert indicators["kdj_period"] == 9
    assert indicators["rsi_period"] == 14
    assert indicators["ema_stretch_threshold_atr"] == 0.45
    assert indicators["ema20_pullback_tolerance_atr"] == 0.30
    assert indicators["ema20_pullback_max_penetration_atr"] == 0.60
    assert indicators["volume_spike_threshold"] == 1.20
    assert indicators["volume_mean_spike_threshold"] == 1.10
    assert indicators["entry_requires_volume_confirmation"] is True
    assert indicators["institutional_volume_claim_verified"] is False


def test_strategy_rejects_history_below_50_closed_candles():
    result = analyze_candles(sample_candles(49))
    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"
    assert result["reason"] == "HISTORICO_INSUFICIENTE_50_CANDLES"


def test_missing_volume_never_authorizes_an_entry():
    candles = sample_candles()
    for candle in candles:
        candle["volume"] = 0

    result = analyze_candles(candles)
    indicators = result["indicators"]
    assert indicators["volume_available"] is False
    assert indicators["volume_aligned"] is False
    assert indicators["entry_requires_volume_confirmation"] is True
    assert indicators["final_entry_confirmation_passed"] is False
    assert indicators["institutional_volume_claim_verified"] is False


def test_invalid_ohlc_rows_are_not_used_as_valid_history():
    candles = sample_candles()
    for candle in candles[:75]:
        candle["high"] = candle["low"] - 1

    result = analyze_candles(candles)
    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"
    assert result["reason"] == "CANDLES_OHLC_VALIDOS_INSUFICIENTES"
