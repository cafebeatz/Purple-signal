import math

from strategy import analyze_candles, _price_action_primary_gate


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
    assert indicators["ema_confirmation_role"] == "CONFIRMATION_ONLY_NO_TRIGGER"
    assert indicators["ema20"] is not None
    assert indicators["ema100"] is not None
    assert indicators["strategy_modules_mode"] == "ADVISORY_DIAGNOSTICS_ONLY"
    assert "price_action_primary_gate" in indicators


def test_strategy_rejects_history_below_50_closed_candles():
    result = analyze_candles(sample_candles(49))
    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"


def test_kdj_direction_and_rsi_rising_selects_call():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 50, "kdj_k": 70, "kdj_d": 60,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"


def test_kdj_direction_and_rsi_falling_selects_put():
    gate = _price_action_primary_gate({
        "rsi": 45, "rsi_direction": "DOWN",
        "kdj_j": 50, "kdj_k": 30, "kdj_d": 40,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "PUT"


def test_rsi_and_kdj_direction_mismatch_stays_neutral():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "DOWN",
        "kdj_j": 50, "kdj_k": 70, "kdj_d": 60,
    })
    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"


def test_j_crosses_up_into_band_between_d_and_k_for_call():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 65, "kdj_k": 80, "kdj_d": 60,
        "kdj_j_previous": 55, "kdj_d_previous": 61,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["kdj_j_crossed_up"] is True
    assert gate["kdj_j_between_k_d"] is True
    assert gate["trigger_mode"] == "KDJ_J_REVERSAL_CALL"


def test_j_crosses_down_into_band_between_k_and_d_for_put():
    gate = _price_action_primary_gate({
        "rsi": 45, "rsi_direction": "DOWN",
        "kdj_j": 35, "kdj_k": 30, "kdj_d": 40,
        "kdj_j_previous": 45, "kdj_d_previous": 39,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "PUT"
    assert gate["kdj_j_crossed_down"] is True
    assert gate["kdj_j_between_k_d"] is True
    assert gate["trigger_mode"] == "KDJ_J_REVERSAL_PUT"


def test_j_inside_band_without_crossing_does_not_count_as_reversal():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 65, "kdj_k": 80, "kdj_d": 60,
        "kdj_j_previous": 63, "kdj_d_previous": 61,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["kdj_j_crossed_up"] is False


def test_rsi_extremes_preserve_entry_protection():
    call = _price_action_primary_gate({
        "rsi": 72, "rsi_direction": "UP",
        "kdj_j": 75, "kdj_k": 80, "kdj_d": 60,
    })
    put = _price_action_primary_gate({
        "rsi": 20, "rsi_direction": "DOWN",
        "kdj_j": 25, "kdj_k": 30, "kdj_d": 40,
    })
    assert call["direction"] == "NEUTRO"
    assert put["direction"] == "NEUTRO"


def test_strong_opposing_flow_blocks_direction():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 50, "kdj_k": 70, "kdj_d": 60,
        "market_flow": -0.20, "candle_flow": -0.18,
    })
    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"
