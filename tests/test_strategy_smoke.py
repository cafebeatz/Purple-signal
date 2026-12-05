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
    assert indicators["strategy_version"].endswith("ENTRY_FLOW_FIX")
    assert indicators["bollinger_period"] == 20
    assert indicators["bollinger_deviation"] == 2.0
    assert indicators["ema9"] is not None
    assert indicators["ema20"] is not None
    assert indicators["kdj_period"] == 9
    assert indicators["rsi_period"] == 14
    assert indicators["entry_requires_volume_confirmation"] is True
    assert indicators["institutional_volume_claim_verified"] is False


def test_strategy_rejects_history_below_50_closed_candles():
    result = analyze_candles(sample_candles(49))
    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"


def test_price_action_is_primary_and_kdj_rsi_confirm_call():
    gate = _price_action_primary_gate({
        "price_action_direction": "CALL",
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 50, "kdj_k": 70, "kdj_d": 60,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["price_action_trigger_passed"] is True
    assert gate["kdj_direction_confirmed"] is True
    assert gate["rsi_direction_confirmed"] is True


def test_price_action_is_primary_and_kdj_rsi_confirm_put():
    gate = _price_action_primary_gate({
        "price_action_direction": "PUT",
        "rsi": 45, "rsi_direction": "DOWN",
        "kdj_j": 50, "kdj_k": 30, "kdj_d": 40,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "PUT"


def test_kdj_rsi_cannot_create_signal_without_price_action_trigger():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 50, "kdj_k": 70, "kdj_d": 60,
    })
    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"
    assert gate["reason"] == "AGUARDANDO_GATILHO_DA_ACAO_DO_PRECO"


def test_rsi_and_kdj_direction_mismatch_stays_neutral():
    gate = _price_action_primary_gate({
        "price_action_direction": "CALL",
        "rsi": 55, "rsi_direction": "DOWN",
        "kdj_j": 50, "kdj_k": 70, "kdj_d": 60,
    })
    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"


def test_j_crosses_up_into_band_confirms_call_reversal():
    gate = _price_action_primary_gate({
        "price_action_direction": "CALL",
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 65, "kdj_k": 80, "kdj_d": 60,
        "kdj_j_previous": 55, "kdj_d_previous": 61,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["kdj_j_crossed_up"] is True
    assert gate["kdj_j_between_k_d"] is True
    assert gate["j_reversal_confirmed"] is True
    assert gate["trigger_mode"] == "PRICE_ACTION_PRIMARY_J_REVERSAL"


def test_j_crosses_down_into_band_confirms_put_reversal():
    gate = _price_action_primary_gate({
        "price_action_direction": "PUT",
        "rsi": 45, "rsi_direction": "DOWN",
        "kdj_j": 35, "kdj_k": 30, "kdj_d": 40,
        "kdj_j_previous": 45, "kdj_d_previous": 39,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "PUT"
    assert gate["kdj_j_crossed_down"] is True
    assert gate["kdj_j_between_k_d"] is True
    assert gate["j_reversal_confirmed"] is True


def test_j_inside_band_without_crossing_is_not_reversal():
    gate = _price_action_primary_gate({
        "price_action_direction": "CALL",
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 65, "kdj_k": 80, "kdj_d": 60,
        "kdj_j_previous": 63, "kdj_d_previous": 61,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["kdj_j_crossed_up"] is False
    assert gate["j_reversal_confirmed"] is False


def test_rsi_extremes_wait_instead_of_allowing_late_entry():
    call = _price_action_primary_gate({
        "price_action_direction": "CALL",
        "rsi": 72, "rsi_direction": "UP",
        "kdj_j": 75, "kdj_k": 80, "kdj_d": 60,
    })
    put = _price_action_primary_gate({
        "price_action_direction": "PUT",
        "rsi": 20, "rsi_direction": "DOWN",
        "kdj_j": 25, "kdj_k": 30, "kdj_d": 40,
    })
    assert call["direction"] == "NEUTRO"
    assert put["direction"] == "NEUTRO"


def test_strong_opposing_flow_blocks_direction():
    gate = _price_action_primary_gate({
        "price_action_direction": "CALL",
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 50, "kdj_k": 70, "kdj_d": 60,
        "market_flow": -0.20, "candle_flow": -0.18,
    })
    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"


def test_rsi_exhaustion_protection_preserves_23_and_70():
    overbought = _price_action_primary_gate({
        "price_action_direction": "CALL",
        "rsi": 70, "rsi_direction": "UP",
        "kdj_j": 75, "kdj_k": 80, "kdj_d": 60,
    })
    oversold = _price_action_primary_gate({
        "price_action_direction": "PUT",
        "rsi": 23, "rsi_direction": "DOWN",
        "kdj_j": 25, "kdj_k": 30, "kdj_d": 40,
    })
    assert overbought["direction"] == "NEUTRO"
    assert oversold["direction"] == "NEUTRO"
