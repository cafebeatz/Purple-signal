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
    assert indicators["strategy_version"] == "V18_RSI14_KDJ933_PRIMARY_EMA920100_CONFIRMATION"
    assert indicators["primary_strategy"] == "RSI14_KDJ933_PRIMARY_TRIGGER"
    assert indicators["fusion_mode"] == "SIMULTANEOUS_NO_VOTING_NO_FIXED_GATE"
    assert indicators["ema_confirmation_role"] == "CONFIRMATION_ONLY_NO_TRIGGER"
    assert indicators["ema20"] is not None
    assert indicators["ema100"] is not None
    assert indicators["strategy_modules_mode"] == "ADVISORY_DIAGNOSTICS_ONLY"
    assert "price_action_primary_gate" in indicators


def test_strategy_rejects_history_below_50_closed_candles():
    result = analyze_candles(sample_candles(49))
    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"


def test_rsi_kdj_alignment_selects_call():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "market_flow": 0.12, "candle_flow": 0.10,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"


def test_rsi_kdj_alignment_selects_put():
    gate = _price_action_primary_gate({
        "rsi": 35, "rsi_direction": "DOWN",
        "kdj_j": 20, "kdj_k": 30, "kdj_d": 40,
        "market_flow": -0.12, "candle_flow": -0.10,
    })
    assert gate["passed"] is True
    assert gate["direction"] == "PUT"


def test_rsi_middle_band_stays_neutral():
    gate = _price_action_primary_gate({
        "rsi": 46, "rsi_direction": "FLAT",
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
    })
    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"


def test_rsi_protection_blocks_late_call_and_put():
    call = _price_action_primary_gate({
        "rsi": 66, "rsi_direction": "UP",
        "kdj_j": 90, "kdj_k": 80, "kdj_d": 70,
    })
    put = _price_action_primary_gate({
        "rsi": 27, "rsi_direction": "DOWN",
        "kdj_j": 10, "kdj_k": 20, "kdj_d": 30,
    })
    assert call["direction"] == "NEUTRO"
    assert call["reason"] == "AGUARDANDO_RSI_ALIVIAR_ZONA_DE_EXAUSTAO"
    assert put["direction"] == "NEUTRO"
    assert put["reason"] == "AGUARDANDO_RSI_ALIVIAR_ZONA_DE_SOBREVENDA"


def test_j_cross_up_requires_buyer_strength_confirmation():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "kdj_j_previous": 50, "kdj_k_previous": 60,
        "buyer_strength_score": 42, "seller_strength_score": 15,
        "candle_strength_direction": "CALL",
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["kdj_j_crossed_up"] is True


def test_j_cross_down_requires_seller_strength_confirmation():
    gate = _price_action_primary_gate({
        "rsi": 35, "rsi_direction": "DOWN",
        "kdj_j": 20, "kdj_k": 30, "kdj_d": 40,
        "kdj_j_previous": 50, "kdj_k_previous": 40,
        "buyer_strength_score": 12, "seller_strength_score": 42,
        "candle_strength_direction": "PUT",
    })
    assert gate["passed"] is True
    assert gate["direction"] == "PUT"
    assert gate["kdj_j_crossed_down"] is True


def test_j_cross_without_directional_strength_waits():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "kdj_j_previous": 50, "kdj_k_previous": 60,
        "buyer_strength_score": 20, "seller_strength_score": 18,
        "candle_strength_direction": "NEUTRO",
    })
    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"
    assert gate["reason"] == "CRUZAMENTO_J_K_D_SEM_FORCA_DIRECIONAL"


def test_strong_opposing_flow_blocks_direction():
    gate = _price_action_primary_gate({
        "rsi": 55, "rsi_direction": "UP",
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "market_flow": -0.20, "candle_flow": -0.18,
    })
    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"
    assert gate["reason"] == "BLOQUEADO_POR_FLUXO_FORTE_CONTRARIO"


def test_oversold_reversal_waits_for_j_turn_and_rsi_recovery():
    gate = _price_action_primary_gate({
        "rsi": 35, "rsi_direction": "UP",
        "kdj_j": -10, "kdj_k": -15, "kdj_d": -20,
        "kdj_j_previous": -18, "kdj_k_previous": -17,
        "kdj_j_previous_previous": -22,
        "exhaustion_oversold_recent": True, "exhaustion_oversold_age": 0,
        "buyer_strength_score": 50, "seller_strength_score": 10,
        "candle_strength_direction": "CALL",
    })
    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["trigger_mode"] == "RSI_KDJ_EXHAUSTION_CALL"
