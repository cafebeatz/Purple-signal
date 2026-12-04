import math

from strategy import _price_action_primary_gate, _rsi_kdj_flow_gate, analyze_candles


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
    # O contrato atual mantém a fusão simultânea com gatilho RSI/KDJ obrigatório.
    assert indicators["strategy_version"] == "V18_RSI14_KDJ933_PRIMARY_EMA920100_CONFIRMATION"
    assert indicators["primary_strategy"] == "RSI14_KDJ933_PRIMARY_TRIGGER"
    assert indicators["fusion_mode"] == "SIMULTANEOUS_NO_VOTING_NO_FIXED_GATE"
    assert indicators["ema_confirmation_role"] == "CONFIRMATION_ONLY_NO_TRIGGER"
    assert isinstance(indicators["ema_confirmation_bonus"], int)
    assert isinstance(indicators["fusion_score"], (int, float))
    assert isinstance(indicators["fusion_group_scores"], dict)
    assert indicators["strategy_modules_mode"] == "ADVISORY_DIAGNOSTICS_ONLY"


def test_final_direction_exposes_weighted_price_action_gate():
    result = analyze_candles(sample_candles())
    indicators = result["indicators"]

    assert result["direction"] in {"CALL", "PUT", "NEUTRO"}
    assert indicators["price_action_primary_gate"]["minimum_confirmations"] == 2
    assert indicators["price_action_primary_gate"]["minimum_score"] == 2.75

def test_strategy_rejects_history_below_50_closed_candles():
    result = analyze_candles(sample_candles(49))

    assert result["ready"] is False
    assert result["direction"] == "NEUTRO"



def test_gate_uses_ohlc_estimate_when_real_volume_is_missing():
    gate = _rsi_kdj_flow_gate({
        "rsi": 60,
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "kdj_j_previous": 60, "kdj_k_previous": 65, "kdj_d_previous": 62,
        "buyer_strength_score": 30, "seller_strength_score": 20,
        "flow_volume_available": False,
        "market_flow": 0.12, "candle_flow": 0.09,
    })

    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["flow_source"] == "OHLC_ESTIMATED"
    assert gate["estimated_flow_passed"] is True
    assert gate["volume_available"] is False


def test_gate_keeps_real_volume_as_preferred_source():
    gate = _rsi_kdj_flow_gate({
        "rsi": 40,
        "kdj_j": 20, "kdj_k": 30, "kdj_d": 35,
        "kdj_j_previous": 40, "kdj_k_previous": 35, "kdj_d_previous": 38,
        "buyer_strength_score": 20, "seller_strength_score": 30,
        "flow_volume_available": True,
        "market_volume_flow": -0.12, "candle_volume_flow": -0.08,
    })

    assert gate["passed"] is True
    assert gate["direction"] == "PUT"
    assert gate["flow_source"] == "REAL_VOLUME"
    assert gate["estimated_flow_passed"] is False


def test_gate_does_not_pass_when_ohlc_estimates_disagree():
    gate = _rsi_kdj_flow_gate({
        "rsi": 60,
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "kdj_j_previous": 60, "kdj_k_previous": 65, "kdj_d_previous": 62,
        "buyer_strength_score": 30, "seller_strength_score": 20,
        "flow_volume_available": False,
        "market_flow": 0.12, "candle_flow": -0.02,
    })

    assert gate["passed"] is False
    assert gate["reason"] == "AGUARDANDO_FLUXO_OHLC_DIRECIONAL"


def test_gate_keeps_rsi_middle_band_neutral():
    gate = _rsi_kdj_flow_gate({
        "rsi": 46,
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
    })

    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"
    assert gate["reason"] == "AGUARDANDO_RSI_SAIR_DA_FAIXA_41_51"



def test_weighted_price_action_gate_accepts_confluence_without_every_filter():
    gate = _price_action_primary_gate({
        "trend_direction": "CALL",
        "market_structure_direction": "NEUTRO",
        "price_action_direction": "CALL",
        "flow_direction": "NEUTRO",
        "market_flow": 0.08,
        "candle_flow": 0.07,
        "buyer_strength_score": 42,
        "seller_strength_score": 20,
        "previous_candle_direction": "NEUTRO",
        "rsi": 58,
        "rsi_direction": "UP",
        "kdj_k": 72,
        "kdj_d": 61,
        "kdj_j": 78,
        "kdj_j_direction": "UP",
        "flow_volume_available": False,
    })

    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["minimum_confirmations"] == 2
    assert "FLUXO_OHLC_ESTIMADO" in gate["directional_evidence"]["CALL"]


def test_weighted_price_action_gate_keeps_strong_opposing_flow_blocked():
    gate = _price_action_primary_gate({
        "trend_direction": "CALL",
        "price_action_direction": "CALL",
        "flow_direction": "PUT",
        "market_flow": -0.20,
        "candle_flow": -0.18,
        "buyer_strength_score": 10,
        "seller_strength_score": 45,
        "previous_candle_direction": "CALL",
        "previous_candle_strength": 30,
        "previous_candle_body_ratio": 0.20,
        "rsi": 55,
        "rsi_direction": "UP",
        "kdj_k": 70,
        "kdj_d": 60,
        "kdj_j": 75,
        "kdj_j_direction": "UP",
        "flow_volume_available": False,
    })

    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"
    assert gate["reason"] == "BLOQUEADO_POR_FLUXO_FORTE_CONTRARIO"



def test_kdj_j_crossing_above_k_and_d_triggers_call_with_buyer_strength():
    gate = _price_action_primary_gate({
        "rsi": 55,
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "kdj_j_previous": 50, "kdj_k_previous": 60, "kdj_d_previous": 55,
        "buyer_strength_score": 42, "seller_strength_score": 15,
        "candle_strength_direction": "CALL", "candle_body_flow": 0.20,
        "trend_direction": "CALL", "flow_direction": "CALL",
        "market_flow": 0.12, "candle_flow": 0.10,
        "flow_volume_available": False,
    })

    assert gate["passed"] is True
    assert gate["direction"] == "CALL"
    assert gate["kdj_j_crossed_up_both"] is True
    assert gate["kdj_crossover_strength_confirmed"] is True
    assert gate["kdj_crossover_entry_timing"] == "NEXT_CANDLE_AFTER_CLOSED_CROSS"


def test_kdj_j_crossing_below_k_and_d_triggers_put_with_seller_strength():
    gate = _price_action_primary_gate({
        "rsi": 35,
        "kdj_j": 20, "kdj_k": 30, "kdj_d": 40,
        "kdj_j_previous": 50, "kdj_k_previous": 40, "kdj_d_previous": 45,
        "buyer_strength_score": 12, "seller_strength_score": 42,
        "candle_strength_direction": "PUT", "candle_body_flow": -0.20,
        "trend_direction": "PUT", "flow_direction": "PUT",
        "market_flow": -0.12, "candle_flow": -0.10,
        "flow_volume_available": False,
    })

    assert gate["passed"] is True
    assert gate["direction"] == "PUT"
    assert gate["kdj_j_crossed_down_both"] is True
    assert gate["kdj_crossover_strength_confirmed"] is True


def test_kdj_j_cross_without_directional_strength_waits():
    gate = _price_action_primary_gate({
        "rsi": 55,
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "kdj_j_previous": 50, "kdj_k_previous": 60, "kdj_d_previous": 55,
        "buyer_strength_score": 20, "seller_strength_score": 18,
        "candle_strength_direction": "NEUTRO", "candle_body_flow": 0.01,
        "trend_direction": "CALL", "flow_direction": "CALL",
        "market_flow": 0.12, "candle_flow": 0.10,
        "flow_volume_available": False,
    })

    assert gate["passed"] is False
    assert gate["direction"] == "NEUTRO"
    assert gate["reason"] == "CRUZAMENTO_J_K_D_SEM_FORCA_DIRECIONAL"


def test_rsi_exhaustion_proximity_blocks_opposite_entry():
    call_gate = _price_action_primary_gate({
        "rsi": 66,
        "kdj_j": 80, "kdj_k": 70, "kdj_d": 60,
        "kdj_j_previous": 50, "kdj_k_previous": 60, "kdj_d_previous": 55,
        "buyer_strength_score": 42, "seller_strength_score": 15,
        "candle_strength_direction": "CALL", "candle_body_flow": 0.20,
        "trend_direction": "CALL", "flow_direction": "CALL",
        "market_flow": 0.12, "candle_flow": 0.10,
        "flow_volume_available": False,
    })
    put_gate = _price_action_primary_gate({
        "rsi": 27,
        "kdj_j": 20, "kdj_k": 30, "kdj_d": 40,
        "kdj_j_previous": 50, "kdj_k_previous": 40, "kdj_d_previous": 45,
        "buyer_strength_score": 12, "seller_strength_score": 42,
        "candle_strength_direction": "PUT", "candle_body_flow": -0.20,
        "trend_direction": "PUT", "flow_direction": "PUT",
        "market_flow": -0.12, "candle_flow": -0.10,
        "flow_volume_available": False,
    })

    assert call_gate["passed"] is False
    assert call_gate["reason"] == "AGUARDANDO_RSI_ALIVIAR_ZONA_DE_EXAUSTAO"
    assert put_gate["passed"] is False
    assert put_gate["reason"] == "AGUARDANDO_RSI_ALIVIAR_ZONA_DE_SOBREVENDA"


def test_ema_context_uses_9_20_100_and_never_selects_direction():
    result = analyze_candles(sample_candles())
    indicators = result["indicators"]
    assert indicators["ema20"] is not None
    assert indicators["ema100"] is not None
    assert indicators["ema_confirmation_role"] == "CONFIRMATION_ONLY_NO_TRIGGER"


def test_primary_gate_blocks_buy_near_overbought_and_put_near_oversold():
    from strategy import _price_action_primary_gate

    call = _price_action_primary_gate({
        "rsi": 66, "rsi_direction": "UP",
        "kdj_j": 90, "kdj_k": 80, "kdj_d": 70,
    })
    put = _price_action_primary_gate({
        "rsi": 27, "rsi_direction": "DOWN",
        "kdj_j": 10, "kdj_k": 20, "kdj_d": 30,
    })
    assert call["direction"] == "NEUTRO"
    assert put["direction"] == "NEUTRO"
