import pytest

from broker_worker import _closed_trade_values


def test_win_with_88_percent_payout_keeps_stake_gross_return_and_net_profit_separate():
    values = _closed_trade_values(
        {"sum": 20, "profit": 88, "win_amount": 37.60}, "WIN", 20
    )
    assert values == {
        "amount": 20.0,
        "gross_return": 37.6,
        "profit": 17.6,
        "payout_percent": 88.0,
    }


def test_win_uses_payout_percent_when_gross_return_is_not_present():
    values = _closed_trade_values({"sum": 20, "profit": 88}, "WIN", 20)
    assert values["amount"] == 20.0
    assert values["gross_return"] == 37.6
    assert values["profit"] == 17.6


def test_win_does_not_treat_profit_percent_as_money_when_win_amount_exists():
    values = _closed_trade_values(
        {"sum": 20, "profit": 88, "win_amount": 37.60}, "WIN", 20
    )
    assert values["profit"] != 88.0
    assert values["gross_return"] == 37.6


def test_loss_uses_real_stake_and_zero_gross_return():
    values = _closed_trade_values({"sum": 20, "win": "loose"}, "LOSS", 20)
    assert values["amount"] == 20.0
    assert values["gross_return"] == 0.0
    assert values["profit"] == -20.0


def test_tie_returns_the_stake_without_profit_or_loss():
    values = _closed_trade_values({"sum": 20}, "EMPATE", 20)
    assert values["gross_return"] == 20.0
    assert values["profit"] == 0.0


def test_scaled_amount_fallback_is_converted_from_micros():
    values = _closed_trade_values({"amount": 20_000_000, "profit": 88}, "WIN", 0)
    assert values["amount"] == 20.0
    assert values["gross_return"] == 37.6
    assert values["profit"] == 17.6


def test_missing_money_data_does_not_invent_a_win_amount():
    with pytest.raises(ValueError):
        _closed_trade_values({"sum": 20}, "WIN", 20)
