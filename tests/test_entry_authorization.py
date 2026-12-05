import os

os.environ.setdefault("MONGO_URL", "mongodb://127.0.0.1:27017")
os.environ.setdefault("DB_NAME", "purple_signal_ci")
os.environ.setdefault("JWT_SECRET", "ci-only-placeholder")

from server import _entry_status_approved


def test_confirmed_status_is_accepted_for_order_authorization():
    assert _entry_status_approved("CONFIRMED") is True


def test_waiting_volume_is_not_accepted_for_order_authorization():
    assert _entry_status_approved("WAITING_VOLUME") is False


def test_legacy_approved_statuses_remain_accepted():
    assert _entry_status_approved("APPROVED") is True
    assert _entry_status_approved("FUSION_APPROVED") is True
    assert _entry_status_approved("PRICE_ACTION_APPROVED") is True
