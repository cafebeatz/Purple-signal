from types import SimpleNamespace

from broker_worker import _closed_option_from_history


def test_closed_option_is_recovered_from_history_by_id():
    expected = {"id": [987654], "win": "win", "amount": 2, "win_amount": 3.76}

    class FakeAPI:
        get_options_v2_data = None

        def get_options_v2(self, limit, option_types):
            assert limit == 50
            assert option_types == "binary,turbo"
            self.get_options_v2_data = {"msg": {"closed_options": [expected]}}

    client = SimpleNamespace(api=FakeAPI())
    assert _closed_option_from_history(client, 987654) == expected


def test_closed_option_history_does_not_match_another_order():
    class FakeAPI:
        get_options_v2_data = None

        def get_options_v2(self, limit, option_types):
            self.get_options_v2_data = {
                "msg": {"closed_options": [{"id": [111], "win": "win"}]}
            }

    client = SimpleNamespace(api=FakeAPI())
    assert _closed_option_from_history(client, 222) is None
