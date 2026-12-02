import sys

from core.power import disable_power_throttling


def test_turns_throttling_off_on_windows_and_is_a_noop_elsewhere():
    assert disable_power_throttling() is (sys.platform == "win32")
