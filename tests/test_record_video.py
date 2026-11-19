"""bumsu 11.19: macq record-video follows the recorder's episodes (UDP start/save/discard)."""

from __future__ import annotations

from motion_acq.scripts.record_video import apply_control


def test_start_then_save_or_discard():
    assert apply_control(False, "start 3") == "start"
    assert apply_control(True, "save 3") == "save"
    assert apply_control(True, "discard 3") == "discard"


def test_out_of_order_messages():
    assert apply_control(True, "start 4") == "restart"  # lost save/discard: drop the open one, start again
    assert apply_control(False, "save 4") == "ignore"
    assert apply_control(False, "discard") == "ignore"
    assert apply_control(False, "") == "ignore"
    assert apply_control(True, "hello") == "ignore"
