"""11.20 배선 잠금 (bumsu, s2r 호환): 목 U2D2 는 4090, 콘솔·녹화기는 5090.

이 테스트가 깨지면 누가 목을 5090 으로 옮기는 수정을 한 것이다. bumsu 와 정하기 전에는 테스트를
고치지 말고 수정을 되돌린다. (src/motion_acq/console/layout.py 맨 위 참고)
"""

from __future__ import annotations

from motion_acq.console import layout, units


def test_station_file_matches_the_lock():
    station = units.Station.load(layout.LOCK["station"])
    assert layout.code_problems(station) == []


def test_lock_values_are_the_agreed_wiring():
    assert layout.LOCK == {
        "station": "arm4090",
        "vision_host": "192.168.0.40",
        "console_host": "192.168.0.50",
        "u2d2": "FT763P8T",
    }


def test_moving_the_neck_to_5090_is_caught():
    station = units.Station.load(layout.LOCK["station"])
    rig = {k: v for k, v in station.rig.items() if k != "vision"}  # head runs locally = neck moved to 5090
    moved = units.Station(station.name, rig)
    assert layout.code_problems(moved)
