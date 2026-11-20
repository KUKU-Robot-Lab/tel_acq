import numpy as np
import pandas as pd

from motion_acq.scripts.check_data import Report, check_cameras, check_hands, check_task, check_time

N = 60  # 2 s at 30 fps


def _table(**cols) -> pd.DataFrame:
    base = {"timestamp": np.arange(N) / 30.0, "frame_index": np.arange(N), "episode_index": np.zeros(N)}
    base.update(cols)
    return pd.DataFrame({k: list(np.asarray(v).reshape(N, -1)) for k, v in base.items()})


def test_flags_time_gap_camera_freeze_and_hand_hold_but_not_startup_homing():
    ts = np.arange(N) / 30.0
    ts[30:] += 0.1  # a dropped stretch
    seq = np.arange(N)
    seq[10:20] = 10  # camera stuck for 10 ticks
    status = np.ones(N, dtype=int)
    status[:3] = 4  # homing at start: normal
    status[40:] = 2  # hold after start: suspicious
    t = _table(timestamp=ts, **{
        "observation.camera.head.sequence": seq,
        "observation.camera.head.healthy": np.ones(N),
        "observation.hand.right.status": status,
        "observation.glove.right.angles": np.zeros((N, 20)),
    })
    rep = Report("x", frames=N)
    check_time(rep, t)
    check_cameras(rep, t, ["head"])
    check_hands(rep, t)

    assert any("timestamp" in m for m in rep.fails)
    assert any("head: 화면 멈춤" in m for m in rep.warns)
    assert any("hold" in m for m in rep.warns)
    assert not any("homing" in m for m in rep.warns)
    assert any("글러브" in m for m in rep.warns)
    assert rep.verdict == "FAIL"


def test_two_episodes_restarting_time_axis_are_not_a_gap():
    half = np.arange(N // 2)
    t = _table(timestamp=np.r_[half, half] / 30.0, frame_index=np.r_[half, half],
               episode_index=np.r_[np.zeros(N // 2), np.ones(N // 2)])
    rep = Report("x", frames=N)
    check_time(rep, t)
    assert rep.fails == []


def _pour(right: tuple[int, int], left: tuple[int, int], n: int = 300) -> pd.DataFrame:
    """Hand commands closed over [a, b) frames, holding force while closed, arms still."""
    cols = {"timestamp": np.arange(n) / 30.0, "frame_index": np.arange(n), "episode_index": np.zeros(n),
            "observation.state": np.zeros((n, 14))}
    for side, (a, b) in (("right", right), ("left", left)):
        cmd, force = np.zeros((n, 6)), np.zeros((n, 6))
        cmd[a:b, 2:], force[a:b, 2:] = 0.5, 300.0
        cmd[5:10, 2:] = 0.5  # a test squeeze at the start is not a grasp
        cols[f"action.hand.{side}"], cols[f"observation.hand.{side}.joint_force"] = cmd, force
    return pd.DataFrame({k: list(np.asarray(v).reshape(n, -1)) for k, v in cols.items()})


def test_pour_task_order_and_end():
    rep = Report("ok", frames=300)
    check_task(rep, _pour(right=(30, 200), left=(60, 250)))
    assert rep.fails == [] and rep.warns == [], (rep.fails, rep.warns)

    rep = Report("cup first, bottle last, never pours", frames=300)
    check_task(rep, _pour(right=(150, 240), left=(30, 160)))
    assert any("컵을 병보다 먼저" in m for m in rep.fails)
    assert any("늦게 놓음" in m for m in rep.fails)

    rep = Report("still holding", frames=300)
    check_task(rep, _pour(right=(30, 300), left=(60, 250)))
    assert any("아직 쥐고" in m for m in rep.fails)
