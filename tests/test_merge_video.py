"""bumsu 11.18: macq merge-video picks each camera frame by time across the two PCs' clocks."""

from __future__ import annotations

import numpy as np

from motion_acq.scripts.merge_video import episode_offset_ns, pick_frames


def test_offset_is_the_median_over_synced_rows():
    aligned = np.array([1_000, 2_005, 3_000, 4_000, 0])
    device = np.array([0, 1_000, 2_000, 3_000, 0])  # first row unsynced (device 0), last empty
    assert episode_offset_ns(aligned, device) == 1_000
    assert episode_offset_ns(np.array([5, 6]), np.array([5, 6])) is None  # aligned == device: never synced


def test_nearest_frame_and_skew_limit():
    frames = np.array([0, 33, 66, 100, 133])
    idx, ok = pick_frames(np.array([-5, 15, 17, 50, 140, 300]), frames, max_skew_ns=20)
    assert idx.tolist() == [0, 0, 1, 2, 4, 4]  # 50 is 16 from 66, 17 from 33
    assert ok.tolist() == [True, True, True, True, True, False]  # 300 is 167 past the last frame


def test_no_frames_marks_everything_unhealthy():
    idx, ok = pick_frames(np.array([1, 2]), np.array([], np.int64), max_skew_ns=10)
    assert not ok.any() and idx.tolist() == [0, 0]
