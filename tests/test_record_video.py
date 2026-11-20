"""bumsu 11.19: macq record-video follows the recorder's episodes (UDP start/save/discard)."""

from __future__ import annotations

import pytest

from motion_acq.scripts.record_video import apply_control, recorder_name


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


class _FakeDataset:
    def __init__(self, fail_save: bool = False) -> None:
        self.fail_save = fail_save
        self.saved = self.cleared = 0

    def save_episode(self) -> None:
        if self.fail_save:
            raise RuntimeError("disk full")
        self.saved += 1

    def clear_episode_buffer(self) -> None:
        self.cleared += 1

    def finalize(self) -> None:
        pass


class _Sent:
    def __init__(self) -> None:
        self.commands: list[str] = []

    def send(self, command: str) -> None:
        self.commands.append(command)


def _writer(dataset):
    from motion_acq.scripts.teleop_record import AsyncLeRobotWriter

    writer = AsyncLeRobotWriter(dataset, max_pending_frames=4, use_videos=False)
    writer.video_control = _Sent()
    return writer


def test_save_and_every_discard_path_reach_the_vision_pc():
    """Space saves -> save; R, Q, 정지 and rejected attempts all end in clear_episode -> discard."""
    writer = _writer(_FakeDataset())
    try:
        writer.video_event("start 1")
        writer.save_episode(0)
        writer.video_event("start 2")
        writer.clear_episode()
        assert writer.video_control.commands == ["start 1", "save", "start 2", "discard"]
    finally:
        writer.finalize()


def test_a_failed_save_sends_no_save():
    from motion_acq.scripts.teleop_record import DatasetWriteError

    writer = _writer(_FakeDataset(fail_save=True))
    try:
        with pytest.raises(DatasetWriteError):
            writer.save_episode(0)
        writer.clear_episode()  # what teleop-record does next
        assert writer.video_control.commands == ["discard"]
    finally:
        writer.close()


def test_video_folder_names_its_robot_dataset():
    assert recorder_name("arm4090_20261119_214541_video") == "arm4090_20261119_214541"


def test_merge_refuses_a_video_from_another_recording(tmp_path):
    from motion_acq.scripts.merge_video import check_pair

    rec = tmp_path / "arm4090_20261119_214541"
    rec_info = {"total_episodes": 2}

    def video(recorder, episodes=2):
        return {"total_episodes": episodes, "handumi": {"vision_recording": {"recorder": recorder} if recorder else {}}}

    check_pair(rec, rec_info, video("arm4090_20261119_214541"))
    check_pair(rec, rec_info, video(None, episodes=5))  # 11.19 and older video folders: no name, 300 s chunks
    with pytest.raises(SystemExit):
        check_pair(rec, rec_info, video("arm4090_20261119_203622"))
    with pytest.raises(SystemExit):  # one side lost an episode
        check_pair(rec, rec_info, video("arm4090_20261119_214541", episodes=1))
