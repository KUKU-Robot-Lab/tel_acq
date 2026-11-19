"""macq record-video (bumsu 11.18): the station cameras on the vision PC, saved as a LeRobot v3 dataset.

The Quest, the head D435i (through quest-view) and the wrist D405s are plugged into the vision PC; the
arms, hands, neck and the recorder (macq teleop-record, no cameras) run on the console PC. This program
records the cameras with the recorder's own camera code, encoder and LeRobot writer, one row per 1/fps,
each camera's frame nearest that time with its capture time (this PC's CLOCK_MONOTONIC) in
observation.camera.<cam>.sample_time_ns. ``macq merge-video`` puts the frames next to the recorder's
rows later, using the 4090 <-> 5090 clock offset the recorder measured on the quest-view time-sync.

    MACQ_STATION=arm4090 macq record-video --cameras head,right_wrist,left_wrist --output-dir outputs/x_video \
        --control-port 47130

bumsu 11.19: episodes follow the recorder's. teleop-record (--video-control) sends UDP datagrams
"start <ep>", "save <ep>" and "discard <ep>"; rows are written only between start and save/discard, so
10 robot episodes give 10 video episodes. Runs until SIGINT (the console sends Ctrl+C through ssh -tt);
an episode still open then is discarded, as the recorder discards an interrupted one.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("record_video")

SYNC_LAG_S = 0.04  # as teleop-record: ask for frames slightly in the past so every camera has one
STALE_S = 0.5
MAX_SKEW_S = 0.06
ONE_FILE_PER_EPISODE_MB = 0.001  # any episode is bigger, so every save opens a new video file


def apply_control(recording: bool, message: str) -> str:
    """The action for one control datagram: start, save, discard, restart (discard the open one, start) or ignore."""
    command = message.split()[0] if message.split() else ""
    if command == "start":
        return "restart" if recording else "start"
    if command in ("save", "discard"):
        return command if recording else "ignore"
    return "ignore"


def recorder_name(video_dir_name: str) -> str:
    """The robot dataset a video folder belongs to: arm4090_<ts>_video -> arm4090_<ts>."""
    return video_dir_name.removesuffix("_video")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="macq record-video", description=__doc__.split("\n\n")[0])
    p.add_argument("--cameras", required=True, help="comma list of station camera names")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--control-port", type=int, required=True, help="UDP port for the recorder's start/save/discard")
    # a lost "save"/"discard" datagram must not record forever: an episode this long is dropped
    p.add_argument("--max-episode-s", type=float, default=900.0)
    p.add_argument("--rig-config", type=Path, default=None, help="default: the MACQ_STATION rig")
    return p.parse_args(argv)


def video_features(names: list[str], specs: list[dict]) -> dict:
    from motion_acq.cameras.usb import camera_output_size
    from motion_acq.dataset.raw import camera_health_features, capture_timing_features

    by_name = {str(s["name"]): s for s in specs}
    features: dict = {}
    for name in names:
        width, height = camera_output_size(by_name.get(name, {}), default_width=640, default_height=480)
        features[f"observation.images.{name}"] = {"dtype": "video", "shape": (height, width, 3),
                                                  "names": ["height", "width", "channel"]}
    features.update(capture_timing_features())
    features.update(camera_health_features(names))
    return {k: {**v, "shape": tuple(v["shape"])} for k, v in features.items()}


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    # first, before the slow imports: a Ctrl+C during them must still save-and-stop, not be lost
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    # bound before the slow imports: a "start" sent meanwhile waits in the socket buffer
    control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    control.bind(("0.0.0.0", args.control_port))
    control.setblocking(False)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from motion_acq.cameras.usb import (build_camera_specs, camera_output_size, connect_cameras,
                                        disconnect_cameras, read_camera_samples, resolve_camera_ids)
    from motion_acq.config import STATION_ENV, station_rig_config
    from motion_acq.dataset.writer import update_handumi_metadata
    from motion_acq.scripts.record import _install_strict_streaming_encoder, _select_video_encoder
    from motion_acq.scripts.teleop_record import AsyncLeRobotWriter, DatasetWriteError

    rig = args.rig_config or station_rig_config()
    names = [n.strip() for n in args.cameras.split(",") if n.strip()]
    out = args.output_dir.resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists")
    ids = resolve_camera_ids(None, rig, camera_names=names)
    specs, _ = build_camera_specs(ids, camera_names=names, laptop_camera=False, laptop_cam_id=0,
                                  laptop_cam_name="laptop", rig_config=rig, default_fps=args.fps)
    cameras = connect_cameras(specs, fps=args.fps, width=640, height=480, zero_non_laptop=False)
    writer = None
    try:
        sizes = [camera_output_size(s, default_width=640, default_height=480) for s in specs]
        encoder = _select_video_encoder(policy="auto", requested_vcodec=None, width=max(w for w, _ in sizes),
                                        height=max(h for _, h in sizes), fps=args.fps, camera_count=len(names),
                                        requested_threads=None)
        log.info("video encoder %s (%s)", encoder.vcodec, "hardware" if encoder.hardware else "CPU")
        dataset = LeRobotDataset.create(repo_id=f"local/{out.name}", root=out, fps=args.fps, robot_type="vision",
                                        features=video_features(names, specs), use_videos=True,
                                        image_writer_processes=0, image_writer_threads=0, vcodec=encoder.vcodec,
                                        streaming_encoding=True, encoder_queue_maxsize=max(1, args.fps),
                                        encoder_threads=encoder.threads)
        _install_strict_streaming_encoder(dataset)
        # 11.19 user: one mp4 per episode per camera (v3 appends episodes to file-NNN.mp4 until this size)
        dataset.meta.update_chunk_settings(video_files_size_in_mb=ONE_FILE_PER_EPISODE_MB)
        update_handumi_metadata(out, {"vision_recording": {
            "host": socket.gethostname(), "cameras": names, "time_base": "CLOCK_MONOTONIC of this PC (ns)",
            # 11.19: the robot dataset this folder pairs with (the console names it <recorder>_video)
            "recorder": recorder_name(out.name), "station": os.environ.get(STATION_ENV, ""),
            "episodes": "the recorder's (UDP start/save/discard)",
            "merge": "macq merge-video <recorder dataset> --video <this folder>"}})
        writer = AsyncLeRobotWriter(dataset, max_pending_frames=max(2, args.fps * 2), use_videos=True)
        max_rows = max(1, int(round(args.max_episode_s * args.fps)))
        period_ns = int(1e9 / args.fps)
        next_ns = time.monotonic_ns()
        rows = episodes = skipped = 0
        recording = False
        log.info("cameras %s ready, waiting for the recorder on UDP %d (Ctrl+C: stop)", ", ".join(names),
                 args.control_port)
        if stop.is_set():
            log.info("stopped before the first frame")
        def drop(reason: str) -> None:
            """Throw the open episode away; a writer error then no longer blocks later episodes or finalize."""
            nonlocal recording, rows
            try:
                writer.clear_episode()  # also resets the writer's episode error
            except DatasetWriteError:
                log.exception("clearing the episode failed")
            log.warning("%s: discarded the open episode (%d rows)", reason, rows)
            recording, rows = False, 0

        def drain() -> None:
            """Apply every control datagram that arrived since the last tick."""
            nonlocal recording, rows, episodes
            while True:
                try:
                    message = control.recv(256).decode("utf-8", "replace").strip()
                except BlockingIOError:
                    return
                action = apply_control(recording, message)
                if action == "ignore":
                    log.warning("ignored %r (recording=%s)", message, recording)
                elif action == "save" and rows == 0:  # start and save in one tick: nothing to save
                    drop(f"{message} (no rows)")
                elif action == "save":
                    try:
                        writer.save_episode(rows)
                    except DatasetWriteError:
                        log.exception("%s: saving the video episode failed", message)
                        drop(message)
                    else:
                        episodes += 1
                        log.info("%s: saved video episode %d (%d rows)", message, episodes - 1, rows)
                        recording, rows = False, 0
                else:
                    if recording:  # discard, or a start while one is open (its save was lost)
                        drop(message)
                    if action in ("start", "restart"):
                        recording, rows = True, 0
                        log.info("%s: recording", message)

        while not stop.is_set():
            drain()
            now = time.monotonic_ns()
            # read every tick, recording or not, so the camera buffers never back up between episodes
            frame, _ = read_camera_samples(cameras, names, target_time_ns=now - int(SYNC_LAG_S * 1e9),
                                           record_time_ns=now, width=640, height=480, stale_timeout_s=STALE_S,
                                           max_sync_skew_s=MAX_SKEW_S)
            if recording:
                frame["observation.sync.target_time_ns"] = np.array([now - int(SYNC_LAG_S * 1e9)], dtype=np.int64)
                frame["observation.sync.record_time_ns"] = np.array([now], dtype=np.int64)
                frame["task"] = "video"
                try:
                    writer.add_frame(frame)
                    rows += 1
                except DatasetWriteError:
                    log.exception("writing a frame failed")
                    drop("write error")
                if rows >= max_rows:
                    drop(f"no save/discard after {args.max_episode_s:.0f} s")
            next_ns += period_ns
            wait = next_ns - time.monotonic_ns()
            if wait > 0:
                stop.wait(wait / 1e9)
            elif wait < -period_ns:  # fell behind: keep the 1/fps grid, do not burst
                missed = -wait // period_ns
                skipped += missed
                next_ns += missed * period_ns
        drain()  # a "save" that arrived with the stop must still save
        if recording:
            drop("stopped mid-episode")
        log.info("stopped: %d video episodes, %d late ticks skipped", episodes, skipped)
    finally:
        if writer is not None:
            writer.finalize()
        disconnect_cameras(cameras)
        control.close()
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
