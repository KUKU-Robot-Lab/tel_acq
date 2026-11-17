"""macq record-video (bumsu 11.18): the station cameras on the vision PC, saved as a LeRobot v3 dataset.

The Quest, the head D435i (through quest-view) and the wrist D405s are plugged into the vision PC; the
arms, hands, neck and the recorder (macq teleop-record, no cameras) run on the console PC. This program
records the cameras with the recorder's own camera code, encoder and LeRobot writer, one row per 1/fps,
each camera's frame nearest that time with its capture time (this PC's CLOCK_MONOTONIC) in
observation.camera.<cam>.sample_time_ns. ``macq merge-video`` puts the frames next to the recorder's
rows later, using the 4090 <-> 5090 clock offset the recorder measured on the quest-view time-sync.

    MACQ_STATION=arm4090 macq record-video --cameras head,right_wrist,left_wrist --output-dir outputs/x_video

Runs until SIGINT (the console sends Ctrl+C through ssh -tt), then saves the last chunk. Episodes are
fixed-length chunks (--chunk-s) so memory and the encoder queue stay bounded; they are not the
recorder's episodes.
"""

from __future__ import annotations

import argparse
import logging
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="macq record-video", description=__doc__.split("\n\n")[0])
    p.add_argument("--cameras", required=True, help="comma list of station camera names")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fps", type=int, default=30)
    # each chunk save pauses the loop ~0.25 s (measured 11.17 on 4090: ~7 ticks); merge marks those rows unhealthy
    p.add_argument("--chunk-s", type=float, default=300.0, help="episode length of the video dataset")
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
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from motion_acq.cameras.usb import (build_camera_specs, camera_output_size, connect_cameras,
                                        disconnect_cameras, read_camera_samples, resolve_camera_ids)
    from motion_acq.config import station_rig_config
    from motion_acq.dataset.writer import update_handumi_metadata
    from motion_acq.scripts.record import _install_strict_streaming_encoder, _select_video_encoder
    from motion_acq.scripts.teleop_record import AsyncLeRobotWriter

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
        update_handumi_metadata(out, {"vision_recording": {
            "host": socket.gethostname(), "cameras": names, "time_base": "CLOCK_MONOTONIC of this PC (ns)",
            "chunk_s": args.chunk_s, "merge": "macq merge-video <recorder dataset> --video <this folder>"}})
        writer = AsyncLeRobotWriter(dataset, max_pending_frames=max(2, args.fps * 2), use_videos=True)
        chunk = max(1, int(round(args.chunk_s * args.fps)))
        period_ns = int(1e9 / args.fps)
        next_ns = time.monotonic_ns()
        rows = episodes = skipped = 0
        log.info("recording %s to %s (Ctrl+C: save and stop)", ", ".join(names), out)
        if stop.is_set():
            log.info("stopped before the first frame")
        while not stop.is_set():
            now = time.monotonic_ns()
            frame, _ = read_camera_samples(cameras, names, target_time_ns=now - int(SYNC_LAG_S * 1e9),
                                           record_time_ns=now, width=640, height=480, stale_timeout_s=STALE_S,
                                           max_sync_skew_s=MAX_SKEW_S)
            frame["observation.sync.target_time_ns"] = np.array([now - int(SYNC_LAG_S * 1e9)], dtype=np.int64)
            frame["observation.sync.record_time_ns"] = np.array([now], dtype=np.int64)
            frame["task"] = "video"
            writer.add_frame(frame)
            rows += 1
            if rows >= chunk:
                writer.save_episode(rows)
                episodes, rows = episodes + 1, 0
                log.info("saved chunk %d", episodes)
            next_ns += period_ns
            wait = next_ns - time.monotonic_ns()
            if wait > 0:
                stop.wait(wait / 1e9)
            elif wait < -period_ns:  # fell behind: keep the 1/fps grid, do not burst
                missed = -wait // period_ns
                skipped += missed
                next_ns += missed * period_ns
        if rows:
            writer.save_episode(rows)
            episodes += 1
        log.info("stopped: %d chunks, %d late ticks skipped", episodes, skipped)
    finally:
        if writer is not None:
            writer.finalize()
        disconnect_cameras(cameras)
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
