"""macq merge-video (bumsu 11.18): put the vision PC's camera frames next to the recorder's rows.

    macq merge-video outputs/arm4090_<ts> --video outputs/arm4090_<ts>_video [--out outputs/arm4090_<ts>_merged]

The recorder (console PC, no cameras) and macq record-video (vision PC) write two LeRobot datasets on
two clocks. The recorder's Quest tracker pinged quest-view on the vision PC all session, so each of its
rows holds that clock offset: observation.tracking.aligned_time_ns - device_time_ns = console - vision
CLOCK_MONOTONIC. A recorder row at observation.sync.target_time_ns T wants, from every camera, the frame
captured nearest T - offset (vision clock); a frame further than --max-skew-s away is marked unhealthy.

Writes a new dataset with the recorder's features plus observation.images.<cam> and
observation.camera.<cam>.{sample_time_ns,sequence,healthy}, the same layout a one-PC recording has.
Train on arm4090_<ts> (one PC, cameras inside) or arm4090_<ts>_merged; the camera-less robot folder and
<ts>_video are the raw halves of a merged one.
The two inputs are left as they are.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("merge_video")

DEFAULT_KEYS = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def episode_offset_ns(aligned_ns: np.ndarray, device_ns: np.ndarray) -> int | None:
    """Median console - vision clock offset of one episode's rows (rows without a synced pose skipped)."""
    aligned_ns, device_ns = np.asarray(aligned_ns, np.int64), np.asarray(device_ns, np.int64)
    ok = (device_ns > 0) & (aligned_ns > 0) & (aligned_ns != device_ns)
    return int(np.median(aligned_ns[ok] - device_ns[ok])) if ok.any() else None


def pick_frames(want_ns: np.ndarray, frame_ns: np.ndarray, max_skew_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """(index into frame_ns of the nearest frame, healthy) per wanted time. frame_ns sorted ascending."""
    want_ns, frame_ns = np.asarray(want_ns, np.int64), np.asarray(frame_ns, np.int64)
    if frame_ns.size == 0:
        return np.zeros(want_ns.shape, np.int64), np.zeros(want_ns.shape, bool)
    right = np.clip(np.searchsorted(frame_ns, want_ns), 0, frame_ns.size - 1)
    left = np.clip(right - 1, 0, frame_ns.size - 1)
    nearest = np.where(np.abs(frame_ns[left] - want_ns) <= np.abs(frame_ns[right] - want_ns), left, right)
    return nearest, np.abs(frame_ns[nearest] - want_ns) <= max_skew_ns


def _col(series) -> np.ndarray:
    """A shape-(1,) feature column (scalars or 1-element lists in the parquet) as int64."""
    return np.array([int(np.ravel(v)[0]) for v in series], np.int64)


def _table(root: Path):
    import pyarrow.parquet as pq

    return pq.read_table(root / "data").to_pandas().sort_values("index").reset_index(drop=True)


def _tasks(root: Path) -> dict[int, str]:
    import pandas as pd

    df = pd.read_parquet(root / "meta" / "tasks.parquet")
    return {int(i): str(t) for t, i in zip(df.index, df["task_index"])}


def _image(item: dict, key: str) -> np.ndarray:
    t = item[key]
    return (t.permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)


def check_pair(rec_root: Path, rec_info: dict, vid_info: dict) -> None:
    """Refuse a video folder recorded next to another robot dataset (11.19+ video folders name theirs)."""
    paired = ((vid_info.get("handumi") or {}).get("vision_recording") or {}).get("recorder")
    if paired and paired != rec_root.name:
        raise SystemExit(f"this video belongs to {paired}, not {rec_root.name}")
    # 11.19+ video episodes are the recorder's: a different count means one side lost an episode, and the
    # nearest-frame pick would paste another episode's frames into it
    if paired and vid_info.get("total_episodes") != rec_info.get("total_episodes"):
        raise SystemExit(f"episodes differ: recorder {rec_info.get('total_episodes')}, "
                         f"video {vid_info.get('total_episodes')}")


def merge(rec_root: Path, video_root: Path, out: Path, max_skew_s: float = 0.06) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from motion_acq.dataset.writer import load_info, update_handumi_metadata
    from motion_acq.scripts.record import _select_video_encoder
    from motion_acq.scripts.record_video import ONE_FILE_PER_EPISODE_MB

    rec_info, vid_info = load_info(rec_root), load_info(video_root)
    check_pair(rec_root, rec_info, vid_info)
    if rec_info["fps"] != vid_info["fps"]:
        raise SystemExit(f"fps differ: recorder {rec_info['fps']}, video {vid_info['fps']}")
    cams = [k.split(".", 2)[2] for k, v in vid_info["features"].items()
            if k.startswith("observation.images.") and v["dtype"] == "video"]
    rec, vid, tasks = _table(rec_root), _table(video_root), _tasks(rec_root)
    video = LeRobotDataset(f"local/{video_root.name}", root=video_root)

    feats = {k: v for k, v in rec_info["features"].items() if k not in DEFAULT_KEYS}
    feats.update({k: v for k, v in vid_info["features"].items()
                  if k.startswith(("observation.images.", "observation.camera."))})
    feats = {k: {**v, "shape": tuple(v["shape"])} for k, v in feats.items()}
    shapes = [feats[f"observation.images.{c}"]["shape"] for c in cams]
    encoder = _select_video_encoder(policy="auto", requested_vcodec=None, width=max(s[1] for s in shapes),
                                    height=max(s[0] for s in shapes), fps=rec_info["fps"], camera_count=len(cams),
                                    requested_threads=None)  # the recorder's choice (h264_nvenc), not SVT-AV1 on CPU
    out_ds = LeRobotDataset.create(repo_id=f"local/{out.name}", root=out, fps=rec_info["fps"],
                                   robot_type=rec_info.get("robot_type"), features=feats, use_videos=True,
                                   image_writer_processes=0, image_writer_threads=4, vcodec=encoder.vcodec)
    out_ds.meta.update_chunk_settings(video_files_size_in_mb=ONE_FILE_PER_EPISODE_MB)  # as record-video
    frames = {}  # cam -> (sorted capture times, row index into the video dataset, sequence)
    for cam in cams:
        t = _col(vid[f"observation.camera.{cam}.sample_time_ns"])
        ok = (t > 0) & (_col(vid[f"observation.camera.{cam}.healthy"]) > 0)
        order = np.argsort(t[ok], kind="stable")
        rows = vid["index"].to_numpy()[ok][order]
        seq = _col(vid[f"observation.camera.{cam}.sequence"])[ok][order]
        frames[cam] = (t[ok][order], rows, seq)

    skew_ns = int(max_skew_s * 1e9)
    report = {"episodes": 0, "rows": 0, "unhealthy": dict.fromkeys(cams, 0), "offsets_ms": []}
    rec_keys = [k for k in feats if k in rec.columns]
    for ep, rows in rec.groupby("episode_index", sort=True):
        offset = episode_offset_ns(_col(rows["observation.tracking.aligned_time_ns"]),
                                   _col(rows["observation.tracking.device_time_ns"]))
        if offset is None:
            raise SystemExit(f"episode {ep}: no synced Quest pose, the clock offset is unknown")
        report["offsets_ms"].append(round(offset / 1e6, 3))
        want = _col(rows["observation.sync.target_time_ns"]) - offset
        picks = {cam: pick_frames(want, frames[cam][0], skew_ns) for cam in cams}
        cache: dict[int, dict] = {}  # shortcut: decodes every camera per video row; split per camera if slow
        for i, (_, row) in enumerate(rows.iterrows()):
            frame = {k: np.asarray(row[k], dtype=np.dtype(feats[k]["dtype"])).reshape(feats[k]["shape"])
                     for k in rec_keys}
            for cam in cams:
                times, vrows, seq = frames[cam]
                j, healthy = int(picks[cam][0][i]), bool(picks[cam][1][i])
                vrow = int(vrows[j]) if times.size else 0
                if vrow not in cache:
                    cache = {vrow: video[vrow]}
                frame[f"observation.images.{cam}"] = _image(cache[vrow], f"observation.images.{cam}")
                frame[f"observation.camera.{cam}.sample_time_ns"] = np.array(
                    [int(times[j]) + offset if times.size else 0], np.int64)  # on the recorder's clock
                frame[f"observation.camera.{cam}.sequence"] = np.array([int(seq[j]) if times.size else 0], np.int64)
                frame[f"observation.camera.{cam}.healthy"] = np.array([int(healthy)], np.int64)
                report["unhealthy"][cam] += int(not healthy)
            frame["task"] = tasks[int(row["task_index"])]
            out_ds.add_frame(frame)
        out_ds.save_episode()
        report["episodes"] += 1
        report["rows"] += len(rows)
        log.info("episode %d: %d rows, offset %.1f ms", ep, len(rows), offset / 1e6)
    out_ds.finalize()
    if vid_info.get("total_episodes") != report["episodes"]:  # 11.19+: one video episode per recorder episode
        log.warning("recorder has %d episodes, video %s (older chunked video, or a lost start/save)",
                    report["episodes"], vid_info.get("total_episodes"))
    update_handumi_metadata(out, {**(rec_info.get("handumi") or {}),
                                  "repo_id": f"local/{out.name}",
                                  "video_keys": [f"observation.images.{c}" for c in cams],
                                  "merged_video": {"recorder": str(rec_root), "video": str(video_root),
                                                   "max_sync_skew_s": max_skew_s, **report}})
    return report


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(prog="macq merge-video", description=__doc__.split("\n\n")[0])
    p.add_argument("recording", type=Path, help="the recorder's dataset (console PC)")
    p.add_argument("--video", type=Path, required=True, help="the record-video dataset (vision PC)")
    p.add_argument("--out", type=Path, default=None, help="default: <recording>_merged")
    p.add_argument("--max-skew-s", type=float, default=0.06)
    args = p.parse_args(argv)
    out = (args.out or args.recording.with_name(args.recording.name + "_merged")).resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists")
    report = merge(args.recording.resolve(), args.video.resolve(), out, args.max_skew_s)
    print(f"merged {report['episodes']} episodes, {report['rows']} rows -> {out}")
    print(f"clock offset per episode (ms): {report['offsets_ms']}")
    print(f"frames over {args.max_skew_s * 1000:.0f} ms: {report['unhealthy']}")
    print(f"next: macq check-data {out}")


if __name__ == "__main__":
    main()
