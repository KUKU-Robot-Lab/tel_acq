#!/usr/bin/env python3
"""act_tilt dataset: the pour segments (tilt_segments.py) as a LeRobot v3 dataset with only
observation.images.head (ego camera), observation.state (14 arm joints) and action (14 arm joints).
Run with the lerobot venv (11.19 user: ego camera + arms only, both arms move):

    ~/lerobot_il/.venv/bin/python il/build_tilt_dataset.py --segments il/_work/tilt_segments.json \
        --dst ~/rl_ws/il_data/tilt_35seg_1119
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30
CAM = "observation.images.head"
TASK = "pour from the right cup into the left cup"
CHUNK = 150  # frames decoded at once


def arm_names(src: Path) -> list[str]:
    return json.loads((src / "meta/info.json").read_text())["features"]["observation.state"]["names"]


def head_video(src: Path, ep: pd.Series) -> tuple[Path, float]:
    c, f = int(ep[f"videos/{CAM}/chunk_index"]), int(ep[f"videos/{CAM}/file_index"])
    return src / f"videos/{CAM}/chunk-{c:03d}/file-{f:03d}.mp4", float(ep[f"videos/{CAM}/from_timestamp"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tolerance-s", type=float, default=0.02)
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.video_utils import decode_video_frames

    segs = json.loads(Path(args.segments).read_text())
    names = arm_names(Path(segs[0]["source"]))
    feats = {CAM: {"dtype": "video", "shape": (480, 848, 3), "names": ["height", "width", "channel"]},
             "observation.state": {"dtype": "float32", "shape": (14,), "names": names},
             "action": {"dtype": "float32", "shape": (14,), "names": names}}
    dst = Path(args.dst).expanduser()
    ds = LeRobotDataset.create(repo_id=f"local/{dst.name}", fps=FPS, features=feats, root=dst,
                               robot_type="openarm_rh56f1", vcodec="h264")
    log = []
    for seg in segs:
        src = Path(seg["source"])
        if arm_names(src) != names:
            raise SystemExit(f"{src}: arm joint names differ")
        df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(src / "data/*/*.parquet"))))
        df = df.sort_values("index").reset_index(drop=True)
        ep = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(src / "meta/episodes/*/*.parquet")))).iloc[0]
        video, t0 = head_video(src, ep)
        part = df.iloc[seg["start"]:seg["end"]]
        q = np.stack(part["observation.state"].values).astype(np.float32)
        a = np.stack(part["action"].values).astype(np.float32)
        ts = (part["frame_index"].to_numpy() / FPS + t0).tolist()
        healthy = part["observation.camera.head.healthy"].to_numpy() if "observation.camera.head.healthy" in part else None
        for i in range(0, len(ts), CHUNK):
            frames = decode_video_frames(video, ts[i:i + CHUNK], args.tolerance_s)  # (n, 3, H, W) float 0..1
            for j, img in enumerate(frames):
                ds.add_frame({CAM: (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8),
                              "observation.state": q[i + j], "action": a[i + j], "task": TASK})
        ds.save_episode()
        bad = int((healthy == 0).sum()) if healthy is not None else -1
        log.append({**seg, "frames": len(ts), "head_unhealthy_frames": bad})
        print(f"{seg['name']:22s} {len(ts):5d} frames  head unhealthy {bad}", flush=True)
    ds.finalize()
    (dst / "meta" / "tilt_segments.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"{len(log)} episodes, {sum(s['frames'] for s in log)} frames -> {dst}")


if __name__ == "__main__":
    main()
