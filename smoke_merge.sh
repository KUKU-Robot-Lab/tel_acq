#!/usr/bin/env bash
# Smoke test on the vision PC, no hardware: test-pattern quest-view -> record-video -> fake recorder dataset -> merge-video.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=$PWD/src MACQ_STATION=arm4090
PY=~/bumsu/motion_acq_vision/.venv/bin/python
W=$(mktemp -d /tmp/vsplit_smoke.XXXX)
$PY -m motion_acq.quest_view.server --test-pattern --no-pose-server --camera-on always --width 848 --height 480 > "$W/qv.log" 2>&1 &
QV=$!
sleep 4
$PY -m motion_acq.scripts.record_video --cameras head --output-dir "$W/vid" --chunk-s 3 > "$W/rv.log" 2>&1 &
RV=$!
until grep -q "recording head" "$W/rv.log"; do sleep 0.5; done
sleep 6
kill -INT $RV; wait $RV || true
kill -TERM $QV; wait $QV || true  # a background job inherits SIGINT ignored; quest-view has no handler
tail -3 "$W/rv.log"
$PY - "$W" <<'EOF'
import sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from motion_acq.dataset.raw import capture_timing_features, scalar_feature

w = Path(sys.argv[1])
vid = pq.read_table(w / "vid" / "data").to_pandas()
t = np.array([int(np.ravel(v)[0]) for v in vid["observation.camera.head.sample_time_ns"]])
print("video rows", len(vid), "episodes", vid["episode_index"].nunique(), "healthy", int((t > 0).sum()))
# a recorder dataset 5 s inside the video, offset 1 ms (console = vision + 1 ms)
feats = {"observation.state": {"dtype": "float32", "shape": (2,), "names": None},
         "observation.tracking.aligned_time_ns": scalar_feature("int64"),
         "observation.tracking.device_time_ns": scalar_feature("int64"), **capture_timing_features()}
feats = {k: {**v, "shape": tuple(v["shape"])} for k, v in feats.items()}
rec = LeRobotDataset.create(repo_id="local/rec", root=w / "rec", fps=30, robot_type="fake", features=feats, use_videos=False)
start = int(t[t > 0][0]) + 1_000_000_000
for ep in range(2):
    for i in range(45):
        tv = start + (ep * 60 + i) * 33_333_333  # vision clock
        rec.add_frame({"observation.state": np.zeros(2, np.float32),
                       "observation.tracking.aligned_time_ns": np.array([tv + 1_000_000], np.int64),
                       "observation.tracking.device_time_ns": np.array([tv], np.int64),
                       "observation.sync.target_time_ns": np.array([tv + 1_000_000], np.int64),
                       "observation.sync.record_time_ns": np.array([tv + 1_000_000], np.int64), "task": "smoke"})
    rec.save_episode()
rec.finalize()
EOF
$PY -m motion_acq.scripts.merge_video "$W/rec" --video "$W/vid" --out "$W/merged"
$PY - "$W" <<'EOF'
import sys
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/merged", root=Path(sys.argv[1]) / "merged")
item = ds[50]
print("merged frames", len(ds), "episodes", ds.num_episodes, "image", tuple(item["observation.images.head"].shape),
      "healthy", int(item["observation.camera.head.healthy"]))
EOF
echo "work dir: $W"
