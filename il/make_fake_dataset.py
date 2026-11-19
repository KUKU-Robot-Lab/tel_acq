"""실데이터 없이 검사·분할·합치기 스크립트를 시험하기 위한 가짜 LeRobot 데이터셋 (parquet 만, 영상 없음).

state[t] = action[t-LAG] + 잡음 으로 만든다. 단위는 motion_acq 와 같이 팔·손 모두 rad.
--bug 로 흔한 수집 버그를 심어 check_dataset 이 잡는지 본다.
  --bug swap   : state 에서 두 관절 순서를 바꿈 (관절 순서 버그)
  --bug drop   : 일부 프레임 타임스탬프 건너뜀 (프레임 드랍)
  --bug dead   : 오른손 index 채널을 상수로 (죽은 채널)
--raw : motion_acq 원본처럼 팔/손/목을 다른 키로 저장 (merge_policy_features.py 시험용)

사용: python make_fake_dataset.py --out /tmp/fake_ds --episodes 12 [--bug swap] [--raw]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
SIDES = ("left", "right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--bug", choices=["none", "swap", "drop", "dead"], default="none")
    ap.add_argument("--lag", type=int, default=3)
    ap.add_argument("--raw", action="store_true", help="motion_acq 원본 키 구조로 저장")
    args = ap.parse_args()

    sc = yaml.safe_load((HERE / "schema.yaml").read_text(encoding="utf-8"))
    names = sc["vectors"]["action"]["names"]
    fps = sc["dataset"]["fps"] if isinstance(sc["dataset"]["fps"], (int, float)) else 30
    D = len(names)
    is_arm = np.array([n.startswith("openarm") for n in names])
    arm_idx = np.where(is_arm)[0]
    hand_idx = {s: [i for i, n in enumerate(names) if n.startswith(s[0] + "_hj_")] for s in SIDES}
    rng = np.random.default_rng(0)
    out = Path(args.out)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)

    pilots = ["youngseok", "beomsu", "donggyu"]
    side, total = {}, 0
    for ep in range(args.episodes):
        T = int(rng.integers(fps * 8, fps * 15))
        t = np.arange(T) / fps
        A = np.zeros((T, D))
        for j in range(D):
            ph, fr = rng.uniform(0, 6.28), rng.uniform(0.05, 0.3)
            if is_arm[j]:
                A[:, j] = 0.6 * np.sin(2 * np.pi * fr * t + ph)
            else:  # 손 rad, 대략 0.1..1.5
                A[:, j] = 0.8 + 0.7 * np.sin(2 * np.pi * fr * t + ph)
        S = np.vstack([np.repeat(A[:1], args.lag, 0), A[:-args.lag]])
        S += rng.normal(0, 0.002, S.shape)
        if args.bug == "swap":
            S[:, [2, 3]] = S[:, [3, 2]]
        if args.bug == "dead":
            j = names.index("r_hj_index_1")
            A[:, j] = S[:, j] = 0.5
        if args.bug == "drop" and ep % 3 == 0:
            t = t.copy()
            t[T // 2:] += 5 / fps
        cols = {}
        if args.raw:
            cols["action"] = list(A[:, arm_idx].astype(np.float32))
            cols["observation.state"] = list(S[:, arm_idx].astype(np.float32))
            for s in SIDES:
                cols[f"action.hand.{s}"] = list(A[:, hand_idx[s]].astype(np.float32))
                cols[f"observation.hand.{s}.state"] = list(S[:, hand_idx[s]].astype(np.float32))
                cols[f"observation.hand.{s}.status"] = list(np.ones((T, 1), np.int64))
            hd = np.stack([0.2 * np.sin(t), 0.1 * np.cos(t)], 1).astype(np.float32)
            cols["action.head"] = list(hd)
            cols["observation.head.state"] = list(hd)
        else:
            cols["action"] = list(A.astype(np.float32))
            cols["observation.state"] = list(S.astype(np.float32))
        df = pd.DataFrame({**cols,
                           "timestamp": t.astype(np.float32),
                           "frame_index": np.arange(T),
                           "episode_index": ep,
                           "index": total + np.arange(T),
                           "task_index": 0})
        df.to_parquet(out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        side[str(ep)] = {"pilot": pilots[ep % 3], "success": bool(rng.random() > 0.2)}
        total += T

    def vec(ns):
        return {"dtype": "float32", "shape": [len(ns)], "names": list(ns)}

    if args.raw:
        arm_names = [names[i] for i in arm_idx]
        feats = {"action": vec(arm_names), "observation.state": vec(arm_names)}
        for s in SIDES:
            hn = [names[i] for i in hand_idx[s]]
            feats[f"action.hand.{s}"] = vec(hn)
            feats[f"observation.hand.{s}.state"] = vec(hn)
            feats[f"observation.hand.{s}.status"] = {"dtype": "int64", "shape": [1], "names": None}
        feats["action.head"] = feats["observation.head.state"] = vec(["pan", "tilt"])
    else:
        feats = {"action": vec(names), "observation.state": vec(names)}
    info = {
        "codebase_version": "v2.1", "robot_type": "fake_openarm_rh56f1", "fps": fps,
        "total_episodes": args.episodes, "total_frames": total,
        "features": {**feats,
                     "timestamp": {"dtype": "float32", "shape": [1]},
                     "frame_index": {"dtype": "int64", "shape": [1]},
                     "episode_index": {"dtype": "int64", "shape": [1]},
                     "index": {"dtype": "int64", "shape": [1]},
                     "task_index": {"dtype": "int64", "shape": [1]}},
    }
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (out / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "pour from one cup into the other"}) + "\n")
    (out / "meta" / "pilots.json").write_text(json.dumps(side, indent=1), encoding="utf-8")
    print(f"가짜 데이터셋: {out} ({args.episodes} ep, {total} frames, bug={args.bug}, raw={args.raw})")


if __name__ == "__main__":
    main()
