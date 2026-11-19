"""목(head) 열 없이 녹화된 변환본에 목 열을 채워 다른 녹화와 스키마를 맞춘다(합치기용).

목 값은 0, 목 상태는 STATUS_MISSING(-1, motion_acq sidecar.py)로 채운다. 목은 policy action/state(26차원)에
들어가지 않으므로 학습 입력은 바뀌지 않는다. 원본 녹화(outputs/)는 건드리지 않는다.

  python fill_missing_head.py --root ~/rl_ws/il_data/<녹화> --like ~/rl_ws/il_data/<목 있는 녹화>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets.compute_stats import get_feature_stats

HEAD_KEYS = ("action.head", "observation.head.state", "observation.head.hmd_rel", "observation.head.status")
STATUS_MISSING = -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--like", required=True, type=Path, help="목 열 정의(dtype·shape·names)를 가져올 변환본")
    args = ap.parse_args()
    root, like = args.root.expanduser(), args.like.expanduser()

    info_p = root / "meta" / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    ref = json.loads((like / "meta" / "info.json").read_text(encoding="utf-8"))["features"]
    todo = [k for k in HEAD_KEYS if k not in info["features"]]
    if not todo:
        raise SystemExit("목 열이 이미 다 있음")
    missing_ref = [k for k in todo if k not in ref]
    if missing_ref:
        raise SystemExit(f"--like 에도 없는 키: {missing_ref}")

    data_files = sorted((root / "data").rglob("*.parquet"))
    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not data_files or not ep_files:
        raise SystemExit("data·episodes parquet 없음")

    per_ep: dict[str, dict[int, np.ndarray]] = {k: {} for k in todo}
    all_vals: dict[str, list[np.ndarray]] = {k: [] for k in todo}
    for f in data_files:
        df = pd.read_parquet(f)
        n = len(df)
        for k in todo:
            ft = ref[k]
            fill = STATUS_MISSING if k.endswith(".status") else 0
            x = np.full((n, ft["shape"][0]), fill, dtype=np.dtype(ft["dtype"]))
            df[k] = x[:, 0] if ft["shape"] == [1] else list(x)  # shape [1] is a scalar column (like the recorder)
            all_vals[k].append(x)
            for ep, idx in df.groupby("episode_index").indices.items():
                per_ep[k][int(ep)] = np.concatenate([per_ep[k][int(ep)], x[idx]]) if int(ep) in per_ep[k] else x[idx]
        df.to_parquet(f, index=False)

    for k in todo:
        info["features"][k] = ref[k]
    info_p.write_text(json.dumps(info, indent=4, ensure_ascii=False), encoding="utf-8")

    st_p = root / "meta" / "stats.json"
    stats = json.loads(st_p.read_text(encoding="utf-8"))
    for k in todo:
        arr = np.concatenate(all_vals[k]).astype(np.float64)
        stats[k] = {s: np.asarray(v).tolist() for s, v in get_feature_stats(arr, axis=0, keepdims=False).items()}
    st_p.write_text(json.dumps(stats, indent=4), encoding="utf-8")

    for f in ep_files:
        em = pd.read_parquet(f)
        for k in todo:
            rows = [get_feature_stats(per_ep[k][int(e)].astype(np.float64), axis=0, keepdims=False)
                    for e in em["episode_index"]]
            for s in rows[0]:
                em[f"stats/{k}/{s}"] = [np.asarray(r[s]) for r in rows]
        em.to_parquet(f, index=False)
    print(f"채움: {todo} ({sum(len(v) for v in all_vals[todo[0]])} 프레임)")


if __name__ == "__main__":
    main()
