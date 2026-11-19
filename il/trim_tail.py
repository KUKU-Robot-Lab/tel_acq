"""녹화별 변환본(에피소드 1개)의 끝 N 프레임을 잘라 낸다. 원본 녹화(outputs/)는 건드리지 않는다.

영상은 다시 인코딩하지 않는다: meta/episodes 의 videos/*/to_timestamp 를 당겨 잘린 꼬리를 읽지 않게 한다.
숫자 특징의 통계(에피소드·전체)는 남은 프레임으로 다시 계산하고, 영상 통계는 그대로 둔다(꼬리 몇 초라 차이 미미).

  python trim_tail.py --root ~/rl_ws/il_data/<녹화> --seconds 2.2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import get_feature_stats


def numeric_stats(df: pd.DataFrame, features: dict) -> dict[str, dict]:
    out = {}
    for key, ft in features.items():
        if ft["dtype"] in ("image", "video", "string") or key not in df.columns:
            continue
        arr = np.stack([np.asarray(v) for v in df[key].to_numpy()]).astype(np.float64)
        out[key] = get_feature_stats(arr, axis=0, keepdims=arr.ndim == 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--frames", type=int)
    g.add_argument("--seconds", type=float)
    args = ap.parse_args()

    root = args.root.expanduser()
    info_p = root / "meta" / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    if info["total_episodes"] != 1:
        raise SystemExit(f"에피소드 1개짜리 녹화별 변환본만 받는다 (지금 {info['total_episodes']}개)")
    fps = info["fps"]
    cut = args.frames if args.frames is not None else round(args.seconds * fps)

    data_files = sorted((root / "data").rglob("*.parquet"))
    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if len(data_files) != 1 or len(ep_files) != 1:
        raise SystemExit(f"data·episodes parquet 가 하나씩이어야 한다: {len(data_files)}, {len(ep_files)}")

    df = pd.read_parquet(data_files[0])
    n = len(df)
    if not 0 < cut < n:
        raise SystemExit(f"자를 프레임 {cut} 이 범위 밖 (전체 {n})")
    keep = n - cut
    df = df.iloc[:keep].reset_index(drop=True)
    stats = numeric_stats(df, info["features"])

    em = pd.read_parquet(ep_files[0])
    em.loc[0, "length"] = keep
    em.loc[0, "dataset_to_index"] = int(em.loc[0, "dataset_from_index"]) + keep
    for c in [c for c in em.columns if c.startswith("videos/") and c.endswith("/to_timestamp")]:
        from_c = c.replace("/to_timestamp", "/from_timestamp")
        em.loc[0, c] = float(em.loc[0, from_c]) + keep / fps
    for key, st in stats.items():
        for name, val in st.items():
            col = f"stats/{key}/{name}"
            if col in em.columns:
                em[col] = [np.asarray(val)]  # .at 은 길이 1 배열을 0차원으로 풀어 parquet 저장이 깨진다

    st_p = root / "meta" / "stats.json"
    glob_stats = json.loads(st_p.read_text(encoding="utf-8"))
    for key, st in stats.items():
        glob_stats[key] = {k: np.asarray(v).tolist() for k, v in st.items()}
    info["total_frames"] = keep

    # 일부 파일만 바뀐 채 멈추지 않게, 쓰기 전에 둘 다 arrow 로 바꿔 본다
    df_t = pa.Table.from_pandas(df, preserve_index=False)
    em_t = pa.Table.from_pandas(em, preserve_index=False)
    pq.write_table(df_t, data_files[0])
    pq.write_table(em_t, ep_files[0])
    st_p.write_text(json.dumps(glob_stats, indent=4), encoding="utf-8")
    info_p.write_text(json.dumps(info, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"{root.name}: {n} → {keep} 프레임 (끝 {cut}f = {cut / fps:.2f}s 잘라 냄), 영상 끝 {keep / fps:.3f}s")


if __name__ == "__main__":
    main()
