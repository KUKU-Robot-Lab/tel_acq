#!/usr/bin/env python3
"""Copy an act_tilt dataset (build_tilt_dataset.py) and append the neck (head pan, tilt) to
observation.state and action: 14 arm joints -> 14 arm + 2 head (11.19 user: action = both arms + neck).

Videos are hard-linked, only the parquet and meta change. Head values come from the raw motion_acq
recording of each segment (observation.head.state / action.head, rad). A recording without head
columns gets zeros and is listed in meta/no_head_episodes.json (leave it out of the split).

    ~/lerobot_il/.venv/bin/python il/add_head_to_tilt_dataset.py \
        --src ~/rl_ws/il_data/tilt_35seg_1119 --dst ~/rl_ws/il_data/tilt_35seg_head_1119
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HEAD = ["head_pan", "head_tilt"]
QS = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def stats(x: np.ndarray) -> dict[str, np.ndarray]:
    out = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)])}
    out.update({k: np.quantile(x, q, axis=0) for k, q in QS.items()})
    return out


def head_rows(seg: dict) -> tuple[np.ndarray, np.ndarray] | None:
    raw = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(seg["source"] + "/data/*/*.parquet")))
    raw = raw.sort_values("index").reset_index(drop=True).iloc[seg["start"]:seg["end"]]
    if "observation.head.state" not in raw:
        return None
    return (fill_gaps(np.stack(raw["observation.head.state"].values).astype(np.float32), seg["name"]),
            fill_gaps(np.stack(raw["action.head"].values).astype(np.float32), seg["name"]))


def fill_gaps(x: np.ndarray, name: str = "") -> np.ndarray:
    """The recorder writes (0, 0) when no head sample was fresh (11.02: ~30 %); interpolate those rows
    (hold at the ends) so the policy never learns a 0-deg neck target."""
    bad = np.all(x == 0, axis=1)
    if not bad.any():
        return x
    if bad.all():
        raise SystemExit(f"{name}: head all zero")
    ok = np.flatnonzero(~bad)
    t = np.arange(len(x))
    out = np.stack([np.interp(t, ok, x[ok, j]) for j in range(x.shape[1])], 1).astype(np.float32)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0])))[::2]
    print(f"{name}: filled {int(bad.sum())} head rows, longest gap {int(runs.max())} frames")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    shutil.copytree(src, dst, copy_function=os.link, ignore=shutil.ignore_patterns("*.parquet", "*.json"))
    for f in src.rglob("*"):  # parquet/json are rewritten below, so real copies
        if f.suffix in (".parquet", ".json"):
            (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / f.relative_to(src))
    segs = json.loads((src / "meta/tilt_segments.json").read_text())

    data_files = sorted(dst.glob("data/*/*.parquet"))
    frames = pd.concat([pd.read_parquet(f).assign(_file=str(f)) for f in data_files]).sort_values("index")
    no_head, per_ep = [], {}
    new_s, new_a = [], []
    for ep, seg in enumerate(segs):
        part = frames[frames.episode_index == ep]
        h = head_rows(seg)
        if h is None:
            no_head.append(ep)
            h = (np.zeros((len(part), 2), np.float32), np.zeros((len(part), 2), np.float32))
        if len(h[0]) != len(part):
            raise SystemExit(f"ep{ep} {seg['name']}: {len(h[0])} head rows != {len(part)} frames")
        s = np.concatenate([np.stack(part["observation.state"].values), h[0]], 1)
        act = np.concatenate([np.stack(part["action"].values), h[1]], 1)
        new_s += list(s); new_a += list(act)
        per_ep[ep] = (s, act)
    frames["observation.state"] = new_s
    frames["action"] = new_a
    for f in data_files:
        part = frames[frames._file == str(f)].drop(columns="_file")
        part.to_parquet(f, index=False)

    info = json.loads((dst / "meta/info.json").read_text())
    for k in ("observation.state", "action"):
        info["features"][k]["shape"] = [16]
        info["features"][k]["names"] = info["features"][k]["names"] + HEAD
    (dst / "meta/info.json").write_text(json.dumps(info, indent=4))

    keep = [e for e in per_ep if e not in no_head]  # zeros would skew the head normalization
    gstats = json.loads((dst / "meta/stats.json").read_text())
    for i, k in enumerate(("observation.state", "action")):
        gstats[k] = {n: v.tolist() for n, v in stats(np.concatenate([per_ep[e][i] for e in keep])).items()}
    (dst / "meta/stats.json").write_text(json.dumps(gstats, indent=4))

    for f in sorted(dst.glob("meta/episodes/*/*.parquet")):
        ep_meta = pd.read_parquet(f)
        for i, k in enumerate(("observation.state", "action")):
            for n in stats(per_ep[0][i]):
                ep_meta[f"stats/{k}/{n}"] = [stats(per_ep[int(e)][i])[n] for e in ep_meta.episode_index]
        ep_meta.to_parquet(f, index=False)
    (dst / "meta/no_head_episodes.json").write_text(json.dumps(no_head))
    print(f"{len(segs)} episodes, state/action 16, no head: {no_head} -> {dst}")


if __name__ == "__main__":
    main()
