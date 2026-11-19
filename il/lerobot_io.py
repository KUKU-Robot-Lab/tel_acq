"""LeRobot 데이터셋을 버전 무관하게 읽는 최소 리더 (numpy/pandas/pyarrow 만 필요).

LeRobot v2.1 (data/chunk-XXX/episode_XXXXXX.parquet) 과
v3.0 (data/chunk-XXX/file-XXX.parquet, 한 파일에 여러 에피소드) 를 모두 읽는다.
영상(observation.images.*)은 읽지 않는다 — 형식·수치 검사는 parquet 만으로 충분하다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Episode:
    index: int
    timestamp: np.ndarray            # (T,)
    vectors: dict[str, np.ndarray]   # key -> (T, D)
    task: str | None = None
    pilot: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.timestamp)


@dataclass
class Dataset:
    root: Path
    info: dict
    episodes: dict[int, Episode]

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    @property
    def features(self) -> dict:
        return self.info.get("features", {})

    def feature_names(self, key: str) -> list[str] | None:
        """info.json 의 names 필드. 버전마다 list 또는 {"motors": [...]} 형태."""
        names = self.features.get(key, {}).get("names")
        if isinstance(names, dict):
            vals = list(names.values())
            names = vals[0] if len(vals) == 1 else sum(vals, [])
        return names


def load_info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))


def load_sidecar(root: Path) -> dict[int, dict]:
    """meta/pilots.json → {episode_index: {"pilot":..., "success":..., ...}}.
    값이 문자열이면 파일럿 이름만 있는 것으로 본다."""
    p = root / "meta" / "pilots.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        out[int(k)] = {"pilot": v} if isinstance(v, str) else dict(v)
    return out


def _load_tasks(root: Path) -> dict[int, str]:
    meta = root / "meta"
    if (meta / "tasks.jsonl").exists():  # v2.x
        rows = [json.loads(l) for l in (meta / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        return {r["task_index"]: r["task"] for r in rows}
    if (meta / "tasks.parquet").exists():  # v3.0: index 가 task 문자열
        df = pd.read_parquet(meta / "tasks.parquet")
        if "task_index" in df.columns:
            return {int(i): str(t) for t, i in zip(df.index, df["task_index"])}
    return {}


def _vector_keys(info: dict) -> list[str]:
    keys = []
    for k, f in info.get("features", {}).items():
        if f.get("dtype") in ("video", "image", "string"):
            continue
        if k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            continue
        keys.append(k)
    return keys


def load_dataset(root: str | Path, episodes: list[int] | None = None) -> Dataset:
    root = Path(root)
    info = load_info(root)
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"parquet 없음: {root/'data'}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if episodes is not None:
        df = df[df["episode_index"].isin(episodes)]

    tasks = _load_tasks(root)
    side = load_sidecar(root)
    vkeys = [k for k in _vector_keys(info) if k in df.columns]

    eps: dict[int, Episode] = {}
    for ep_idx, g in df.groupby("episode_index", sort=True):
        g = g.sort_values("frame_index")
        vec = {k: np.stack(g[k].to_numpy()).astype(np.float64).reshape(len(g), -1) for k in vkeys}
        task = None
        if "task_index" in g.columns and tasks:
            task = tasks.get(int(g["task_index"].iloc[0]))
        m = side.get(int(ep_idx), {})
        eps[int(ep_idx)] = Episode(
            index=int(ep_idx),
            timestamp=g["timestamp"].to_numpy(np.float64),
            vectors=vec,
            task=task,
            pilot=m.get("pilot"),
            meta=m,
        )
    return Dataset(root=root, info=info, episodes=eps)


def load_schema(path: str | Path) -> dict:
    import yaml  # pyyaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def schema_names(schema: dict, which: str) -> list[str]:
    v = schema["vectors"][which]
    if "names" in v:
        return list(v["names"])
    return schema_names(schema, v["same_as"])
