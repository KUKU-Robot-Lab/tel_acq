"""시뮬레이터 정책 평가 루프 (참조 구현). 시뮬 담당자는 SimEnv 만 구현하면 된다.

계약은 SIM_INTERFACE.md 에 있다. 요약:
  reset(seed)  -> obs
  step(action) -> obs, done, info   (info["success"]: bool)
  obs = {"observation.state": float32 (26,), "observation.images.<cam>": uint8 (H, W, 3), ...}
  action = float32 (26,)  — 데이터셋 action 과 같은 순서·단위 (schema.yaml)

사용
  python sim_rollout.py --ckpt .../pretrained_model --env my_pkg.my_module:MyShakerEnv --episodes 20
  python sim_rollout.py --ckpt ... --env replay --root DS --episode 3   # 시뮬 없이 루프만 점검
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from offline_eval import load_policy


class SimEnv(Protocol):
    fps: float
    max_steps: int

    def reset(self, seed: int) -> dict: ...

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]: ...


def obs_to_tensors(obs: dict) -> dict:
    """LeRobotDataset 과 같은 규약으로 변환: 이미지 uint8 HWC → float32 CHW [0,1]."""
    out = {}
    for k, v in obs.items():
        v = np.asarray(v)
        if k.startswith("observation.images."):
            t = torch.from_numpy(v).float()
            if t.max() > 1.0:
                t = t / 255.0
            out[k] = t.permute(2, 0, 1).contiguous()
        elif k.startswith("observation."):
            out[k] = torch.from_numpy(v.astype(np.float32))
    return out


class ReplayEnv:
    """녹화 에피소드의 관측을 그대로 흘려보내는 가짜 환경 (action 무시). 루프·형식 점검용."""

    def __init__(self, root: str, episode: int):
        from lerobot_io import load_dataset

        ds = load_dataset(root, [episode])
        self.ep = ds.episodes[episode]
        self.fps = ds.fps
        self.max_steps = self.ep.length
        self.t = 0

    def _obs(self):
        return {"observation.state": self.ep.vectors["observation.state"][self.t].astype(np.float32)}

    def reset(self, seed: int):
        self.t = 0
        return self._obs()

    def step(self, action):
        self.t += 1
        done = self.t >= self.max_steps - 1
        return self._obs(), done, {"success": False}


def make_env(spec: str, args) -> SimEnv:
    if spec == "replay":
        return ReplayEnv(args.root, args.episode)
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--env", required=True, help="'replay' 또는 'pkg.module:Class'")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--root", default=None)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="sim_eval.json")
    args = ap.parse_args()

    policy, pre, post, ptype = load_policy(Path(args.ckpt), args.device)
    env = make_env(args.env, args)
    results = []
    for k in range(args.episodes):
        seed = args.seed0 + k
        obs = env.reset(seed)
        policy.reset()
        success, steps, t0 = False, 0, time.time()
        with torch.no_grad():
            for steps in range(1, env.max_steps + 1):
                o = obs_to_tensors(obs)
                batch = pre(o) if pre is not None else {kk: v.unsqueeze(0).to(args.device) for kk, v in o.items()}
                a = policy.select_action(batch)
                if post is not None:
                    a = post(a)
                obs, done, info = env.step(a.squeeze(0).float().cpu().numpy())
                success = success or bool(info.get("success", False))
                if done:
                    break
        results.append({"seed": seed, "success": success, "steps": steps, "wall_s": round(time.time() - t0, 2)})
        print(f"ep{k:3d} seed={seed} success={success} steps={steps}")

    sr = float(np.mean([r["success"] for r in results]))
    Path(args.out).write_text(json.dumps({"policy": ptype, "ckpt": args.ckpt, "env": args.env,
                                          "success_rate": sr, "episodes": results}, indent=1), encoding="utf-8")
    print(f"성공률 {sr*100:.1f}% ({sum(r['success'] for r in results)}/{len(results)}) → {args.out}")


if __name__ == "__main__":
    main()
