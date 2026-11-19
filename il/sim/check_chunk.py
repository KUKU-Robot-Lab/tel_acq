#!/usr/bin/env python3
"""Self-check (lerobot venv): the batched chunk path of act_tilt_server equals select_action's queue.

    ~/rl_ws/venvs/lerobot_il/bin/python il/sim/check_chunk.py --ckpt <.../pretrained_model> --dataset <root> --episode 8
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from act_tilt_server import Episodes, act, chunk  # noqa: E402
from offline_eval import load_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--episode", type=int, default=8)
a = ap.parse_args()
policy, pre, post, _ = load_policy(Path(a.ckpt), "cuda")
eps = Episodes(a.dataset)
st = np.frombuffer(eps.data(a.episode)["state"], dtype=np.float32).reshape(-1, 14)[0]
img = (eps.frame(a.episode, 0).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)   # what a client would send
B, n = 3, int(policy.config.n_action_steps)
c = np.frombuffer(chunk(policy, pre, post, {"states": np.tile(st, (B, 1)).tobytes(), "images": [img.tobytes()] * B}, None)["chunk"],
                  dtype=np.float32).reshape(B, n, 14)
c_rec = np.frombuffer(chunk(policy, pre, post, {"states": st[None].tobytes(), "episode": a.episode, "frame": 0}, eps.frame)["chunk"],
                      dtype=np.float32).reshape(1, n, 14)
seq = np.array([act(policy, pre, post, {"image": img.tobytes(), "state": st.tolist(), "reset": k == 0}) for k in range(3)])
err = np.abs(c[0, :3] - seq).max()
print(f"chunk {c.shape} vs select_action x3: max |diff| {err:.2e} · env spread {np.abs(c - c[:1]).max():.2e} · "
      f"recorded-frame path vs uint8 path {np.abs(c_rec[0] - c[0]).max():.2e} rad · a0 {np.round(c[0, 0], 3).tolist()}")
assert err < 1e-4 and np.abs(c - c[:1]).max() < 1e-4, "chunk path differs from select_action"
assert np.abs(c_rec[0] - c[0]).max() < 0.05, "recorded-frame path far from the uint8 image path"
print("OK")
