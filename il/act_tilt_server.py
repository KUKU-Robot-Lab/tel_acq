#!/usr/bin/env python3
"""ACT tilt inference server for the real-robot bridge (act_tilt_bridge.py starts it; lerobot venv).

Loads the checkpoint the way offline_eval/sim_rollout do, then answers one client on 127.0.0.1:
request {"image": bytes (480x848x3 RGB uint8), "state": [14 floats], "reset": bool (optional)}
-> reply [14 floats] or {"error": str}. Plain python types only: the client runs another numpy.
The authkey comes from the env var ACT_TILT_AUTHKEY (hex), so it does not show in ps.

    ACT_TILT_AUTHKEY=$(openssl rand -hex 16) ~/lerobot_il/.venv/bin/python il/act_tilt_server.py \
        --ckpt <run>/checkpoints/050000/pretrained_model --port 6011
"""
from __future__ import annotations

import argparse
import hashlib
import os
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

from offline_eval import load_policy
from sim_rollout import obs_to_tensors

H, W, N = 480, 848, 14
ACCEPT_TIMEOUT_S = 60.0


def watchdog(ppid: int, connected: threading.Event, t_ready: float) -> None:
    """Exit (freeing the GPU) when the bridge is gone or never connects."""
    while True:
        if os.getppid() != ppid:
            print("[act_server] parent gone, exiting", flush=True)
            os._exit(1)
        if not connected.is_set() and time.monotonic() - t_ready > ACCEPT_TIMEOUT_S:
            print(f"[act_server] no client in {ACCEPT_TIMEOUT_S:g} s, exiting", flush=True)
            os._exit(1)
        time.sleep(1.0)


def info(policy, ptype: str, ckpt: Path) -> dict:
    h = hashlib.md5()
    with open(ckpt / "model.safetensors", "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    feats = {k: [int(x) for x in v.shape] for k, v in policy.config.input_features.items()}
    return {"policy": ptype, "ckpt": str(ckpt), "md5": h.hexdigest(), "input_features": feats,
            "state_dim": feats.get("observation.state", [0])[0],
            "action_dim": int(policy.config.output_features["action"].shape[0])}


def act(policy, pre, post, req: dict) -> list[float]:
    img = np.frombuffer(bytearray(req["image"]), dtype=np.uint8)  # writable copy: torch.from_numpy warns on read-only
    state = np.asarray(req["state"], dtype=np.float32)
    if img.size != H * W * 3 or state.shape != (N,) or not np.isfinite(state).all():
        raise ValueError(f"bad request: image {img.size} bytes, state {state.shape}")
    if req.get("reset"):
        policy.reset()
    o = obs_to_tensors({"observation.images.head": img.reshape(H, W, 3), "observation.state": state})
    with torch.no_grad():
        a = post(policy.select_action(pre(o)))
    out = a.squeeze(0).float().cpu().numpy()
    if out.shape != (N,):
        raise ValueError(f"policy returned shape {out.shape}")
    return [float(x) for x in out]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help=".../checkpoints/<step>/pretrained_model")
    ap.add_argument("--port", type=int, default=6011)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    key = bytes.fromhex(os.environ["ACT_TILT_AUTHKEY"])
    ppid = os.getppid()

    t0 = time.monotonic()
    policy, pre, post, ptype = load_policy(Path(args.ckpt), args.device)
    if pre is None or post is None:
        raise SystemExit("needs lerobot >= 0.4 pre/post processors")
    print(f"[act_server] {ptype} loaded in {time.monotonic() - t0:.1f} s from {args.ckpt}", flush=True)

    hello = info(policy, ptype, Path(args.ckpt))
    lat, connected = [], threading.Event()
    with Listener(("127.0.0.1", args.port), authkey=key) as ln:
        print(f"[act_server] ready on 127.0.0.1:{args.port}", flush=True)
        threading.Thread(target=watchdog, args=(ppid, connected, time.monotonic()), daemon=True).start()
        try:
            with ln.accept() as conn:
                connected.set()
                conn.send(hello)
                while True:
                    try:
                        req = conn.recv()
                    except EOFError:
                        break
                    t = time.perf_counter()
                    try:
                        rep = act(policy, pre, post, req)
                    except Exception as e:  # the bridge aborts on any error reply
                        rep = {"error": f"{type(e).__name__}: {e}"}
                    lat.append((time.perf_counter() - t) * 1000)
                    conn.send(rep)
        except KeyboardInterrupt:
            pass
        finally:
            if lat:
                a = np.array(lat)
                print(f"[act_server] {len(a)} calls  ms mean {a.mean():.1f} p50 {np.percentile(a, 50):.1f} "
                      f"p95 {np.percentile(a, 95):.1f} max {a.max():.1f}", flush=True)


if __name__ == "__main__":
    main()
