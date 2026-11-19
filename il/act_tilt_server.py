#!/usr/bin/env python3
"""ACT tilt inference server for the real-robot bridge (act_tilt_bridge.py starts it; lerobot venv).

Loads the checkpoint the way offline_eval/sim_rollout do, then answers one client on 127.0.0.1:
request {"image": bytes (480x848x3 RGB uint8), "state": [N floats], "reset": bool (optional)}
-> reply [N floats] or {"error": str}. N = the checkpoint's state/action dim (14 arms, or 16 = arms + head_pan, head_tilt).
The hello carries the dataset's state/action names (train_config.json dataset.root, or --dataset; null if not readable).
Plain python types only: the client runs another numpy.
Batched sim eval (il/sim/act_tilt_sim_eval.py) instead asks for whole chunks, one per env, and keeps the queues itself:
  {"states": bytes (B,N f32), "images": [B bytes]} or {"states": ..., "episode": e, "frame": k} (recorded head frame k
  of dataset episode e for every env, needs --dataset) -> {"chunk": bytes (B, n_action_steps, N f32)}
  {"episode_data": e} -> {"state": bytes, "action": bytes, "T": int} (recorded (T,N) f32, needs --dataset)
The authkey comes from the env var ACT_TILT_AUTHKEY (hex), so it does not show in ps.

    ACT_TILT_AUTHKEY=$(openssl rand -hex 16) ~/lerobot_il/.venv/bin/python il/act_tilt_server.py \
        --ckpt <run>/checkpoints/050000/pretrained_model --port 6011
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

from offline_eval import load_policy
from sim_rollout import obs_to_tensors

H, W = 480, 848
N = 14  # state/action dim; main() sets it from the checkpoint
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


def feature_names(ckpt: Path, root: str) -> dict:
    """observation.state / action names from the training dataset meta; null when the dataset is not on this host."""
    try:
        root = root or json.loads((ckpt / "train_config.json").read_text())["dataset"]["root"]
        f = json.loads((Path(root) / "meta/info.json").read_text())["features"]
        return {"state_names": f["observation.state"]["names"], "action_names": f["action"]["names"]}
    except (OSError, KeyError, TypeError, ValueError) as e:
        return {"state_names": None, "action_names": None, "names_error": f"{type(e).__name__}: {e}"}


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


def chunk(policy, pre, post, req: dict, frame_of) -> dict:
    """One predict_action_chunk for B envs = what select_action queues when its queue is empty (n_action_steps of it)."""
    st = np.frombuffer(bytearray(req["states"]), dtype=np.float32).reshape(-1, N)
    B = len(st)
    if not np.isfinite(st).all():
        raise ValueError("non-finite state")
    if "images" in req:
        if len(req["images"]) != B:
            raise ValueError(f"{len(req['images'])} images for {B} states")
        im = np.stack([np.frombuffer(bytearray(b), dtype=np.uint8).reshape(H, W, 3) for b in req["images"]])
        img = torch.from_numpy(im).permute(0, 3, 1, 2).float() / 255.0     # LeRobotDataset convention: float CHW [0,1]
    else:
        img = frame_of(int(req["episode"]), int(req["frame"])).unsqueeze(0).expand(B, -1, -1, -1)
    with torch.no_grad():
        a = policy.predict_action_chunk(pre({"observation.images.head": img, "observation.state": torch.from_numpy(st)}))
        a = a[:, : policy.config.n_action_steps]
        T = a.shape[1]
        a = post(a.reshape(B * T, -1)).reshape(B, T, -1)
    if a.shape[-1] != N:
        raise ValueError(f"policy returned shape {tuple(a.shape)}")
    return {"chunk": a.float().cpu().numpy().astype(np.float32).tobytes()}


class Episodes:
    """Recorded episodes of --dataset: vectors from parquet, head frames decoded one at a time (lerobot)."""

    def __init__(self, root: str):
        self.root, self.ds = root, {}

    def data(self, ep: int) -> dict:
        from lerobot_io import load_dataset
        e = load_dataset(self.root, [ep]).episodes[ep]
        s, a = (e.vectors[k].astype(np.float32) for k in ("observation.state", "action"))
        if s.shape[1] != N or a.shape != s.shape:
            raise ValueError(f"episode {ep}: state {s.shape} action {a.shape}")
        return {"state": s.tobytes(), "action": a.tobytes(), "T": len(s)}

    def frame(self, ep: int, k: int) -> torch.Tensor:
        from offline_eval import LeRobotDataset
        if ep not in self.ds:
            self.ds[ep] = LeRobotDataset(f"local/{Path(self.root).name}", root=self.root, episodes=[ep], tolerance_s=0.01)
        it = self.ds[ep][k]
        if int(it["episode_index"]) != ep or int(it["frame_index"]) != k:
            raise ValueError(f"asked ep {ep} frame {k}, got ep {int(it['episode_index'])} frame {int(it['frame_index'])}")
        return it["observation.images.head"]


def serve(policy, pre, post, req: dict, eps: Episodes | None):
    if ("episode_data" in req or ("states" in req and "images" not in req)) and eps is None:
        raise ValueError("needs --dataset")
    if "episode_data" in req:
        return eps.data(int(req["episode_data"]))
    if "states" in req:
        return chunk(policy, pre, post, req, eps.frame if eps else None)
    return act(policy, pre, post, req)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help=".../checkpoints/<step>/pretrained_model")
    ap.add_argument("--port", type=int, default=6011)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dataset", default="", help="LeRobot root for episode requests (sim eval only)")
    ap.add_argument("--temporal-ensemble", type=float, default=0.0,
                    help="ACT temporal ensembling coeff (e.g. 0.01, negative favors newer chunks): re-predict every step and average the overlapping chunks; 0 = off")
    args = ap.parse_args()
    key = bytes.fromhex(os.environ["ACT_TILT_AUTHKEY"])
    ppid = os.getppid()

    t0 = time.monotonic()
    policy, pre, post, ptype = load_policy(Path(args.ckpt), args.device)
    if pre is None or post is None:
        raise SystemExit("needs lerobot >= 0.4 pre/post processors")
    print(f"[act_server] {ptype} loaded in {time.monotonic() - t0:.1f} s from {args.ckpt}", flush=True)
    if args.temporal_ensemble != 0:  # 11.20: chunk boundaries jump up to 10 deg/step; ensembling smooths them (ACT paper's inference)
        from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
        policy.config.temporal_ensemble_coeff, policy.config.n_action_steps = args.temporal_ensemble, 1
        policy.temporal_ensembler = ACTTemporalEnsembler(args.temporal_ensemble, policy.config.chunk_size)
        policy.reset()
        print(f"[act_server] temporal ensembling coeff {args.temporal_ensemble}", flush=True)

    global N
    hello = info(policy, ptype, Path(args.ckpt)) | feature_names(Path(args.ckpt), args.dataset)
    N = hello["action_dim"]
    hello["n_action_steps"] = int(policy.config.n_action_steps)
    eps = Episodes(args.dataset) if args.dataset else None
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
                        rep = serve(policy, pre, post, req, eps)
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
