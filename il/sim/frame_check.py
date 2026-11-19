#!/usr/bin/env python3
"""Start-pose framing check: cup tilt, mouths and palms at the end of move+settle, projected into the head camera.

    python il/sim/frame_check.py --trace <run>/<name>_trace.npz [--real 33:120 --real 28:100]   (lerobot venv for --real)
Sim pixels use the static head camera (K, T_base_cam of --cam_pose); real pixels are color-mask centroids
(orange receiver, blue/pink source: the top 15 % of the mask ~ the mouth).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from head_geom import head_fk, head_mount  # noqa: E402


def project(p: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    c = (np.linalg.inv(T) @ np.c_[p, np.ones(len(p))].T).T[:, :3]          # base -> camera (opencv optical)
    uv = (K @ c.T).T
    return uv[:, :2] / uv[:, 2:3]


def real_pixels(ep: int, k: int, root: str) -> dict:
    sys.path.insert(0, str(HERE.parent))
    from act_tilt_server import Episodes
    a = (Episodes(root).frame(ep, k).permute(1, 2, 0).numpy() * 255).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    masks = {"rcv(orange)": (r > 150) & (g < 100) & (b < 70),
             "src(blue/pink)": ((b > 120) & (b > r + 60) & (b > g + 20)) | ((r > 150) & (b > 100) & (g < 110) & (r > g + 60))}
    out = {}
    for n, m in masks.items():
        ys, xs = np.nonzero(m)
        if len(ys) < 200:
            out[n] = None
            continue
        top = ys <= np.percentile(ys, 15)                                   # mouth ~ the top of the cup in the image
        out[n] = {"centroid": [int(xs.mean()), int(ys.mean())], "top": [int(xs[top].mean()), int(ys[top].mean())], "px": int(m.sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", default=[])
    ap.add_argument("--real", action="append", default=[], help="ep:frame")
    ap.add_argument("--dataset", default=str(Path.home() / "rl_ws/il_data/tilt_35seg_1119"))
    ap.add_argument("--headcam", default=str(HERE / "headcam_median_tilt58.json"))
    ap.add_argument("--cam_pose", default="static_dpan-2_dtilt-14")
    ap.add_argument("--head", default="", help="pan,tilt encoder deg: camera on the head link at this neck pose instead of the static pose")
    a = ap.parse_args()
    hc = json.loads(Path(a.headcam).read_text())
    K, T = np.array(hc["K"]).reshape(3, 3), np.array(hc["poses"][a.cam_pose]["T_base_cam"])
    if a.head:
        pan, tilt = (float(x) for x in a.head.split(","))
        T = head_fk(pan, tilt) @ head_mount(a.headcam, a.cam_pose)[0]
        print(f"camera at neck enc pan {pan} tilt {tilt} deg")
    for f in a.trace:
        d = np.load(f)
        n0 = int(d["n_pre"]) - 1                                             # last settle step
        tilt = {k: np.degrees(np.arccos(np.clip(d[f"{k}_z"][n0, :, 2], -1, 1))) for k in ("src", "rcv")}
        print(f"== {Path(f).name} (step {n0}, {d['src_z'].shape[1]} envs)")
        print(f"  axis tilt from vertical deg: src mean {tilt['src'].mean():.0f} [{tilt['src'].min():.0f}, {tilt['src'].max():.0f}] · "
              f"rcv mean {tilt['rcv'].mean():.0f} [{tilt['rcv'].min():.0f}, {tilt['rcv'].max():.0f}]")
        for k in ("src_mouth", "rcv_mouth", "palm_r", "palm_l"):
            p = d[k][n0]
            uv = project(p, K, T)
            print(f"  {k:9s} xyz mm mean {np.round(p.mean(0) * 1e3).astype(int).tolist()} · px mean {np.round(uv.mean(0)).astype(int).tolist()} "
                  f"sd {np.round(uv.std(0)).astype(int).tolist()}")
        print("  per env (bank row, src tilt, rcv tilt): " + ", ".join(
            f"{int(r)}:{s:.0f}/{t:.0f}" for r, s, t in zip(d["bank_row"], tilt["src"], tilt["rcv"])))
    for e in a.real:
        ep, k = (int(x) for x in e.split(":"))
        print(f"== real ep{ep} frame {k}: {real_pixels(ep, k, a.dataset)}")


if __name__ == "__main__":
    main()
