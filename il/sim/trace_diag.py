#!/usr/bin/env python3
"""Read act_tilt_sim_eval --trace npz files: where the beads go, mouth vs mouth at peak tilt, cup slip in the hand.

    python il/sim/trace_diag.py <run_dir>/*_trace.npz
Distances in mm, env-local frame (x forward, y left, z up).
"""
import sys

import numpy as np


def tilt_deg(z: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(z[..., 2], -1, 1)))


def main() -> None:
    for f in sys.argv[1:]:
        d = np.load(f)
        n0 = int(d["n_pre"])
        tz = tilt_deg(d["src_z"])                                     # (T,N)
        T, N = tz.shape
        pk = tz[n0:].argmax(0) + n0                                   # peak tilt step per env
        ar = np.arange(N)
        dm = (d["src_mouth"] - d["rcv_mouth"])[pk, ar] * 1e3           # source mouth - receiver mouth at peak
        pour = tz > 90                                                 # steps with the source past horizontal
        dxy = np.linalg.norm((d["src_mouth"] - d["rcv_mouth"])[..., :2], axis=-1) * 1e3
        dxy_pour = np.array([dxy[pour[:, i], i].mean() if pour[:, i].any() else np.nan for i in range(N)])
        # cup in palm: translation drift from the settled pose to the end, and settled vs bank
        tin = d["tin_r"][..., :3, 3] * 1e3
        slip = np.linalg.norm(tin[-1] - tin[n0], axis=-1)
        vs_bank = np.linalg.norm(tin[n0] - d["tin_bank_r"][n0, :, :3, 3] * 1e3, axis=-1)
        ax = np.degrees(np.arccos(np.clip((d["tin_r"][-1, :, :3, 2] * d["tin_r"][n0, :, :3, 2]).sum(-1), -1, 1)))
        lost = d["lost"][0]
        b = d["bead_in_rcv_frame"][0] * 1e3                            # (N,K,3) final beads in the receiver frame
        lb = b[lost]
        n_in = d["n_in"][-1]
        print(f"== {f.split('/')[-1]}  envs {N}  rcv {n_in.mean():.2f}/20  src {d['n_src'][-1].mean():.2f}  lost {d['n_lost'][-1].mean():.2f}")
        print(f"  peak tilt {tz[pk, ar].mean():.0f} deg at t={((pk - n0) / 30).mean():.1f} s · src-rcv mouth at peak (x,y,z) mean "
              f"{np.round(dm.mean(0), 0).tolist()} sd {np.round(dm.std(0), 0).tolist()} · |dxy| while tilted>90: {np.nanmean(dxy_pour):.0f} mm")
        print(f"  source cup in palm: settled vs bank T_in {vs_bank.mean():.0f} mm (max {vs_bank.max():.0f}) · slip settle->end "
              f"{slip.mean():.0f} mm (max {slip.max():.0f}) · axis turn {ax.mean():.0f} deg (max {ax.max():.0f})")
        if len(lb):
            r = np.linalg.norm(lb[:, :2], axis=-1)
            print(f"  lost beads ({len(lb)}) in receiver frame: mean x,y {np.round(lb[:, :2].mean(0), 0).tolist()} · "
                  f"radius median {np.median(r):.0f} mm · z median {np.median(lb[:, 2]):.0f} mm")
        e = np.abs(d["q"][n0] - d["q_cmd"][n0])                        # start pose miss per joint (deg)
        bad = np.where(np.degrees(e.max(0)) > 3)[0]
        names = [f"l{j + 1}" for j in range(7)] + [f"r{j + 1}" for j in range(7)]
        print("  start miss >3 deg: " + ", ".join(f"{names[j]} {np.degrees(e[:, j].max()):.0f}" for j in bad))


if __name__ == "__main__":
    main()
