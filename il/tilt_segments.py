#!/usr/bin/env python3
"""Find the pour (tilt) segments in raw motion_acq recordings for act_tilt (11.19 user).

Each segment starts with both cups held upright just before the right hand tilts (the tilt_now
situation on the deploy side) and ends a moment after the right cup is upright again. The right
hand pours, the left hand receives (all 35 Nov recordings). Run with the motion_acq venv (yourdfpy):

    .venv/bin/python il/tilt_segments.py --out il/_work/tilt_segments.json
Then build the dataset with the lerobot venv: build_tilt_dataset.py.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30
STEP = 3  # FK at 10 Hz is enough to find the boundaries
DT = STEP / FPS
# Nov recordings; 200054 (camera off the table from 82.7 s) and 205713 (left hand frozen at 62 s, before
# its pour) are left out for the reasons in il-convert-only-train-elsewhere-1102.
SOURCES = ("20261102_191127 20261102_213056 20261103_154557 20261103_175616 20261103_175940 20261103_193319 "
           "20261103_193757 20261103_194315 20261103_194624 20261103_200613 20261103_201006 20261103_201410 "
           "20261103_201731 20261103_204824 20261103_205213 20261104_163825 20261104_164217 20261104_164654 "
           "20261104_164919 20261104_170213 20261104_170520 20261104_170807 20261104_175938 20261116_214537 "
           "20261116_214940 20261116_220804 20261116_221541 20261116_221823 20261116_223354 20261116_223617 "
           "20261116_223841 20261116_224059 20261116_224401").split()
ARM = [f"openarm_{s}_joint{i}" for s in ("left", "right") for i in range(1, 8)]


def right_palm_z(q: np.ndarray, urdf: str) -> np.ndarray:
    import yourdfpy
    u = yourdfpy.URDF.load(urdf, load_meshes=False)
    cfg0 = {n: 0.0 for n in u.actuated_joint_names}
    out = []
    for row in q:
        cfg = dict(cfg0)
        cfg.update({n: float(v) for n, v in zip(ARM, row) if n in cfg})
        u.update_cfg(cfg)
        out.append(u.get_transform("r_hl_palm_sensor")[2, :3])
    return np.array(out)


def signed_tilt(z: np.ndarray) -> np.ndarray:
    """Angle (deg, 0..180) of the palm axis that is closest to vertical over the episode (the cup axis)."""
    a = int(np.argmax(np.abs(z).mean(0)))
    s = np.sign(np.median(z[:, a]))
    return np.degrees(np.arccos(np.clip(s * z[:, a], -1.0, 1.0)))


def find_segments(tilt: np.ndarray, *, thr=60.0, min_peak=80.0, merge_s=3.0, look_s=8.0,
                  rest_tol=5.0, lead_s=0.5, tail_s=1.0) -> list[tuple[int, int, int]]:
    """(start, peak, end) indices in tilt samples: runs over thr merged across short gaps, peak >= min_peak,
    widened to where the tilt settles within rest_tol of its lowest value in the look_s around."""
    hi = np.flatnonzero(tilt > thr)
    if hi.size == 0:
        return []
    runs, a, b = [], hi[0], hi[0]
    for i in hi[1:]:
        if (i - b) * DT > merge_s:
            runs.append((a, b)); a = i
        b = i
    runs.append((a, b))
    n, look, out = len(tilt), int(look_s / DT), []
    for a, b in runs:
        if tilt[a:b + 1].max() < min_peak:
            continue
        base = tilt[max(0, a - look):a + 1].min()
        s = a
        while s > 0 and tilt[s] > base + rest_tol:
            s -= 1
        base = tilt[b:min(n, b + look)].min()
        e = b
        while e < n - 1 and tilt[e] > base + rest_tol:
            e += 1
        out.append((max(0, s - int(lead_s / DT)), a + int(np.argmax(tilt[a:b + 1])), min(n - 1, e + int(tail_s / DT))))
    return out


def _self_check() -> None:
    t = np.concatenate([np.full(50, 10.0), np.linspace(10, 120, 30), np.full(20, 120.0), np.linspace(120, 12, 30),
                        np.full(50, 12.0), np.linspace(12, 70, 10), np.full(10, 12.0)])  # one pour, one 70-deg blip
    seg = find_segments(t)
    assert len(seg) == 1, seg
    s, p, e = seg[0]
    assert 40 <= s <= 50 and 79 <= p <= 100 and 130 <= e <= 145, seg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--urdf", default="assets/openarm_rh56f1/openarm_rh56f1.urdf")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    _self_check()
    result = []
    for name in SOURCES:
        root = Path(args.outputs) / f"arm4090_{name}"
        df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/*/*.parquet"))))
        q = np.stack(df["observation.state"].values)
        tilt = signed_tilt(right_palm_z(q[::STEP], args.urdf))
        for k, (s, p, e) in enumerate(find_segments(tilt)):
            seg = {"source": str(root), "name": f"{name}_p{k}", "start": int(s * STEP), "end": int(min(len(q), e * STEP + 1)),
                   "peak_deg": round(float(tilt[p]), 1), "start_deg": round(float(tilt[s]), 1)}
            seg["seconds"] = round((seg["end"] - seg["start"]) / FPS, 1)
            result.append(seg)
            print(f"{seg['name']:22s} {seg['start']/FPS:6.1f}-{seg['end']/FPS:6.1f}s ({seg['seconds']:4.1f}s) "
                  f"start {seg['start_deg']:5.1f} peak {seg['peak_deg']:5.1f}", flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{len(result)} segments from {len(SOURCES)} recordings, "
          f"{sum(s['seconds'] for s in result)/60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
