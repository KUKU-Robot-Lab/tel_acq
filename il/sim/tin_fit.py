#!/usr/bin/env python3
"""Fit one cup-in-palm pose per hand (T_in_r source, T_in_l receiver) so the demo arm paths pour geometrically.

Input: act_tilt_sim_eval --attach --tin_json <base> --trace traces (palms are independent of the attached cups).
Each T_in = base with a palm-frame rotation (rotvec, about the cup origin) and translation. While the source is past
--pour_deg: the source mouth should sit --above mm over the receiver mouth on the receiver axis, and the receiver
should stay upright. A ridge term keeps the correction small. Writes the fitted json (same format as the base).

    python il/sim/tin_fit.py --base calib/tin_bank_mean.json --out calib/tin_fit.json calib/fit_base/open_demo_ep{8,28,33,5,25}_*_trace.npz
"""
import argparse
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SRC_TOP, RCV_TOP = 0.155, 0.020 + 0.045        # mouth on the cup axis: source240 rim; shaker_c origin -> b85 origin -> rim


def apply(T: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = T.copy()
    out[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix() @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + x[3:]
    return out


def good_env(d) -> int:
    """First env whose palm trace is finite from the policy start (a NaN env stays NaN for the rest of the process)."""
    n0 = int(d["n_pre"])
    ok = np.isfinite(d["palm_R_r"][n0:]).all((0, 2, 3)) & np.isfinite(d["palm_R_l"][n0:]).all((0, 2, 3))
    if not ok.any():
        raise SystemExit("no finite env in the trace")
    return int(np.argmax(ok))


def mouths(d, Tr: np.ndarray, Tl: np.ndarray):
    """(T,N,3) source mouth, receiver mouth, source axis, receiver axis from palm poses and the two T_in."""
    def cup(side, T, top):
        R, p = d[f"palm_R_{side}"], d[f"palm_{side}"]
        a = R @ T[:3, 2]
        return p + R @ T[:3, 3] + a * top, a
    ms, a_s = cup("r", Tr, SRC_TOP)
    mr, a_r = cup("l", Tl, RCV_TOP)
    return ms, mr, a_s, a_r


def windows(data, base, a) -> list:
    """Pour steps fixed from the base T_in (a moving window would let the fit shrink the tilt to drop residuals)."""
    out = []
    for d in data:
        n0, e = int(d["n_pre"]), good_env(d)
        a_s = mouths(d, base["T_in_r"], base["T_in_l"])[2][n0:, e]
        out.append(np.degrees(np.arccos(np.clip(a_s[:, 2], -1, 1))) > a.pour_deg)
    return out


def residuals(x, data, base, a, wins):
    Tr, Tl = apply(base["T_in_r"], x[:6]), apply(base["T_in_l"], x[6:])
    res = []
    for d, pour in zip(data, wins):
        n0, e = int(d["n_pre"]), good_env(d)
        ms, mr, a_s, a_r = (v[n0:, e] for v in mouths(d, Tr, Tl))
        if not pour.any():
            continue
        dm = ms[pour] - mr[pour]
        res += [dm[:, 0] / 0.01, dm[:, 1] / 0.01, (dm[:, 2] - a.above * 1e-3) / 0.01,
                np.linalg.norm(a_r[pour][:, :2], axis=-1) / 0.1]            # receiver tilt ~ sin(angle), 0.1 ~ 6 deg
    res.append(x[[0, 1, 2, 6, 7, 8]] / np.radians(a.prior_deg))           # ridge: rotations
    res.append(x[[3, 4, 5, 9, 10, 11]] / (a.prior_mm * 1e-3))           # ridge: translations
    return np.concatenate([np.atleast_1d(r).ravel() for r in res])


def report(tag, x, data, base, a):
    Tr, Tl = apply(base["T_in_r"], x[:6]), apply(base["T_in_l"], x[6:])
    for d, f in zip(data, a.trace):
        n0, e = int(d["n_pre"]), good_env(d)
        ms, mr, a_s, a_r = (v[n0:, e] for v in mouths(d, Tr, Tl))
        tilt = np.degrees(np.arccos(np.clip(a_s[:, 2], -1, 1)))
        pour = tilt > a.pour_deg
        rt = np.degrees(np.arccos(np.clip(a_r[:, 2], -1, 1)))
        if pour.any():
            dm = (ms[pour] - mr[pour]) * 1e3
            print(f"  {tag} {f.split('/')[-1][:18]}: peak src {tilt.max():.0f} deg, {pour.sum()} pour steps, src-rcv mouth mean "
                  f"{dm.mean(0).round(0).tolist()} mm (|xy| {np.linalg.norm(dm[:, :2], axis=-1).mean():.0f}), rcv tilt {rt[pour].mean():.0f} deg")
        else:
            print(f"  {tag} {f.split('/')[-1][:18]}: no pour step (peak src {tilt.max():.0f} deg)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="+")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pour_deg", type=float, default=100.0)
    ap.add_argument("--above", type=float, default=30.0, help="mm of source mouth over the receiver mouth while pouring")
    ap.add_argument("--prior_mm", type=float, default=40.0)
    ap.add_argument("--prior_deg", type=float, default=30.0)
    a = ap.parse_args()
    base = {k: np.array(v) for k, v in json.loads(open(a.base).read()).items()}
    data = [np.load(f) for f in a.trace]
    x0 = np.zeros(12)
    report("base", x0, data, base, a)
    wins = windows(data, base, a)
    r = least_squares(residuals, x0, args=(data, base, a, wins), x_scale=np.r_[[0.3] * 3, [0.03] * 3, [0.3] * 3, [0.03] * 3])
    report("fit ", r.x, data, base, a)
    print(f"source: rot {np.degrees(np.linalg.norm(r.x[:3])):.1f} deg, move {np.round(r.x[3:6] * 1e3, 1).tolist()} mm (palm frame) · "
          f"receiver: rot {np.degrees(np.linalg.norm(r.x[6:9])):.1f} deg, move {np.round(r.x[9:] * 1e3, 1).tolist()} mm · cost {r.cost:.1f}")
    out = {"T_in_r": apply(base["T_in_r"], r.x[:6]).round(6).tolist(), "T_in_l": apply(base["T_in_l"], r.x[6:]).round(6).tolist(),
           "fit": {"x": r.x.round(5).tolist(), "base": a.base, "traces": a.trace, "above_mm": a.above, "pour_deg": a.pour_deg}}
    open(a.out, "w").write(json.dumps(out, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
