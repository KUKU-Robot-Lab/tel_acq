"""Head geometry shared by act_tilt_sim_eval (Isaac venv) and frame_check (numpy only): URDF neck FK and the camera mount."""
import json
import math
from pathlib import Path

import numpy as np


def enc_deg(tick: int) -> float:
    return tick * 360.0 / 4095.0 - 180.0


def head_fk(pan_enc: float, tilt_enc: float) -> np.ndarray:
    """body_link -> head_camera link (urdf openarm_rh56f1_bi_v2_rl head_j_mount / head_j_pan (axis -z) / head_j_tilt (axis y))."""
    def tr(x, y, z):
        T = np.eye(4)
        T[:3, 3] = (x, y, z)
        return T

    def rot(axis, a):
        T, (c, s_) = np.eye(4), (math.cos(a), math.sin(a))
        i, j = {"z": (0, 1), "y": (2, 0)}[axis]
        T[i, i], T[i, j], T[j, i], T[j, j] = c, -s_, s_, c
        return T
    pu, tu = -math.radians(pan_enc), math.radians(tilt_enc)
    return tr(0, 0, 0.75) @ tr(0.0225, 0.000034, 0.035603) @ rot("z", -pu) @ tr(0, -0.01158, 0.0304) @ rot("y", tu)


def head_mount(headcam: str, cam_pose: str) -> tuple[np.ndarray, list]:
    """T_headlink_cam from the measured static_home camera and its head ticks; check vs the derived camera pose."""
    hc = json.loads(Path(headcam).read_text())
    hp = hc["poses"]["static_home"]["head_pose"]
    p0, t0 = enc_deg(hp["pan_tick"]), enc_deg(hp["tilt_tick"])
    T = np.linalg.inv(head_fk(p0, t0)) @ np.array(hc["poses"]["static_home"]["T_base_cam"])
    Tc = np.array(hc["poses"][cam_pose]["T_base_cam"])
    Tm = head_fk(p0 - 2.0, t0 - 14.0) @ T                                 # static_dpan-2_dtilt-14
    err = [round(float(np.linalg.norm(Tm[:3, 3] - Tc[:3, 3]) * 1e3), 1),
           round(math.degrees(math.acos(np.clip((np.trace(Tm[:3, :3].T @ Tc[:3, :3]) - 1) / 2, -1, 1))), 2)]
    return T, [round(p0 - 2.0, 2), round(t0 - 14.0, 2)] + err
