#!/usr/bin/env python3
"""ACT tilt policy in the hdgp rh_tilt_r Newton scene (Isaac Lab 3 venv), counting beads poured into the receiver.

The policy runs in its own process (il/act_tilt_server.py, lerobot venv); this script asks it for one action chunk per env
every n_action_steps (100) policy steps and plays the chunk out at 30 Hz, the way select_action's queue does.

  --mode open    head image = the RECORDED frames of val episode e, state = sim arms. Arms start at the episode's first
                 recorded state. --replay plays the recorded actions instead (positive control, no policy).
  --mode closed  head image = sim TiledCamera (Newton Warp renderer, recorded camera pose and K). Arms start at tilt_now.

Scene = open-rh_r_tilt (unchanged, subclassed here): reset puts both cups in the fingers from a random bank row (rcg04)
and the source cup full of beads, the arms move (min-jerk MOVE_S, then SETTLE_S hold) to the start pose, then the
external 14-dim targets go into _q_cmd every 60 Hz tick (zero-order hold over the 2 ticks of a 30 Hz step), through the
env's delay line, hand targets and PD.

    PYTHONPATH=$HOME/rl_ws/hdgp/source/openarm ~/rl_ws/IsaacLab3/.venv/bin/python il/sim/act_tilt_sim_eval.py \
        --mode open --ckpt <run>/checkpoints/050000/pretrained_model [--replay] [--num_envs 16] [--episodes 8,28,33]
    ... --mode closed --ckpt <...> --num_envs 64 --seeds 0-4
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HDGP = Path.home() / "rl_ws/hdgp"
sys.path.insert(0, str(HDGP / "scripts/reinforcement_learning/rl_games"))
import sim_app  # noqa: E402
from head_geom import head_fk, head_mount  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mode", choices=["open", "closed"], required=True)
ap.add_argument("--ckpt", required=True, help=".../checkpoints/<step>/pretrained_model (also loaded with --replay)")
ap.add_argument("--replay", action="store_true", help="open mode: recorded actions instead of the policy")
ap.add_argument("--dataset", default=str(Path.home() / "rl_ws/il_data/tilt_35seg_1119"))
ap.add_argument("--episodes", default="8,28,33", help="open mode val episodes")
ap.add_argument("--num_envs", type=int, default=0, help="0 = 16 open / 64 closed")
ap.add_argument("--seeds", default="0", help="'0-4' or '0,3'")
ap.add_argument("--closed_s", type=float, default=40.0)
ap.add_argument("--hold_s", type=float, default=2.0, help="open mode: hold the last target after the recording ends")
ap.add_argument("--max_s", type=float, default=0.0, help="smoke: cap the policy part at this many seconds (0 = full)")
ap.add_argument("--bead_jitter_mm", type=float, default=1.5, help="per-env xy jitter of each bead's start (min gap stays > 11 mm)")
ap.add_argument("--headcam", default=str(HERE / "headcam_median_tilt58.json"))
ap.add_argument("--cam_pose", default="static_dpan-2_dtilt-14")
ap.add_argument("--video", type=int, default=1, help="mp4s (front view + head camera) of the envs in --video_envs")
ap.add_argument("--video_envs", default="0", help="'0' or '0-7': envs whose front view is recorded")
ap.add_argument("--head_video_envs", default="all", help="envs whose head camera is recorded ('all' or like --video_envs)")
ap.add_argument("--trace", type=int, default=0, help="save <name>_trace.npz: cup/mouth/hand poses, joints, bead counts per step")
ap.add_argument("--move_s", type=float, default=2.0, help="bank pose -> start pose min-jerk time")
ap.add_argument("--attach", type=int, default=0, help="1 = both cups rigid to the palms (pose set every physics step), hands open")
ap.add_argument("--src_off", default="", help="attach: source cup offsets from the bank T_in 'du,da,tv,tu;...' (mm away from the palm, "
                "mm along the cup axis, deg about v = a x u, deg about u); env i gets entry i %% len")
ap.add_argument("--closed_start", choices=["tilt_now", "knot"], default="tilt_now",
                help="closed mode start: fixed tilt_now, or each bank row's first tilt-trajectory knot")
ap.add_argument("--rcv_off", default="", help="attach: same for the receiver cup (left hand)")
ap.add_argument("--tin_json", default="", help="attach: {'T_in_r': 4x4, 'T_in_l': 4x4} cup-in-palm for ALL envs (bank convention, "
                "receiver = shaker_c origin); offsets apply on top")
ap.add_argument("--colors", type=int, default=0, help="paint shapes with the real head-camera colors")
ap.add_argument("--holder_cups", type=int, default=1, help="0 = empty holders (as in the demos)")
ap.add_argument("--out", default="")
ap.add_argument("--port", type=int, default=6071)
ap.add_argument("--max_vel", type=float, default=1.0, help="rad/s per arm joint on the published target, like act_tilt_bridge (0 = off)")
ap.add_argument("--start_ramp_vel", type=float, default=0.0, help="rad/s straight ramp to the first (reset) policy target before "
                "the policy loop, like act_tilt_bridge 6e6d3ac (0 = off; needs --temporal_ensemble)")
ap.add_argument("--ramp_reset", type=int, default=0, help="1 = at the ramp end call the policy with reset=True again (variant B)")
ap.add_argument("--handover_frames", type=int, default=0, help="after the ramp, policy step m < K caps the arm at ramp_vel + "
                "(max_vel - ramp_vel) * m / K rad/s (bridge 35ac30d; 0 = off)")
ap.add_argument("--max_ramp_gap", type=float, default=0.25, help="rad: env refuses the ramp above this (bridge --max-ramp-gap)")
ap.add_argument("--max_acc", type=float, default=0.0, help="rad/s^2 per arm joint on the published target velocity (0 = off)")
ap.add_argument("--n_action_steps", type=int, default=0, help="execute this many actions of each chunk (0 = the checkpoint's)")
ap.add_argument("--temporal_ensemble", type=float, default=0.0, help="ACT temporal ensembling coeff (0 = off; e.g. 0.01, negative favors newer chunks): query every step")
ap.add_argument("--record", type=int, default=0, help="save Kit-replay states (state_full/run/beads_track npz): 1 = OK + a few FAIL envs, 2 = every env (~0.5 MB each)")
ap.add_argument("--bank", default="", help="tilt bank npz (default: the env cfg's tilt_bank_path)")
ap.add_argument("--lerobot_py", default=next((p for p in (Path.home() / "rl_ws/venvs/lerobot_il/bin/python",
                                                           Path.home() / "lerobot_il/.venv/bin/python") if p.exists()), ""))
sim_app.add_app_args(ap)
ap.set_defaults(headless=True)
A, _ = ap.parse_known_args()
sys.argv = [sys.argv[0]]
app_launcher = sim_app.start_app(A, [])

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import openarm.agnostic.tasks  # noqa: E402,F401
import openarm.agnostic.tasks.rh_tilt_r.config  # noqa: E402,F401
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab_newton.renderers import NewtonWarpRendererCfg  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from openarm.agnostic.modules.simcompat.mathx import quat_apply, quat_mul  # noqa: E402
from openarm.agnostic.tasks.rh_tilt_r.rh_tilt_env import RhTiltEnv, _minjerk, _quat_to_R  # noqa: E402

TAG = "[act_sim]"
FPS = 30
BEAD_D, BEADS = 0.008, 20                       # tilt_lab: 8 mm x 20 is closer to the real robot than 12 mm x 40
MOVE_S, SETTLE_S = A.move_s, 1.0                # bank pose -> start pose (min-jerk), then hold
# sim2real config rh56f1_pour_start.yaml = start of the bank's tilt trajectory. Policy order: left 7 then right 7.
TILT_NOW = [0.5879, -0.4043, -0.0718, 1.7017, -0.0581, -0.2657, -0.5506,
            -0.5814, 0.2908, -0.0098, 1.6084, 0.1172, 0.1432, 0.6816]
# openarm_{left,right}_jointK (dataset) = sim {l,r}_aj_K, same sign (env ARM table; checked on the start states below)
XYZW = float(tuple(AssetBaseCfg.InitialStateCfg().rot)[3]) == 1.0
# Head (16-dim policies): policy value = encoder angle in rad; URDF = (-pan, +tilt) (act_tilt_bridge head_from_js, s2r head_fk_chain).
HEAD_WIN = np.radians([[-22.9, 17.1], [-2.0, 82.0]])   # encoder window pan, tilt (act_tilt_bridge: recorded range x s2r driver)
HEAD_RATE = math.radians(60.0)                          # rad/s
HEAD_MEDIAN = np.radians([-6.7, 59.0])                  # recorded median (encoder) = 16-dim closed-loop start


# sRGB medians of the real head frames (val/train eps 8-33, frame 0, color masks); holders, hands, table are one black
COLORS = {"/Object/": (43, 128, 181), "/RcvCup/": (213, 67, 16), "/Holder": (42, 45, 50), "/HCup": (42, 45, 50),
          "/Table": (42, 45, 50), "_hl_": (42, 45, 50), "/Robot/": (244, 243, 246), "/World/ground": (120, 118, 118)}
FRONT = (640, 480, (1.35, 0.0, 0.95), (0.30, 0.0, 0.30))   # w, h, eye, target (env-local), as the arm4090 sim_server


def _quat(R: np.ndarray) -> tuple:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (x / n, y / n, z / n, w / n) if XYZW else (w / n, x / n, y / n, z / n)


def head_cam_cfg() -> TiledCameraCfg:
    hc = json.loads(Path(A.headcam).read_text())
    T = np.array(hc["poses"][A.cam_pose]["T_base_cam"])        # opencv optical in env-local (= robot base)
    w, h = int(hc["width"]), int(hc["height"])
    return TiledCameraCfg(
        prim_path="/World/envs/env_.*/HeadCam", update_period=0.0, width=w, height=h, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(intrinsic_matrix=list(hc["K"]), width=w, height=h,
                                                               clipping_range=(0.01, 10.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=tuple(float(v) for v in T[:3, 3]), rot=_quat(T[:3, :3]), convention="ros"),
        renderer_cfg=NewtonWarpRendererCfg())


MOUNT_T, MOUNT_INFO = head_mount(A.headcam, A.cam_pose)                       # [pan_enc, tilt_enc] of the static camera, [mm, deg] check
print(f"{TAG} head mount: static camera = head at enc pan/tilt {MOUNT_INFO[:2]} deg; FK vs derived pose {MOUNT_INFO[2]} mm "
      f"{MOUNT_INFO[3]} deg", flush=True)


class ActTiltEvalEnv(RhTiltEnv):
    """rh_tilt_r with external absolute arm targets and no early termination (the script decides the episode length)."""

    def _declare_lab3_scene(self, cfg) -> None:
        super()._declare_lab3_scene(cfg)
        if A.mode == "closed" or A.video:              # sensors must be in the cfg before the scene is built
            cfg.scene.head_cam = head_cam_cfg()
        if A.video:
            cfg.scene.front_cam = TiledCameraCfg(
                prim_path="/World/envs/env_.*/FrontCam", update_period=0.0, width=FRONT[0], height=FRONT[1], data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.01, 10.0)),
                renderer_cfg=NewtonWarpRendererCfg())

    def __init__(self, cfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        N, dev = self.num_envs, self.device
        self.pidx = torch.cat([self._jid["l"], self._jid["r"]])           # policy order
        self._lo, self._hi = torch.cat([self._lo_l, self._lo_r]), torch.cat([self._hi_l, self._hi_r])
        self.q_start = torch.zeros(N, 14, device=dev)
        jn = list(self.robot.data.joint_names)
        self.head_ids = torch.tensor([jn.index("head_j_pan"), jn.index("head_j_tilt")], device=dev)
        self.head_b = list(self.robot.data.body_names).index("head_camera")
        self.head_start = torch.zeros(N, 2, device=dev)                  # URDF rad, written at reset
        self.head_tgt, self.head_cmd = torch.zeros(N, 2, device=dev), torch.zeros(N, 2, device=dev)
        lo, hi = torch.tensor(HEAD_WIN, device=dev, dtype=torch.float32).T
        self.head_lo, self.head_hi = torch.stack([-hi[0], lo[1]]), torch.stack([-lo[0], hi[1]])   # URDF window
        self.hide_head()

        self.ext = None                                                    # (N,14) target from the client, None = start pose
        self.slip = torch.zeros(N, dtype=torch.bool, device=dev)
        self.fell = torch.zeros(N, dtype=torch.bool, device=dev)
        self.off = {s: parse_off(spec, N, dev) for s, spec in (("r", A.src_off), ("l", A.rcv_off))}
        if any(v is not None for v in self.off.values()) and not A.attach:
            raise SystemExit(f"{TAG} --src_off/--rcv_off need --attach 1")
        self.tin_att = {s: torch.eye(4, device=dev).repeat(N, 1, 1) for s in "rl"}   # attach: cup pose in the palm
        check_regrasp(dev)

    def _teach_at(self, side: str, s: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "q_start"):
            return super()._teach_at(side, s)
        q0 = torch.cat([self._q0["l"], self._q0["r"]], -1)
        q = self.ext if self.ext is not None else q0 + (self.q_start - q0) * _minjerk(s / MOVE_S).unsqueeze(-1)
        q = torch.max(torch.min(q, self._hi), self._lo)
        return q[:, 7:] if side == "r" else q[:, :7]

    def _get_dones(self):
        super()._get_dones()                                               # bead stats, drop / receiver-fall flags
        self.slip |= self._dropped
        self.fell |= self._rcv_fell
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return z, z

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        if not hasattr(self, "q_start"):
            return
        env_ids = self.robot._ALL_INDICES if env_ids is None else env_ids
        self._t_stop[env_ids] = 1e9
        self.ext = None
        self.slip[env_ids] = False
        self.fell[env_ids] = False
        n, K, dev = len(env_ids), int(self.cfg.n_beads), self.device
        org, rows = self.scene.env_origins[env_ids], self._row[env_ids]
        roots = {}
        for side, obj, key in (("r", self.cup, "cup_r_root"), ("l", self.rcv, "cup_l_root")):
            root = self._pb.rows[key][rows].to(dev).clone()                # bank cup pose (wxyz), shaker_c origin for "l"
            root[:, :3] += org
            if A.attach:
                Tb, Ti = pose_T(root), self._T_in[side][env_ids]
                if A.tin_json:                                             # one T_in for every env: palm from the bank, cup = palm x T_in
                    Ti = torch.tensor(json.loads(Path(A.tin_json).read_text())[f"T_in_{side}"], device=dev,
                                      dtype=torch.float32).expand(n, 4, 4)
                    Tc = Tb @ torch.linalg.inv(self._T_in[side][env_ids]) @ Ti
                    root[:, :7] = torch.cat([Tc[:, :3, 3], mat_to_quat(Tc[:, :3, :3])], -1)
                    Tb = pose_T(root)
                if self.off[side] is not None:
                    root[:, :7] = regrasp(root[:, :7], Ti, self.off[side][env_ids])
                # palm = Tb inv(Ti) stays where the bank put it; the cup moves to root
                self.tin_att[side][env_ids] = Ti @ torch.linalg.inv(Tb) @ pose_T(root)
            if side == "l":
                root[:, :3] += float(self.cfg.rcv_z_off) * _quat_to_R(root[:, 3:7])[:, :, 2]
                if A.attach:
                    self.tin_att["l"][env_ids, :3, 3] += float(self.cfg.rcv_z_off) * self.tin_att["l"][env_ids, :3, 2]
            root[:, 7:] = 0.0
            obj.write_root_state_to_sim(root, env_ids=env_ids)
            roots[side] = root
        q = self._pb.rows["joint_pos"][rows].to(dev).clone()                # what the parent just wrote
        q[:, self.head_ids] = self.head_start[env_ids]
        self.head_tgt[env_ids] = self.head_cmd[env_ids] = self.head_start[env_ids]
        if A.attach:                                                       # open both hands so the fingers do not push the cups
            for side in "rl":                                              # RH56F1 hand_open_pose: 0 for all but thumb_1 (kept)
                hj = [i for i, nm in enumerate(self.robot.data.joint_names) if nm.startswith(f"{side}_hj_") and "thumb_1" not in nm]
                q[:, hj] = 0.0
                self._hand_tgt[side][env_ids, 1:] = 0.0
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        cr = roots["r"]                                                    # beads: parent layout, xy jittered per env
        loc = self._bead_off.unsqueeze(0).expand(n, K, 3).clone()
        loc[..., :2] += (torch.rand(n, K, 2, device=dev) * 2 - 1) * A.bead_jitter_mm * 1e-3
        off = quat_apply(cr[:, 3:7].unsqueeze(1).expand(n, K, 4).reshape(-1, 4), loc.reshape(-1, 3)).reshape(n, K, 3)
        bs = torch.zeros(n, K, 13, device=dev)
        bs[..., :3] = cr[:, :3].unsqueeze(1) + off
        bs[..., 3] = 1.0
        self.pbeads.write_object_state_to_sim(bs, env_ids=env_ids)

    def _apply_action(self) -> None:
        if A.attach:                                                       # every physics step: cup = palm x T_in, palm velocity
            for side, obj in (("r", self.cup), ("l", self.rcv)):
                b = self._palm_b[side]
                T = self._palm_T(side) @ self.tin_att[side]
                v, w = self.robot.data.body_lin_vel_w[:, b], self.robot.data.body_ang_vel_w[:, b]
                p = T[:, :3, 3]
                v = v + torch.cross(w, p - self.robot.data.body_pos_w[:, b], dim=-1)
                obj.write_root_state_to_sim(torch.cat([p, mat_to_quat(T[:, :3, :3]), v, w], -1))
        super()._apply_action()
        step = HEAD_RATE * float(self.cfg.sim.dt)                          # neck: rate-limited toward the target
        self.head_cmd = self.head_cmd + (self.head_tgt - self.head_cmd).clamp(-step, step)
        self.robot.set_joint_position_target(self.head_cmd, joint_ids=self.head_ids)

    def head_policy(self) -> torch.Tensor:
        """Sim neck -> policy convention (encoder rad)."""
        h = self.robot.data.joint_pos[:, self.head_ids]
        return torch.stack([-h[:, 0], h[:, 1]], -1)

    def set_head_target(self, a: torch.Tensor) -> None:
        """Policy head action (encoder rad) -> URDF target inside the head window."""
        self.head_tgt = torch.max(torch.min(torch.stack([-a[:, 0], a[:, 1]], -1), self.head_hi), self.head_lo)

    def mount_head_cam(self, T_lc: torch.Tensor) -> None:
        """Head camera = head_camera link pose x T_headlink_cam (moves with the neck)."""
        T = torch.eye(4, device=self.device).repeat(self.num_envs, 1, 1)
        T[:, :3, :3] = _quat_to_R(self.robot.data.body_quat_w[:, self.head_b])
        T[:, :3, 3] = self.robot.data.body_pos_w[:, self.head_b]
        T = T @ T_lc
        q = mat_to_quat(T[:, :3, :3])
        self.scene["head_cam"].set_world_poses(T[:, :3, 3], q[:, [1, 2, 3, 0]] if XYZW else q, convention="ros")

    def hide_head(self) -> None:
        """The head camera sits inside the head's own meshes: drop the VISIBLE flag (render only) of the head links."""
        import warp as wp
        from isaaclab_newton.physics.newton_manager import NewtonManager
        m = NewtonManager.get_model()
        fl = m.shape_flags.numpy()
        hit = np.array(["/Robot/head_" in str(lb) for lb in m.shape_label])
        fl[hit] &= ~1                                                      # ShapeFlags.VISIBLE = 1 << 0
        m.shape_flags.assign(wp.array(fl, dtype=m.shape_flags.dtype, device=m.shape_flags.device))
        m.bvh_build_shapes(NewtonManager.get_state_0())                    # the renderer's BVH holds VISIBLE shapes only
        print(f"{TAG} hid {int(hit.sum())} head shapes from the cameras", flush=True)

    def paint(self) -> None:
        import warp as wp
        from isaaclab_newton.physics.newton_manager import NewtonManager
        m = NewtonManager.get_model()
        col = m.shape_color.numpy()
        for i, lb in enumerate(m.shape_label):
            hit = next((c for k, c in COLORS.items() if k in str(lb)), None)
            if hit is not None:
                col[i] = np.array(hit) / 255.0
        m.shape_color.assign(wp.array(col, dtype=wp.vec3f, device=m.shape_color.device))


def parse_off(spec: str, N: int, dev) -> torch.Tensor | None:
    """'du,da,tv,tu;...' (mm, mm, deg, deg) -> (N,4) in m / rad, envs cycling through the entries."""
    if not spec:
        return None
    o = torch.tensor([[float(x) for x in e.split(",")] for e in spec.split(";") if e.strip()], device=dev)
    if o.shape[1] != 4:
        raise SystemExit(f"{TAG} offset entries need 4 numbers: {spec}")
    o = o * torch.tensor([1e-3, 1e-3, math.pi / 180, math.pi / 180], device=dev)
    return o[torch.arange(N, device=dev) % len(o)]


def pose_T(pq: torch.Tensor) -> torch.Tensor:
    T = torch.eye(4, device=pq.device).repeat(len(pq), 1, 1)
    T[:, :3, :3], T[:, :3, 3] = _quat_to_R(pq[:, 3:7]), pq[:, :3]
    return T


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(N,3,3) -> (N,4) wxyz (the env's quaternion order)."""
    d = torch.stack([1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2],
                     1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2]], -1)
    q = d.clamp(min=0).sqrt() / 2
    q[:, 1] = torch.copysign(q[:, 1], R[:, 2, 1] - R[:, 1, 2])
    q[:, 2] = torch.copysign(q[:, 2], R[:, 0, 2] - R[:, 2, 0])
    q[:, 3] = torch.copysign(q[:, 3], R[:, 1, 0] - R[:, 0, 1])
    return q / q.norm(dim=-1, keepdim=True)


def check_regrasp(dev) -> None:
    """Self-check: zero offset = same pose; du moves the cup radially away from the palm; da along its axis."""
    T = torch.eye(4, device=dev).unsqueeze(0)
    T[0, :3, 3] = torch.tensor([0.05, 0.01, 0.02], device=dev)            # cup 50 mm in front of the palm
    pq = torch.tensor([[0.3, 0.1, 0.5, 1.0, 0.0, 0.0, 0.0]], device=dev)   # palm = world rotation (cup R = I)
    assert torch.allclose(regrasp(pq, T, torch.zeros(1, 4, device=dev)), pq, atol=1e-6)
    m = regrasp(pq, T, torch.tensor([[0.03, 0.02, 0.0, 0.0]], device=dev))
    assert torch.allclose(m[0, :3] - pq[0, :3], torch.tensor([0.03 * 0.05 / math.hypot(0.05, 0.01), 0.03 * 0.01 / math.hypot(0.05, 0.01), 0.02], device=dev), atol=1e-6)
    r = regrasp(pq, T, torch.tensor([[0.0, 0.0, 0.3, 0.0]], device=dev))
    assert abs(float(_quat_to_R(r[:, 3:7])[0, 2, 2]) - math.cos(0.3)) < 1e-5 and torch.allclose(r[0, :3], pq[0, :3])
    assert torch.allclose(_quat_to_R(mat_to_quat(_quat_to_R(r[:, 3:7]))), _quat_to_R(r[:, 3:7]), atol=1e-5)


def regrasp(pq: torch.Tensor, T_in: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
    """Cup pose (pos, quat wxyz) moved in its grasp frame: u = palm -> cup axis (radial), a = cup axis, v = a x u.
    Translation du*u + da*a, then rotations tv about v and tu about u through the cup origin."""
    p, R = pq[:, :3], _quat_to_R(pq[:, 3:7])
    Rp = R @ T_in[:, :3, :3].transpose(1, 2)                               # palm orientation
    w = (Rp @ T_in[:, :3, 3:4]).squeeze(-1)                                # palm -> cup origin, world
    a = R[:, :, 2]
    u = w - (w * a).sum(-1, keepdim=True) * a
    u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v = torch.cross(a, u, dim=-1)

    def aa(ax, th):
        return torch.cat([torch.cos(th / 2).unsqueeze(-1), torch.sin(th / 2).unsqueeze(-1) * ax], -1)
    q = quat_mul(aa(v, off[:, 2]), quat_mul(aa(u, off[:, 3]), pq[:, 3:7]))
    return torch.cat([p + off[:, :1] * u + off[:, 1:2] * a, q], -1)


class PolicyClient:
    """Starts act_tilt_server.py (lerobot venv) and asks it for chunks / recorded episodes."""

    def __init__(self):
        key = os.urandom(16)
        self.proc = subprocess.Popen([A.lerobot_py, str(HERE.parent / "act_tilt_server.py"), "--ckpt", A.ckpt,
                                      "--port", str(A.port), "--dataset", A.dataset],
                                     env=dict(os.environ, ACT_TILT_AUTHKEY=key.hex()))
        t0 = time.monotonic()
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"{TAG} policy server exited ({self.proc.returncode})")
            try:
                self.conn = Client(("127.0.0.1", A.port), authkey=key)
                break
            except ConnectionRefusedError:
                if time.monotonic() - t0 > 300:
                    raise SystemExit(f"{TAG} policy server not up in 300 s")
                time.sleep(1.0)
        self.hello = self.conn.recv()
        print(f"{TAG} policy {self.hello}", flush=True)

    def call(self, req: dict) -> dict:
        self.conn.send(req)
        rep = self.conn.recv()
        if "error" in rep:
            raise RuntimeError(f"{TAG} policy server: {rep['error']}")
        return rep

    def episode(self, ep: int) -> tuple[np.ndarray, np.ndarray]:
        r = self.call({"episode_data": ep})
        return tuple(np.frombuffer(r[k], dtype=np.float32).reshape(r["T"], -1) for k in ("state", "action"))

    def chunk(self, states: np.ndarray, **src) -> np.ndarray:
        r = self.call({"states": states.astype(np.float32).tobytes(), **src})
        return np.frombuffer(r["chunk"], dtype=np.float32).reshape(len(states), -1, states.shape[1])

    def close(self) -> None:
        self.conn.close()
        self.proc.wait(timeout=60)


class Mp4:
    def __init__(self, path: Path, w: int, h: int):
        self.p = subprocess.Popen([A.lerobot_py, str(HERE / "mp4_pipe.py"), str(path), str(w), str(h), str(FPS)],
                                  stdin=subprocess.PIPE)

    def add(self, rgb: torch.Tensor) -> None:
        self.p.stdin.write(rgb[..., :3].contiguous().to(torch.uint8).cpu().numpy().tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"{TAG} mp4_pipe failed")


def trace_step(U, tr: dict) -> None:
    """Env-local poses: cup roots, cup z axes, mouths, actual cup-in-palm (T_in) and arm joints."""
    o = U.scene.env_origins
    rec = {}
    for tag, obj, top in (("src", U.cup, U._src_top.unsqueeze(-1)), ("rcv", U.rcv, float(U.cfg.rcv_zr[1]))):
        p, R = U._cup_true(obj)
        rec[f"{tag}_pos"], rec[f"{tag}_z"], rec[f"{tag}_mouth"] = p - o, R[:, :, 2], p - o + R[:, :, 2] * top
    for side, obj in (("r", U.cup), ("l", U.rcv)):
        p, R = U._cup_true(obj)
        T = torch.eye(4, device=U.device).repeat(U.num_envs, 1, 1)
        T[:, :3, :3], T[:, :3, 3] = R, p
        rec[f"tin_{side}"] = torch.linalg.inv(U._palm_T(side)) @ T                 # actual cup pose in the palm
        rec[f"tin_bank_{side}"] = U._T_in[side]
    rec["q"], rec["q_cmd"] = U.robot.data.joint_pos[:, U.pidx], torch.cat([U._q_cmd["l"], U._q_cmd["r"]], -1)
    for side in "rl":
        rec[f"palm_{side}"] = U.robot.data.body_pos_w[:, U._palm_b[side]] - o
        rec[f"palm_R_{side}"] = _quat_to_R(U.robot.data.body_quat_w[:, U._palm_b[side]])
    for k in ("n_in", "n_src", "n_lost"):
        rec[k] = U._stat[k]
    for k, v in rec.items():
        tr.setdefault(k, []).append(v.float().cpu().numpy())


def gpu_mib() -> int:
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(o.stdout.split()[0]) if o.returncode == 0 else -1


class EnvEnsembler:
    """ACT TemporalEnsembler (lerobot: weight exp(-coeff * i), i = 0 for the oldest prediction) with a clock per env,
    so an env can pause its policy calls (start ramp) while the others go on. add(chunk, clk): chunk (N,T,D) predicted
    at env clock clk (N,), -1 = this env did not take it. act(pk): ensembled action at env clock pk (N,)."""

    def __init__(self, coeff: float):
        self.coeff, self.hist = coeff, []

    def add(self, chunk: torch.Tensor, clk: torch.Tensor) -> None:
        self.hist.append((chunk, clk.clone()))

    def forget(self, mask: torch.Tensor) -> None:
        """reset=True for the envs in mask: drop their earlier chunks."""
        for _, k in self.hist:
            k[mask] = -1

    def act(self, pk: torch.Tensor) -> torch.Tensor:
        T = self.hist[0][0].shape[1]
        self.hist = [(c, k) for c, k in self.hist if bool(((k >= 0) & (pk - k < T)).any())]
        ar = torch.arange(len(pk), device=pk.device)
        acc, wsum, rank = 0.0, torch.zeros(len(pk), device=pk.device), torch.zeros(len(pk), device=pk.device)
        for c, k in self.hist:                                            # oldest first
            off = pk - k
            ok = ((k >= 0) & (off >= 0) & (off < T)).float()
            w = torch.exp(-self.coeff * rank) * ok
            acc = acc + w.unsqueeze(-1) * c[ar, off.clamp(0, T - 1)]
            wsum, rank = wsum + w, rank + ok
        return acc / wsum.clamp(min=1e-12).unsqueeze(-1)


def check_ensembler() -> None:
    """Self-check: same clock for all envs = the plain ensembler; a paused env sees only its own chunks."""
    g = torch.Generator().manual_seed(0)
    C = [torch.randn(3, 5, 2, generator=g) for _ in range(8)]
    e = EnvEnsembler(0.1)
    for j, c in enumerate(C):
        e.add(c, torch.full((3,), j))
        live = [(s, x) for s, x in enumerate(C[: j + 1]) if j - s < 5]
        w = torch.exp(-0.1 * torch.arange(len(live), dtype=torch.float32))
        ref = sum(wi * x[:, j - s] for wi, (s, x) in zip(w, live)) / w.sum()
        assert torch.allclose(e.act(torch.full((3,), j)), ref, atol=1e-6)
    e = EnvEnsembler(0.1)                                                 # env 1 ramps 3 steps after the reset chunk
    e.add(C[0], torch.zeros(3, dtype=torch.long))
    for j in range(1, 4):
        e.add(C[j], torch.tensor([j, -1, j]))
    assert torch.allclose(e.act(torch.tensor([3, 0, 3]))[1], C[0][1, 0])
    e.add(C[4], torch.tensor([4, 1, 4]))                                  # env 1's first post-ramp call = its clock 1
    w = torch.exp(-0.1 * torch.arange(2.0))
    assert torch.allclose(e.act(torch.tensor([4, 1, 4]))[1], (w[0] * C[0][1, 1] + w[1] * C[4][1, 0]) / w.sum(), atol=1e-6)


def rollout(env, U, cli, out: Path, tag: str, seed: int, ep: int | None) -> tuple[list[dict], dict]:
    N, dev = U.num_envs, U.device
    jn = [U.robot.data.joint_names[i] for i in U.pidx.tolist()]
    rec_s = rec_a = None
    if ep is not None:
        rec_s, rec_a = cli.episode(ep)
    D = int(cli.hello["state_dim"])
    if D not in (14, 16):
        raise SystemExit(f"{TAG} state_dim {D}")
    # neck start (encoder rad): 16-dim open = recorded frame 0, 16-dim closed = recorded median, 14-dim = the static camera pose
    h0 = rec_s[0, 14:16] if D == 16 and ep is not None else HEAD_MEDIAN if D == 16 else np.radians(MOUNT_INFO[:2])
    U.head_start[:] = torch.tensor([-h0[0], h0[1]], device=dev, dtype=torch.float32)
    env.reset(seed=seed * 1000 + (ep or 0))
    if ep is not None:
        U.q_start[:] = torch.tensor(rec_s[0, :14], device=dev)
    elif A.closed_start == "knot":                                        # the bank row's own first tilt knot (planned per grasp)
        r = U._pb.rows
        U.q_start[:] = torch.cat([r["ql_traj"][U._row, 0], r["qr_traj"][U._row, 0]], -1).to(dev)
    else:
        U.q_start[:] = torch.tensor(TILT_NOW, device=dev)
    head_act, T_LC = [], torch.tensor(MOUNT_T, device=dev, dtype=torch.float32)
    n_pre = round((MOVE_S + SETTLE_S) * FPS)
    n_run = len(rec_s) + round(A.hold_s * FPS) if ep is not None else round(A.closed_s * FPS)
    if A.max_s > 0:
        n_run = min(n_run, round(A.max_s * FPS))
    nas = A.n_action_steps or int(cli.hello["n_action_steps"])
    if nas > int(cli.hello["n_action_steps"]):
        raise SystemExit(f"{TAG} --n_action_steps {nas} > the server's {cli.hello['n_action_steps']}")
    vstep = A.max_vel / FPS if A.max_vel > 0 else float("inf")
    raw = prev = prev_raw = q_meas_prev = None
    n_clip = torch.zeros(N, device=dev)
    streak, max_streak = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    dmax = {k: torch.zeros(N, device=dev) for k in ("raw", "target", "measured", "measured_dv", "target_dv")}
    v_prev = torch.zeros(N, 14, device=dev)                                # published target velocity [rad/s]
    lag = []                                                              # per step: max over arm joints |raw policy target - published|
    v_meas_prev = None
    ens = EnvEnsembler(A.temporal_ensemble) if A.temporal_ensemble != 0 else None
    if A.start_ramp_vel > 0 and (ens is None or A.replay):
        raise SystemExit(f"{TAG} --start_ramp_vel needs --temporal_ensemble (and a policy, not --replay)")
    ramp_n = torch.zeros(N, dtype=torch.long, device=dev)                  # per-env ramp steps (0 = no ramp)
    rejected = torch.zeros(N, dtype=torch.bool, device=dev)
    q0 = a0 = None
    handover = torch.full((N,), float("nan"), device=dev)                  # max |first post-ramp target - ramp end| [rad]
    ho_step = torch.full((N,), float("nan"), device=dev)                   # published target change at the hand-over step [rad]
    ho_vel30 = torch.zeros(N, device=dev)                                  # max published velocity, 30 steps after hand-over [rad/s]
    seg = {k: torch.zeros(N, 2, device=dev) for k in ("vel", "acc")}        # per env max, [start segment, pour segment]
    recd = {k: [] for k in ("q_all", "cup_r", "cup_l", "beads")} if A.record else None
    name = f"{A.mode}_{tag}_" + (f"ep{ep}_" if ep is not None else "") + f"seed{seed}_env0"
    vids = {}
    if A.video:
        o = U.scene.env_origins
        U.scene["front_cam"].set_world_poses_from_view(o + torch.tensor(FRONT[2], device=dev), o + torch.tensor(FRONT[3], device=dev))
        base = name[: -len("_env0")]
        he = list(range(N)) if A.head_video_envs == "all" else parse_range(A.head_video_envs)
        vids = {**{("front", e): Mp4(out / f"{base}_env{e}_front.mp4", FRONT[0], FRONT[1]) for e in parse_range(A.video_envs)},
                **{("head", e): Mp4(out / f"{base}_env{e}_head.mp4", 848, 480) for e in he}}
    zero = torch.zeros(N, int(U.cfg.action_space), device=dev)
    t0, q, tr, hand_q, src0, fk_err, jump = time.monotonic(), None, {}, [], -1.0, [], None
    start_err, nan = {}, torch.zeros(N, dtype=torch.bool, device=dev)
    for k in range(n_pre + n_run):
        j = k - n_pre
        if j == 0:                                                        # joints that did not reach the start pose
            e = (U.robot.data.joint_pos[:, U.pidx] - U.q_start).abs().amax(0)
            clip = (U.q_start[0] < U._lo) | (U.q_start[0] > U._hi)
            start_err = {jn[i]: [round(float(e[i]), 3), bool(clip[i])] for i in range(14) if e[i] > 0.05}
            hand_q = U.robot.data.joint_pos[0, U._hid["r"]].tolist()
            src0 = float(U._stat["n_src"].mean())
            hp = U.head_policy()[0].tolist()                              # sim head_camera link vs the URDF FK used for the mount
            Tf = head_fk(math.degrees(hp[0]), math.degrees(hp[1]))
            R0 = _quat_to_R(U.robot.data.body_quat_w[:1, U.head_b])[0].cpu().numpy()
            p0 = (U.robot.data.body_pos_w[0, U.head_b] - U.scene.env_origins[0]).cpu().numpy()
            fk_err = [round(float(np.linalg.norm(p0 - Tf[:3, 3]) * 1e3), 1),
                      round(math.degrees(math.acos(np.clip((np.trace(Tf[:3, :3].T @ R0) - 1) / 2, -1, 1))), 2)]
            if A.mode == "closed" or A.video:                           # mounted camera vs the calibrated static camera pose
                cd = U.scene["head_cam"].data
                Tc = np.array(json.loads(Path(A.headcam).read_text())["poses"][A.cam_pose]["T_base_cam"])
                print(f"{TAG} head cam pos {(cd.pos_w[0] - U.scene.env_origins[0]).tolist()} quat_ros {cd.quat_w_ros[0].tolist()} · "
                      f"static {Tc[:3, 3].tolist()} {list(_quat(Tc[:3, :3]))}", flush=True)
        if j >= 0:
            if A.replay:
                raw = torch.tensor(rec_a[min(j, len(rec_a) - 1), :14], device=dev).expand(N, 14)
            elif ep is None or j < len(rec_s):                            # open: hold the last target after the recording
                ramping = (j < ramp_n) | rejected
                pk = torch.where(ramp_n > 0, j - ramp_n + (0 if A.ramp_reset else 1), torch.full_like(ramp_n, j)).clamp(min=0) \
                    if A.start_ramp_vel > 0 else torch.full_like(ramp_n, j)  # per-env policy clock (frozen during the ramp)
                if (ens is not None and (j == 0 or A.start_ramp_vel <= 0 or bool((~ramping).any()))) or (ens is None and j % nas == 0):
                    st = U.robot.data.joint_pos[:, U.pidx]
                    if D == 16:                                           # open: recorded neck, closed: sim neck
                        hs = torch.tensor(rec_s[j, 14:16], device=dev).expand(N, 2) if ep is not None else U.head_policy()
                        st = torch.cat([st, hs], -1)
                    st = np.nan_to_num(st.float().cpu().numpy())         # NaN envs are flagged phys_err
                    if ep is not None:
                        src = {"episode": ep, "frame": j}
                    else:
                        im = U.scene["head_cam"].data.output["rgb"][..., :3].contiguous().to(torch.uint8).cpu().numpy()
                        src = {"images": [x.tobytes() for x in im]}
                    q = torch.from_numpy(cli.chunk(st, **src).copy()).to(dev)
                    if j == 0:                                            # how far the first action jumps from the start state
                        jump = np.degrees((q[:, 0, :14].cpu().numpy() - st[:, :14])).round(1)
                    if ens is not None:                                   # envs still ramping do not take this chunk
                        if A.ramp_reset and j > 0:                        # variant B: reset=True at the hand-over
                            ens.forget((j == ramp_n) & ~rejected)
                        ens.add(q, torch.where(ramping & (j > 0), torch.full_like(pk, -1), pk))
                if ens is not None:                                       # ACT TemporalEnsembler, per-env clock
                    raw = ens.act(pk)
                    if A.start_ramp_vel > 0 and j == 0:                   # bridge: reset call -> a0, straight ramp at <= ramp vel
                        q0 = U.robot.data.joint_pos[:, U.pidx].clone()
                        a0 = torch.max(torch.min(raw[:, :14], U._hi), U._lo)
                        gap = (a0 - q0).abs().amax(-1)
                        ramp_n = torch.ceil(gap / (A.start_ramp_vel / FPS) - 1e-9).long().clamp(min=1)
                        rejected = (gap > A.max_ramp_gap) | (ramp_n > FPS)  # > max gap or longer than 1 s
                        ramping = torch.ones_like(rejected)
                else:
                    raw = q[:, j % nas]
            if raw is not None:
                if prev is None:                                          # like the bridge: start from the measured arm
                    prev = U.robot.data.joint_pos[:, U.pidx].clone()
                    prev_raw = raw[:, :14].clone()
                c = torch.max(torch.min(raw[:, :14], U._hi), U._lo)
                if A.start_ramp_vel > 0:
                    active = ~((j < ramp_n) | rejected)
                    first = active & (j == ramp_n)                        # hand-over step: policy target vs ramp end
                    handover = torch.where(first, (c - prev).abs().amax(-1), handover)
                d = c - prev
                v = d * FPS                                               # bridge order: acceleration, then velocity, then limits
                if A.max_acc > 0:
                    v = torch.max(torch.min(v, v_prev + A.max_acc / FPS), v_prev - A.max_acc / FPS)
                vcap = torch.full((N, 1), vstep * FPS, device=dev)
                if A.start_ramp_vel > 0 and A.handover_frames > 0:         # hand-over speed ramp: 0.25 -> max_vel over K steps
                    m = (j - ramp_n + 1).float().unsqueeze(-1)
                    vcap = torch.where(m < A.handover_frames,
                                       A.start_ramp_vel + (A.max_vel - A.start_ramp_vel) * m / A.handover_frames, vcap)
                v = torch.max(torch.min(v, vcap), -vcap)
                dc = torch.max(torch.min(prev + v / FPS, U._hi), U._lo) - prev
                dmax["target_dv"] = torch.maximum(dmax["target_dv"], (dc * FPS - v_prev).abs().amax(-1))
                v_prev = dc * FPS
                hit = ((dc - d).abs() > 1e-7).any(-1)
                if A.start_ramp_vel > 0:                                   # ramp target (or hold q0 when refused) overrides
                    rt = q0 + (a0 - q0) * ((j + 1) / ramp_n.clamp(min=1).float()).clamp(max=1.0).unsqueeze(-1)
                    rt = torch.where(rejected.unsqueeze(-1), q0, rt)
                    dc = torch.where(active.unsqueeze(-1), dc, rt - prev)
                    v_prev = torch.where(active.unsqueeze(-1), v_prev, dc * FPS)
                    hit = hit & active
                    ho_step = torch.where(first, dc.abs().amax(-1), ho_step)
                    after = active & (j >= ramp_n) & (j < ramp_n + 30)
                    ho_vel30 = torch.where(after, torch.maximum(ho_vel30, dc.abs().amax(-1) * FPS), ho_vel30)
                n_clip += hit.float()
                streak = torch.where(hit, streak + 1, torch.zeros_like(streak))
                max_streak = torch.maximum(max_streak, streak)
                dmax["raw"] = torch.maximum(dmax["raw"], (raw[:, :14] - prev_raw).abs().amax(-1))
                dmax["target"] = torch.maximum(dmax["target"], dc.abs().amax(-1))
                prev, prev_raw = prev + dc, raw[:, :14].clone()
                lg = torch.nan_to_num((c - prev).abs().amax(-1))
                lag.append(lg if A.start_ramp_vel <= 0 else torch.where(active, lg, torch.zeros_like(lg)))
                U.ext = prev
                if D == 16 and raw.shape[1] == 16:
                    head_act.append(raw[0, 14:16].tolist())
                    if ep is None:                                        # closed: the neck follows the policy, camera moves with it
                        U.set_head_target(raw[:, 14:16])
            qm = U.robot.data.joint_pos[:, U.pidx]
            if q_meas_prev is not None:
                dq = torch.nan_to_num(qm - q_meas_prev)
                dmax["measured"] = torch.maximum(dmax["measured"], dq.abs().amax(-1))
                if v_meas_prev is not None:                               # jerkiness: change of measured velocity per step [rad/s]
                    dmax["measured_dv"] = torch.maximum(dmax["measured_dv"], ((dq - v_meas_prev) * FPS).abs().amax(-1))
                    st_seg = (j < ramp_n + 30).long()                       # 1 = start (ramp + first 30 policy steps), 0 = pour
                    for key, x in (("vel", dq.abs().amax(-1) * FPS), ("acc", ((dq - v_meas_prev) * FPS * FPS).abs().amax(-1))):
                        cur = seg[key].gather(1, (1 - st_seg).unsqueeze(1)).squeeze(1)
                        seg[key].scatter_(1, (1 - st_seg).unsqueeze(1), torch.maximum(cur, x).unsqueeze(1))
                v_meas_prev = dq
            q_meas_prev = qm.clone()
        env.step(zero)
        if A.colors and k < 2:                                            # the renderer overwrites shape colors on its first render
            U.paint()
        nan |= ~torch.isfinite(U.robot.data.joint_pos).all(-1)
        if recd is not None:                                              # env-local, cup quats wxyz (kit_tilt_render format)
            o = U.scene.env_origins
            recd["q_all"].append(U.robot.data.joint_pos.cpu().numpy())
            for key, obj in (("cup_r", U.cup), ("cup_l", U.rcv)):
                recd[key].append(torch.cat([obj.data.root_pos_w - o, obj.data.root_quat_w], -1).cpu().numpy())
            recd["beads"].append((U.pbeads.data.object_pos_w - o.unsqueeze(1)).cpu().numpy())
        if A.trace:
            trace_step(U, tr)
        if A.mode == "closed" or A.video:                               # the head camera exists
            U.mount_head_cam(T_LC)
        if vids:
            frames = {cam: U.scene[f"{cam}_cam"].data.output["rgb"][..., :3].contiguous().cpu() for cam in ("front", "head")}
            for (cam, e), v in vids.items():
                v.add(frames[cam][e])
        if k % 300 == 0:
            s = U._stat
            print(f"{TAG} {name} step {k}/{n_pre + n_run} {time.monotonic() - t0:.0f} s · rcv {float(s['n_in'].mean()):.1f} "
                  f"src {float(s['n_src'].mean()):.1f} lost {float(s['n_lost'].mean()):.1f}", flush=True)
    if A.trace:
        st = U._bead_stats()
        p, R = U._cup_true(U.rcv)
        tr["bead_in_rcv_frame"] = [torch.einsum("nji,nkj->nki", R, st["beads"] - p.unsqueeze(1)).cpu().numpy()]
        for k in ("in_rcv", "in_src", "lost"):
            tr[k] = [st[k].cpu().numpy()]
        np.savez_compressed(out / f"{name}_trace.npz", n_pre=n_pre, bank_row=U._row.cpu().numpy(),
                            **{k: np.stack(v) for k, v in tr.items()})
    for v in vids.values():
        v.close()
    tin = {sd: torch.cat([U._T_in[sd][:, :3, 3] * 1e3, U._T_in[sd][:, :3, 2]], -1).round(decimals=3).tolist() for sd in "rl"}  # bank grasp
    s = U._stat
    ok = ~U._dropped & ~U._rcv_fell                                       # env rule: in_frac >= 1.0 and neither at the end
    rows = [{"mode": A.mode, "ckpt": tag, "seed": seed, "env": i, "episode": -1 if ep is None else ep,
             "n_in_rcv": int(s["n_in"][i]), "n_in_src": int(s["n_src"][i]), "n_lost": int(s["n_lost"][i]),
             "beads_total": BEADS, "bead_d_mm": BEAD_D * 1e3, "success": int(bool(ok[i]) and int(s["n_in"][i]) >= BEADS),
             "receiver_upright": int(not bool(U._rcv_fell[i])), "receiver_fell_any": int(bool(U.fell[i])),
             "source_cup_slipped": int(bool(U.slip[i])), "bank_row": int(U._row[i]),
             "phys_err": int(bool(nan[i])), "attach": A.attach, "src_off": off_str(A.src_off, i), "rcv_off": off_str(A.rcv_off, i),
             **{f"tin_{sd}_{k}": v for sd in "rl" for k, v in zip(("x_mm", "y_mm", "z_mm", "ax", "ay", "az"), tin[sd][i])}}
            for i in range(N)]
    deg = {k: (torch.rad2deg(v)).cpu().numpy() for k, v in dmax.items()}
    for i, r in enumerate(rows):
        r.update({"clip_steps": int(n_clip[i]), "clip_max_streak": int(max_streak[i]), "max_dq_raw_deg": round(float(deg["raw"][i]), 2),
                  "max_dq_target_deg": round(float(deg["target"][i]), 2), "max_dq_measured_deg": round(float(deg["measured"][i]), 2),
                  "max_dv_measured_deg_s": round(float(deg["measured_dv"][i]), 1),
                  # 30 Hz arm-joint velocity and acceleration maxima (velocity = step change x 30, accel = velocity change x 30)
                  "max_vel_measured_deg_s": round(float(deg["measured"][i]) * FPS, 1), "max_acc_measured_deg_s2": round(float(deg["measured_dv"][i]) * FPS, 0),
                  "max_vel_target_deg_s": round(float(deg["target"][i]) * FPS, 1), "max_acc_target_deg_s2": round(float(deg["target_dv"][i]) * FPS, 0)})
    sd = {k: torch.rad2deg(v).cpu().numpy() for k, v in seg.items()}
    for i, r in enumerate(rows):
        r.update({"ramp_steps": int(ramp_n[i]), "ramp_rejected": int(bool(rejected[i])),
                  "handover_gap_rad": round(float(handover[i]), 4) if bool(torch.isfinite(handover[i])) else "",
                  "handover_step_rad": round(float(ho_step[i]), 4) if bool(torch.isfinite(ho_step[i])) else "",
                  "handover_vel30_max_rad_s": round(float(ho_vel30[i]), 3),
                  "start_vel_max_deg_s": round(float(sd["vel"][i, 0]), 1), "start_acc_max_deg_s2": round(float(sd["acc"][i, 0]), 0),
                  "pour_vel_max_deg_s": round(float(sd["vel"][i, 1]), 1), "pour_acc_max_deg_s2": round(float(sd["acc"][i, 1]), 0)})
    if lag:
        L = torch.stack(lag)                                              # (steps, N) rad
        lag_max, lag_p95 = L.amax(0).cpu().numpy(), torch.quantile(L, 0.95, dim=0).cpu().numpy()
        for i, r in enumerate(rows):
            r.update({"lag_max_rad": round(float(lag_max[i]), 4), "lag_p95_rad": round(float(lag_p95[i]), 4)})
    if recd is not None:
        save_records(out, name, U, rows, recd)
    info = {"name": name, "steps": n_pre + n_run, "max_vel": A.max_vel, "n_action_steps": nas, "temporal_ensemble": A.temporal_ensemble,
            "clip_steps_mean": float(n_clip.mean()), "clip_frac_of_policy_steps": float(n_clip.mean()) / max(1, n_run),
            "max_dq_deg_env_median": {k: float(np.median(v)) for k, v in deg.items()}, "wall_s": round(time.monotonic() - t0, 1), "gpu_mib": gpu_mib(),
            "start_err_rad_gt005": start_err, "hand_r_q_at_start": [round(x, 2) for x in hand_q], "src_at_start": src0, "state_dim": D, "head_fk_err_mm_deg": fk_err,
            "first_action_minus_state_deg_env0": jump[0].tolist() if jump is not None else [],
            "first_action_jump_deg_max_mean_env": float(np.abs(jump).max(1).mean()) if jump is not None else -1, "head_start_enc_deg": np.degrees(h0).round(2).tolist(),
            "head_act_env0_enc_deg_first_last": np.degrees(np.array(head_act)[[0, -1]]).round(1).tolist() if head_act else [], "n_phys_err": int(nan.sum()), "env0_n_in": rows[0]["n_in_rcv"], "env0_success": rows[0]["success"]}
    if ep is not None:
        info["rec_state0_minus_tilt_now"] = np.round(rec_s[0, :14] - np.array(TILT_NOW), 3).tolist()
    print(f"{TAG} {json.dumps(info)} · rcv mean {np.mean([r['n_in_rcv'] for r in rows]):.2f}/{BEADS}", flush=True)
    return rows, info


def save_records(out: Path, name: str, U, rows: list[dict], recd: dict) -> None:
    """Kit RTX replay input (hdgp scripts/tools/tilt_newton/kit_tilt_render.py --run): per chosen env a folder with
    state_full.npz (joint_names, q_all), run.npz (t, cup_r, cup_l: pos + quat wxyz, env-local) and beads_track.npz (beads).
    States are recorded per 30 Hz policy step and written twice (60 Hz, the renderer's assumed rate; --stride 2 = 30 fps)."""
    ok = [r["env"] for r in rows if r["success"]][:8]
    fail = sorted((r for r in rows if not r["success"] and not r["phys_err"]), key=lambda r: -r["n_in_rcv"])
    pick = ok + [r["env"] for r in fail[:2]] + [r["env"] for r in fail if r["n_in_rcv"] == 0][:2]
    if A.record == 2:   # 11.21 user: typical failure videos too -> keep every env, choose after the run
        pick = [r["env"] for r in rows if not r["phys_err"]]
    arr = {k: np.repeat(np.stack(v), 2, axis=0) for k, v in recd.items()}
    jn = np.array(list(U.robot.data.joint_names))
    base = name[: -len("_env0")]
    for e in dict.fromkeys(pick):
        r = rows[e]
        d = out / "record" / f"{'OK' if r['success'] else 'FAIL'}_{base}_env{e}_{r['n_in_rcv']}of20"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "state_full.npz", joint_names=jn, q_all=arr["q_all"][:, e])
        np.savez_compressed(d / "run.npz", t=np.arange(len(arr["cup_r"])) / 60.0, cup_r=arr["cup_r"][:, e], cup_l=arr["cup_l"][:, e])
        np.savez_compressed(d / "beads_track.npz", beads=arr["beads"][:, e])
        (d / "meta.json").write_text(json.dumps({**r, "rate_hz": 60, "frames_repeated": 2, "src_usd": U.cfg.src_usd,
                                                 "rcv_usd": U.cfg.rcv_usd, "colors_sRGB": COLORS}, default=str, indent=1))
    print(f"{TAG} records: {len(dict.fromkeys(pick))} envs -> {out / 'record'}", flush=True)


def parse_range(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",")]


def off_str(spec: str, i: int) -> str:
    e = [x for x in spec.split(";") if x.strip()]
    return e[i % len(e)] if e else ""


def summarize(rows: list[dict]) -> dict:
    def stats(rs):
        x = np.array([r["n_in_rcv"] for r in rs], float)
        return {"n": len(rs), "rcv_mean": round(x.mean(), 3), "rcv_std_env": round(x.std(), 3),
                "success": round(np.mean([r["success"] for r in rs]), 3), "lost_mean": round(np.mean([r["n_lost"] for r in rs]), 3),
                "src_mean": round(np.mean([r["n_in_src"] for r in rs]), 3)}
    out = {"all": stats(rows), "no_phys_err": stats([r for r in rows if not r["phys_err"]] or rows)}
    for key in ("seed", "episode", "src_off", "rcv_off"):
        g = {v: stats([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
        out[f"by_{key}"] = g
        m = [v["rcv_mean"] for v in g.values()]
        out[f"{key}_spread_rcv"] = [min(m), max(m)]
    return out


def write_readme(out: Path, summary: dict, rows: list[dict]) -> None:
    """Plain conditions + results + which recorded env videos succeeded (env rule: all beads in the receiver)."""
    c, r = summary["conditions"], summary["result"]
    vid = sorted({(int(x.name.split("_env")[1].split("_")[0]), x.name.split("_env")[0]) for x in out.glob("*_env*_front.mp4")})
    ok = {(int(x["env"]), x["mode"], x["seed"], x["episode"]): x for x in rows}
    lines = [f"# ACT tilt sim eval: {summary['mode']}{' (demo replay)' if summary['replay_demo'] else ''}", "",
             f"- physics: {c['physics']}, task {c['task']}, hdgp {c['hdgp_head']}",
             f"- ckpt: {c['ckpt']} (step {c['ckpt_step']}, md5 {c['ckpt_md5']}), state/action dim {c.get('state_dim')}",
             f"- beads: {c['beads']} x {c['bead_d_m'] * 1e3:.0f} mm, jitter {c['bead_jitter_mm']} mm; envs {c['num_envs']}; seeds {c['seeds']}; episodes {c['episodes']}",
             f"- cups: {c['cups']}",
             f"- start: {c['start']} (move {c['move_s']} s + settle {c['settle_s']} s); camera: {c['camera']}; colors {c['colors']}; holder cups {c['holder_cups']}",
             f"- success rule: {c['success_rule']}", "",
             f"## Result: received {r['all']['rcv_mean']:.2f}/{c['beads']} mean, success {r['all']['success']:.3f}, "
             f"lost {r['all']['lost_mean']:.2f}, left in source {r['all']['src_mean']:.2f} (n {r['all']['n']}; without phys_err "
             f"{r['no_phys_err']['rcv_mean']:.2f}, n {r['no_phys_err']['n']})",
             f"- by seed: {json.dumps({k: v['rcv_mean'] for k, v in r['by_seed'].items()})}",
             f"- by episode: {json.dumps({k: v['rcv_mean'] for k, v in r['by_episode'].items()})}", "", "## Videos (front + head per env)"]
    for e, stem in vid:
        hit = [x for (ee, _, sd, ep), x in ok.items() if ee == e and f"seed{sd}" in stem and (ep == -1 or f"ep{ep}_" in stem)]
        x = hit[0] if hit else None
        lines.append(f"- {stem}_env{e}_*.mp4: " + (f"{'SUCCESS' if x['success'] else 'FAIL'} {x['n_in_rcv']}/{x['beads_total']} "
                                                    f"(bank row {x['bank_row']})" if x else "?"))
    (out / "README.md").write_text("\n".join(lines) + "\n")


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    if A.temporal_ensemble != 0:
        check_ensembler()
    if A.replay and A.mode != "open":
        raise SystemExit("--replay is an open-mode baseline")
    seeds = parse_range(A.seeds)
    eps = [int(e) for e in A.episodes.split(",")] if A.mode == "open" else [None]
    tag = "demo" if A.replay else Path(A.ckpt).parent.name
    out = Path(A.out or Path.home() / f"rl_ws/il_runs/act_tilt_sim/{datetime.now():%Y%m%d_%H%M}_{A.mode}{'_demo' if A.replay else ''}")
    out.mkdir(parents=True, exist_ok=True)
    cli = PolicyClient()                                                  # before the env: the server waits 60 s for us
    names = cli.hello.get("state_names")
    if cli.hello["state_dim"] == 16 and names and [str(n) for n in names[14:]] != ["head_pan", "head_tilt"]:
        raise SystemExit(f"{TAG} 16-dim state names end with {names[14:]}, expected head_pan, head_tilt")

    cfg, _ = resolve_task_config("open-rh_r_tilt", "rl_games_cfg_entry_point")
    cfg.scene.num_envs = A.num_envs or (16 if A.mode == "open" else 64)
    if A.bank:
        cfg.tilt_bank_path = A.bank
    cfg.ctrl_ticks = 2                                                    # env step = 30 Hz policy step = 2 x 60 Hz ticks
    cfg.bead_d, cfg.n_beads = BEAD_D, BEADS
    cfg.episode_length_s = 1e4
    if not A.holder_cups:
        cfg.holder_cup_usd = ""
    sim_app.start_physics(app_launcher, cfg)
    gym.register(id="act_tilt_sim_eval", entry_point=ActTiltEvalEnv, disable_env_checker=True)
    env = gym.make("act_tilt_sim_eval", cfg=cfg)
    U = env.unwrapped
    jn = list(U.robot.data.joint_names)
    print(f"{TAG} policy joints -> sim {[jn[i] for i in U.pidx.tolist()]} · step_dt {U.step_dt:.4f} · envs {U.num_envs}", flush=True)
    if abs(float(U.step_dt) - 1.0 / FPS) > 1e-6:
        raise SystemExit(f"{TAG} env step {U.step_dt} != 1/{FPS}")

    rows, infos, t0 = [], [], time.monotonic()
    for seed in seeds:
        for ep in eps:
            r, i = rollout(env, U, cli, out, tag, seed, ep)
            rows += r
            infos.append(i)
            with open(out / "envs.csv", "w", newline="") as f:          # rewritten each rollout: partial runs keep data
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    hdgp_head = subprocess.run(["git", "-C", str(HDGP), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ck = Path(A.ckpt)
    summary = {
        "mode": A.mode, "replay_demo": A.replay, "result": summarize(rows), "rollouts": infos,
        "conditions": {"ckpt": str(ck), "ckpt_md5": md5(ck / "model.safetensors"), "ckpt_step": ck.parent.name,
                       "bead_d_m": BEAD_D, "beads": BEADS, "state_dim": int(cli.hello["state_dim"]),
                       "cups": (f"rigid to the palms, T_in = {A.tin_json or 'bank'} + offsets src '{A.src_off}' rcv '{A.rcv_off}'" if A.attach
                                else "grasped by the fingers from a random rcg04 bank row per env (env reset)"),
                       "colors": A.colors, "holder_cups": A.holder_cups, "closed_start": A.closed_start, "bead_jitter_mm": A.bead_jitter_mm, "num_envs": U.num_envs,
                       "seeds": seeds, "episodes": eps, "hdgp_head": hdgp_head, "task": "open-rh_r_tilt (subclass)",
                       "src_usd": cfg.src_usd, "rcv_usd": cfg.rcv_usd, "bank": cfg.tilt_bank_path,
                       "camera": {"file": A.headcam, "pose": A.cam_pose, "renderer": "NewtonWarpRenderer"},
                       "start": "recorded state[0]" if A.mode == "open" else "tilt_now", "move_s": MOVE_S, "settle_s": SETTLE_S,
                       "hold_s": A.hold_s, "closed_s": A.closed_s, "max_s": A.max_s, "policy_hz": FPS,
                       "n_action_steps": A.n_action_steps or cli.hello["n_action_steps"], "physics": "Newton (Isaac Lab 3)",
                       "max_vel_rad_s": A.max_vel, "max_acc_rad_s2": A.max_acc,
                       "start_ramp_vel": A.start_ramp_vel, "max_ramp_gap": A.max_ramp_gap, "ramp_reset": A.ramp_reset,
                       "handover_frames": A.handover_frames, "temporal_ensemble": A.temporal_ensemble,
                       "success_rule": "n_in_rcv == beads and not dropped and receiver not fallen at the end (env success_in_frac 1.0)"},
        "wall_s": round(time.monotonic() - t0, 1), "gpu_mib_max": max(i["gpu_mib"] for i in infos)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_readme(out, summary, rows)
    print(f"{TAG} {json.dumps(summary['result']['all'])} · {out}", flush=True)
    cli.close()
    env.close()


if __name__ == "__main__":
    main()
    app_launcher.close()
