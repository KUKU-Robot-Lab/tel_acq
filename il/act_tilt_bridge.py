#!/usr/bin/env python3
"""Run the ACT tilt policy on the real robot (system python3 + rclpy; 5090).

Starts act_tilt_server.py in the lerobot venv, then at 30 Hz: latest head JPEG + arm joints -> policy ->
14 absolute arm targets (l_aj_1..7, r_aj_1..7) clipped to the profile limits and to --max-vel, published to
/policy_control/joint_target for the pd nodes. Hands are not commanded (pd holds the grasp). The end is
always an episode stop per arm (abort on error) so pd holds the last setpoint.
A 16-dim checkpoint (arms + head_pan, head_tilt) also drives the neck: head state from /head/joint_states (URDF rad),
targets to /head/target_stream (sim2real head_joint_publisher stream mode, encoder deg). When the stream stops the driver
holds the last goal after 0.5 s (sim2real scripts/head_motion.py STREAM_STALE_S).

Dry run (default): full input + inference loop, publishes nothing, prints a summary each second.
    python3 il/act_tilt_bridge.py --ckpt <run>/checkpoints/050000/pretrained_model
Real robot (user approval each time):
    python3 il/act_tilt_bridge.py --ckpt <run>/checkpoints/050000/pretrained_model --execute
Self-check of the pure logic: python3 il/act_tilt_bridge.py --self-check
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = [f"{s}_aj_{i}" for s in ("l", "r") for i in range(1, 8)]                     # published, canonical
MEAS = [f"openarm_{s}_joint{i}" for s in ("left", "right") for i in range(1, 8)]     # policy state/action order
SIDES = ["left", "right"]
TOPIC = "/policy_control/joint_target"
EPISODE_TOPIC_SIDE = "/policy_control/{side}/episode"
PD_STATUS = "/policy_control/status/pd_{side}"
PD_NODE = "pd_node"
CAM_TOPIC = "/camera/camera/color/image_raw/compressed"
H, W = 480, 848
DT = 1.0 / 30
MAX_AGE_S = 0.2
STALE_HOLD_S = 0.1                      # how long an age over MAX_AGE_S may last
HARD_AGE_S = 0.3                        # any single age over this aborts
MAX_STAMP_AGE_S = 0.5     # camera header.stamp vs node clock
MAX_VEL_CLIP_FRAMES = 15  # consecutive frames held back by --max-vel
HEAD_RAMP_DEG_S = 20.0    # neck speed during the start ramp (a path F start can be 20-30 deg off)
HANDOVER_FRAMES = 10      # after the start ramp the arm speed cap grows --ramp-vel -> --max-vel over these frames (sim 11.20: else 0.25 -> 1.0 rad/s in one frame)
CAM_SIZES = ((720, 1280), (480, 848))
INFER_TIMEOUT_S = 0.5
SUB_STABLE_N, SUB_STABLE_DT = 5, 0.05   # replay_to_pd.py:41
MEAS_FRESH_S = 0.5                      # replay_to_pd.py:42
STOP_WAIT_S = 1.0                       # replay_to_pd.py:43
PROFILE = Path.home() / "rl_ws/robot_control/src/robot_control/profiles/openarm_rh56f1.yaml"
HEAD = ["head_pan", "head_tilt"]                   # policy names: motion_acq encoder deg in rad (sidecar.py:87-88)
HEAD_JOINTS = ["head_j_pan", "head_j_tilt"]        # /head/joint_states names (sim2real head_joint_publisher.py:49)
HEAD_STATE_TOPIC, HEAD_CMD_TOPIC = "/head/joint_states", "/head/target_stream"
HEAD_URDF_SIGN = np.array([-1.0, 1.0])             # URDF = sign * encoder (sim2real head_fk_chain.py:112-113)
STATION = HERE.parent / "configs/stations/arm4090.yaml"


def load_limits(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) in NAMES order; refuses unless l_aj_i/r_aj_i map to openarm_*_jointi with sign +1."""
    import yaml
    rows = {j["canonical"]: j for j in yaml.safe_load(path.read_text())["joints"]}
    for n, m in zip(NAMES, MEAS):
        if n not in rows or rows[n]["source"] != m or rows[n]["sign"] != 1:
            raise SystemExit(f"{path}: {n} is not {m} with sign +1: {rows.get(n)}")
    return (np.array([rows[n]["lower"] for n in NAMES], float), np.array([rows[n]["upper"] for n in NAMES], float))


def limit_step(raw: np.ndarray, prev: np.ndarray, lo: np.ndarray, hi: np.ndarray,
               max_step: float) -> tuple[np.ndarray, bool, bool]:
    """Clip to joint limits, then move at most max_step per joint from prev.
    Returns (target, limit_clipped, velocity_clipped)."""
    c = np.clip(raw, lo, hi)
    d = c - prev
    dc = np.clip(d, -max_step, max_step)
    return prev + dc, bool((c != raw).any()), bool((dc != d).any())


def guard(target: np.ndarray, q: np.ndarray, n_vel: int, vel_clipped: bool, max_err: float, check_err: bool) -> int:
    """Raise when the target runs away from the arm or --max-vel holds it back too long; returns the new streak."""
    err = float(np.abs(target - q).max())
    if check_err and err > max_err:
        raise RuntimeError(f"max|target - measured| {err:.3f} rad > --max-track-err {max_err}")
    n_vel = n_vel + 1 if vel_clipped else 0
    if n_vel > MAX_VEL_CLIP_FRAMES:
        raise RuntimeError(f"--max-vel clip active for {n_vel} consecutive frames")
    return n_vel


def check_hello(h: dict) -> int:
    """State/action dim: 14 (arms) or 16 (arms + head_pan, head_tilt; names must come from the dataset meta)."""
    f, n = h.get("input_features", {}), h.get("state_dim")
    ok = (set(f) == {"observation.images.head", "observation.state"} and f["observation.images.head"] == [3, H, W]
          and n in (14, 16) and h.get("action_dim") == n)
    want = ([f"{m}.pos" for m in MEAS] + HEAD)[:n] if ok else None
    for k in ("state_names", "action_names"):   # a 14-dim ckpt trained elsewhere has no names here (as before)
        ok = ok and (h.get(k) == want or (n == 14 and h.get(k) is None))
    if not ok:
        raise RuntimeError(f"checkpoint does not match act_tilt (head (3,{H},{W}), state/action 14 or 16 named "
                           f"arms + {HEAD}): {h}")
    return n


def check_start_gap(raw0: np.ndarray, meas: np.ndarray, tol: float, what: str = "rad (--max-start-gap)",
                    names: list = NAMES) -> float:
    gap = float(np.abs(raw0 - meas).max())
    if gap > tol:
        raise RuntimeError(f"first policy target is {gap:.3f} {what} {tol} from the reference pose ({worst(raw0, meas, names)})")
    return gap


def worst(a: np.ndarray, b: np.ndarray, names: list, k: int = 3, scale: float = 1.0) -> str:
    """The k largest |a - b| with joint names, e.g. "r_aj_5 0.528, r_aj_6 0.311" (11.20 s2r:deploy: which joint)."""
    d = np.abs(a - b) * scale
    return ", ".join(f"{names[i]} {d[i]:.3f}" for i in np.argsort(-d)[:k])


def ramp_targets(q0: np.ndarray, a0: np.ndarray, vel: float, dt: float, max_gap: float, max_s: float = 1.0) -> list:
    """Straight line from the measured arm pose q0 to the first policy target a0 at <= vel rad/s, ending at a0.
    11.20 s2r:deploy/user: slow start ramp instead of a 0.2 rad first step (ensembled first target)."""
    gap = float(np.abs(a0 - q0).max())
    if gap > max_gap:
        raise RuntimeError(f"first action is {gap:.3f} rad from the measured pose > --max-ramp-gap {max_gap} "
                           f"({worst(a0, q0, NAMES)})")
    n = max(1, int(np.ceil(gap / (vel * dt) - 1e-9)))
    if n * dt > max_s + 1e-9:
        raise RuntimeError(f"start ramp would take {n * dt:.2f} s > {max_s} s (gap {gap:.3f} rad at {vel} rad/s)")
    return [q0 + (a0 - q0) * (i / n) for i in range(1, n + 1)]


# s2r head driver stream limits (head_camset_rh56f1_h2048.yaml, 11.20 s2r:deploy): pan [-45, 45], tilt [-2, 82] deg, 60 deg/s
DRIVER_HEAD_LO_DEG, DRIVER_HEAD_HI_DEG = (-45.0, -2.0), (45.0, 82.0)


def head_window(station: Path = STATION) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) rad of [pan, tilt]: the motion_acq head window the demonstrations were recorded in."""
    sys.path.insert(0, str(HERE.parent / "src"))
    from motion_acq.head.config import load_head_config
    c = load_head_config(station, allow_fake_default=False)
    lo = np.maximum([c.pan_window[0], c.tilt_window[0]], DRIVER_HEAD_LO_DEG)  # the s2r head driver clips beyond its range
    hi = np.minimum([c.pan_window[1], c.tilt_window[1]], DRIVER_HEAD_HI_DEG)
    return np.deg2rad(lo), np.deg2rad(hi)


def head_from_js(urdf_rad) -> np.ndarray:
    """/head/joint_states (URDF rad) -> policy head (encoder rad, = motion_acq deg2rad of the same ticks)."""
    return HEAD_URDF_SIGN * np.asarray(urdf_rad, float)


def head_stream_body(seq: int, head_rad: np.ndarray) -> str:
    """policy head target (encoder rad) -> /head/target_stream JSON, encoder deg (sim2real head_motion.py:187)."""
    pan, tilt = (round(float(v), 3) for v in np.rad2deg(head_rad))
    return json.dumps({"seq": int(seq), "pan_deg": pan, "tilt_deg": tilt})


# Handshake helpers: minimal copies of replay_to_pd.py:208-243 (not imported, sim2real is not on this path).
def pd_sides_seen(names: set[str], sides) -> dict:
    out = {}
    for n in (x.lstrip("/") for x in names):
        if n == PD_NODE:
            out[n] = set(sides)
        elif n.startswith(f"{PD_NODE}_poll_"):
            out[n] = set(n[len(f"{PD_NODE}_poll_"):].split("_")) & set(sides)
        elif n.startswith(f"{PD_NODE}_") and n[len(PD_NODE) + 1:] in sides:
            out[n] = {n[len(PD_NODE) + 1:]}
    return {n: c for n, c in out.items() if c}


def missing_pd(names: set[str], sides) -> list[str]:
    seen = set().union(*pd_sides_seen(names, sides).values()) if names else set()
    return [s for s in sides if s not in seen]


def need_subs(names: set[str], sides, min_subs: int) -> int:
    return max(min_subs, len(pd_sides_seen(names, sides)))


def wait_stable(ok, spin, n: int, timeout: float, clock=time.monotonic) -> bool:
    t0, streak = clock(), 0
    while streak < n:
        if clock() - t0 >= timeout:
            return False
        spin()
        streak = streak + 1 if ok() else 0
    return True


def episode_id() -> int:  # replay_to_pd.py:425
    return 900_000_000 + (time.time_ns() // 1_000_000) % 99_000_000


def _target_of(text: str):  # replay_to_pd.py:431
    try:
        return json.loads(text).get("target")
    except ValueError:
        return None


def _self_check() -> None:
    gap = np.zeros(14)
    gap[11] = 0.528
    assert worst(gap, np.zeros(14), NAMES, 1) == "r_aj_5 0.528"
    try:
        ramp_targets(np.zeros(14), gap, 0.25, 1 / 30, 0.25)
        raise AssertionError("ramp should refuse 0.528")
    except RuntimeError as e:
        assert "r_aj_5 0.528" in str(e), e
    t = [10.0]
    fr = Freshness(lambda: t[0])
    fr(9.79, 9.9)                                        # one 0.21 s blip passes
    t[0] = 10.05
    fr(10.0, 10.0)                                       # fresh again -> resets
    for now in (10.1, 10.14, 10.18):
        t[0] = now
        fr(now - 0.25, now)                              # stale for 0.08 s: still allowed
    try:
        t[0] = 10.25
        fr(10.0, 10.25)
        raise AssertionError("stale > 0.1 s should abort")
    except RuntimeError:
        pass
    try:
        Freshness(lambda: 10.0)(9.65, 10.0)
        raise AssertionError("age > 0.3 s should abort")
    except RuntimeError:
        pass
    r = ramp_targets(np.zeros(14), np.full(14, 0.2), 0.25, 1 / 30, 0.25)
    assert len(r) == 24 and np.allclose(r[-1], 0.2) and np.abs(np.diff([np.zeros(14)] + r, axis=0)).max() <= 0.25 / 30 + 1e-9
    for bad in ((0.3, 0.25), (0.2, 0.1)):                                   # too far / too slow to fit in 1 s
        try:
            ramp_targets(np.zeros(14), np.full(14, bad[0]), bad[1], 1 / 30, 0.25)
            raise AssertionError("ramp should refuse")
        except RuntimeError:
            pass
    lo, hi = load_limits(PROFILE)
    assert NAMES[0] == "l_aj_1" and NAMES[7] == "r_aj_1" and MEAS[7] == "openarm_right_joint1"
    assert lo[0] == -3.49066 and hi[7] == 3.49066 and lo[10] == 0.0  # l_aj_1, r_aj_1, r_aj_4 from the profile
    prev = np.zeros(14)
    t, lc, vc = limit_step(np.full(14, 0.01), prev, lo, hi, 0.05)
    assert not lc and not vc and np.allclose(t, 0.01)
    t, lc, vc = limit_step(np.full(14, 0.1), prev, lo, hi, 0.05)     # velocity limit (0.1 is inside every joint range)
    assert vc and not lc and np.allclose(t, 0.05)
    raw = np.zeros(14)
    raw[10] = -0.3                                                   # r_aj_4 below its 0 limit
    t, lc, vc = limit_step(raw, prev, lo, hi, 0.05)
    assert lc and not vc and t[10] == 0.0
    assert check_start_gap(np.full(14, 0.05), prev, 0.1) == 0.05
    refused = [lambda: check_start_gap(np.full(14, 0.2), prev, 0.1),
               lambda: guard(np.full(14, 0.3), prev, 0, False, 0.25, True),
               lambda: guard(prev, prev, MAX_VEL_CLIP_FRAMES, True, 0.25, True),
               lambda: check_hello({"input_features": {"observation.images.head": [3, 480, 640],
                                                       "observation.state": [14]}, "state_dim": 14, "action_dim": 14})]
    names = [f"{m}.pos" for m in MEAS] + HEAD
    h16 = {"input_features": {"observation.images.head": [3, 480, 848], "observation.state": [16]},
           "state_dim": 16, "action_dim": 16, "state_names": names, "action_names": names}
    assert check_hello(h16) == 16
    refused += [lambda: check_hello(h16 | {"action_names": names[:14] + HEAD[::-1]}),
                lambda: check_hello(h16 | {"state_names": None}),
                lambda: check_start_gap(np.array([0.0, 70.0]), np.array([0.0, 58.0]), 10.0, "deg")]   # head, deg
    # head: policy rad -> stream deg -> driver joint_states (URDF rad = sign * encoder) -> policy rad
    x = np.deg2rad([-6.6, 57.7])
    body = json.loads(head_stream_body(3, x))
    assert body == {"seq": 3, "pan_deg": -6.6, "tilt_deg": 57.7}
    js = HEAD_URDF_SIGN * np.deg2rad([body["pan_deg"], body["tilt_deg"]])
    assert js[0] > 0 and np.allclose(head_from_js(js), x)   # encoder pan -6.6 deg is URDF +6.6 deg
    hlo, hhi = head_window()
    assert np.allclose(np.rad2deg(hlo), [-22.9, -2.0]) and np.allclose(np.rad2deg(hhi), [17.1, 82.0])
    hp = np.deg2rad([0.0, 80.0])
    t, lc, vc = limit_step(np.deg2rad([-40.0, 95.0]), hp, hlo, hhi, np.deg2rad(60.0) * DT)
    assert lc and vc and np.allclose(np.rad2deg(t), [-2.0, 82.0])        # window, then 2 deg/frame
    t, lc, vc = limit_step(np.deg2rad([1.0, 81.0]), hp, hlo, hhi, np.deg2rad(60.0) * DT)
    assert not lc and not vc and np.allclose(np.rad2deg(t), [1.0, 81.0])
    for f in refused:
        try:
            f()
            raise AssertionError("not refused")
        except RuntimeError:
            pass
    assert guard(np.full(14, 0.3), prev, 0, True, 0.25, False) == 1                 # no track check before publish
    assert guard(prev, prev, MAX_VEL_CLIP_FRAMES, False, 0.25, True) == 0           # streak resets
    check_hello({"input_features": {"observation.images.head": [3, 480, 848], "observation.state": [14]},
                 "state_dim": 14, "action_dim": 14})
    assert missing_pd({"/pd_node_poll_left", "rosbag"}, SIDES) == ["right"]
    assert missing_pd({"pd_node_poll_left_right"}, SIDES) == [] and need_subs({"pd_node"}, SIDES, 1) == 1
    print("self-check ok")


def launch_server(args, key: str) -> subprocess.Popen:
    env = dict(os.environ, ACT_TILT_AUTHKEY=key)
    # own session: Ctrl+C on the bridge must not kill the server mid-call (that would turn a stop into an abort)
    return subprocess.Popen([args.lerobot_python, str(HERE / "act_tilt_server.py"), "--ckpt", args.ckpt,
                             "--port", str(args.port), "--temporal-ensemble", str(args.temporal_ensemble)],
                            env=env, start_new_session=True)


def connect(args, key: str, proc: subprocess.Popen, stop: threading.Event):
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.server_timeout and not stop.is_set():
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            return Client(("127.0.0.1", args.port), authkey=bytes.fromhex(key))
        except ConnectionRefusedError:
            time.sleep(0.5)
    raise RuntimeError(f"server not ready in {args.server_timeout:g} s (or interrupted)")


def stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.wait(timeout=5)       # it exits by itself once the connection closes
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def call(conn, image: bytes, state: np.ndarray, reset: bool, timeout: float) -> np.ndarray:
    conn.send({"image": image, "state": [float(x) for x in state], "reset": reset})
    if not conn.poll(timeout):
        raise RuntimeError(f"policy reply took > {timeout} s")
    rep = conn.recv()
    if isinstance(rep, dict):
        raise RuntimeError(f"server: {rep.get('error')}")
    a = np.array(rep, float)
    if a.shape != state.shape or not np.isfinite(a).all():
        raise RuntimeError(f"bad action {rep}")
    return a


class Freshness:
    """Input age guard. 11.20 s2r:deploy first run: one 0.21 s blip (p95 0.095 s) ended a 35 s run, so an age over
    MAX_AGE_S must last STALE_HOLD_S before it aborts; any age over HARD_AGE_S aborts at once."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.since = clock, None

    def __call__(self, tq: float, ti: float) -> tuple[float, float]:
        now = self.clock()
        sa, ia = now - tq, now - ti
        msg = f"stale input: state {sa:.3f} s, image {ia:.3f} s"
        if max(sa, ia) > HARD_AGE_S:
            raise RuntimeError(f"{msg} (max {HARD_AGE_S})")
        if max(sa, ia) <= MAX_AGE_S:
            self.since = None
        elif self.since is None:
            self.since = now
        elif now - self.since > STALE_HOLD_S:
            raise RuntimeError(f"{msg} (> {MAX_AGE_S} for {now - self.since:.3f} s)")
        return sa, ia


def _safe(what: str, fn) -> None:
    try:
        fn()
    except Exception as e:  # one failed cleanup step must not skip the others
        print(f"[bridge] cleanup {what} failed: {type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt")
    ap.add_argument("--execute", action="store_true", help="publish to the pd nodes (robot moves; user approval)")
    ap.add_argument("--max-s", type=float, default=40.0, help="(0, 120]")
    ap.add_argument("--max-start-gap", type=float, default=0.10, help="rad, any joint, first policy target after the start ramp vs the ramp end, (0, 0.3]")
    ap.add_argument("--ramp-vel", type=float, default=0.25, help="rad/s of the start ramp to the first policy target, (0, 0.5]")
    # 11.20 user: start from wherever the grasp ended (path F) - the demos did not depend on one start pose
    ap.add_argument("--max-ramp-gap", type=float, default=0.6, help="rad, refuse when the first policy target is farther, (0, 1.0]")
    ap.add_argument("--max-ramp-s", type=float, default=3.0, help="s, refuse when the start ramp would take longer, (0, 4]")
    ap.add_argument("--max-vel", type=float, default=1.0, help="rad/s per joint on the published target, (0, 1.5]")
    ap.add_argument("--max-track-err", type=float, default=0.25, help="rad, abort when max|target - measured| exceeds")
    ap.add_argument("--max-head-vel", type=float, default=60.0, help="deg/s per head axis (16-dim ckpt), (0, 60] (the head driver caps at 60)")
    ap.add_argument("--max-head-start-gap", type=float, default=30.0, help="deg, head first action vs measured, (0, 30]")
    ap.add_argument("--temporal-ensemble", type=float, default=0.0,
                    help="ACT temporal ensembling coeff passed to the server (0 = off, e.g. 0.01); smooths chunk-boundary jumps")
    ap.add_argument("--state-topic", default="/pd_state_broadcaster/joint_states", help="or /joint_states")
    ap.add_argument("--lerobot-python", default=str(Path.home() / "lerobot_il/.venv/bin/python"))
    ap.add_argument("--port", type=int, default=6011)
    ap.add_argument("--server-timeout", type=float, default=180.0)
    ap.add_argument("--min-subs", type=int, default=1)
    ap.add_argument("--sub-timeout", type=float, default=3.0)
    ap.add_argument("--profile", type=Path, default=PROFILE)
    ap.add_argument("--log", type=Path, default=None, help="npz dir (default il/_work/act_tilt_runs/<time>/)")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        _self_check()
        return 0
    if not args.ckpt:
        raise SystemExit("--ckpt is required")
    for name, v, top in (("--max-vel", args.max_vel, 1.5), ("--max-start-gap", args.max_start_gap, 0.3),
                         ("--ramp-vel", args.ramp_vel, 0.5), ("--max-ramp-gap", args.max_ramp_gap, 1.0),
                         ("--max-ramp-s", args.max_ramp_s, 4.0),
                         ("--max-s", args.max_s, 120.0), ("--max-track-err", args.max_track_err, 1.0),
                         ("--max-head-vel", args.max_head_vel, 60.0), ("--max-head-start-gap", args.max_head_start_gap, 30.0)):
        if not 0 < v <= top:
            raise SystemExit(f"{name} must be in (0, {top:g}], got {v}")
    if args.ramp_vel > args.max_vel:
        raise SystemExit(f"--ramp-vel {args.ramp_vel} > --max-vel {args.max_vel}")
    lo, hi = load_limits(args.profile)
    log_dir = args.log or HERE / "_work/act_tilt_runs" / time.strftime("%Y%m%d_%H%M%S")

    import cv2
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CompressedImage, JointState
    from std_msgs.msg import String

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    key = secrets.token_bytes(16).hex()
    latest = {"q": None, "img": None, "h": None}   # q, h: (receipt time, array); img: (receipt time, jpeg, stamp ns)
    pd = {s: None for s in SIDES}
    ep_id = episode_id()
    proc = conn = node = ex = spin_th = pub = ep_pubs = hello = prev = head_pub = None
    n_dim = 14
    fresh = Freshness()
    start = {}                             # measured pose + first policy target, saved even if the ramp refuses
    last_jpg, frames = [None], []          # (step, camera JPEG) of every policy query -> policy_input.mp4 after the run
    rec = {k: [] for k in ("t", "q_meas", "action_raw", "target", "img_age", "state_age", "latency")}
    n_pub, error = 0, None

    def inputs():
        if latest["q"] is None or latest["img"] is None:
            raise RuntimeError("no state or image yet")
        (tq, q), (ti, jpg, stamp) = latest["q"], latest["img"]
        if n_dim == 16:                    # head appended; its age counts as the state age (older of the two)
            if latest["h"] is None:
                raise RuntimeError(f"no {HEAD_STATE_TOPIC} yet")
            tq, q = min(tq, latest["h"][0]), np.concatenate([q, latest["h"][1]])
        fresh(tq, ti)
        if stamp and node.get_clock().now().nanoseconds - stamp > MAX_STAMP_AGE_S * 1e9:
            raise RuntimeError(f"camera header.stamp {(node.get_clock().now().nanoseconds - stamp) / 1e9:.3f} s old")
        bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("JPEG decode failed")
        if bgr.shape[:2] not in CAM_SIZES:
            raise RuntimeError(f"camera frame {bgr.shape[1]}x{bgr.shape[0]}, expected 1280x720 or 848x480")
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
        last_jpg[0] = jpg
        return q, rgb.tobytes(), tq, ti

    def send(k, q, qd):
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = f"{ep_id}:{k}"
        msg.name, msg.position, msg.velocity, msg.effort = list(NAMES), q.tolist(), qd.tolist(), [0.0] * len(q)
        pub.publish(msg)

    def finish():
        """stop (or abort) per arm, then up to STOP_WAIT_S / 0.5 s until both pd report the internal hold."""
        name = "abort" if error else "stop"
        reasons = [f"act_tilt_bridge: {error}" if error else "act_tilt_bridge done"]
        extra = {} if error else {"object_anchor": None, "home_q": {}}
        text = json.dumps({"episode": ep_id, "event": name, **extra, "reasons": reasons, "t_ns": time.time_ns()})
        for p in ep_pubs:
            p.publish(String(data=text))
        t1 = time.monotonic()
        while time.monotonic() - t1 < (0.5 if error else STOP_WAIT_S) and any(v != "internal" for v in pd.values()):
            if not error:                     # replay_to_pd.py:410-413: keep the last target until pd holds it
                send(n_pub, prev[:14], np.zeros(14))
            time.sleep(DT)
        print(f"[bridge] episode {name} -> pd target {pd!r}")

    def save():
        log_dir.mkdir(parents=True, exist_ok=True)
        np.savez(log_dir / "act_tilt_run.npz", **{k: np.array(v) for k, v in rec.items()},
                 names=np.array(NAMES + HEAD[: n_dim - 14]),
                 executed=args.execute, hello=json.dumps(hello), error=str(error or ""),
                 video_steps=np.array([k for k, _ in frames], dtype=int),
                 **{f"start_{k}": v for k, v in start.items()})
        print(f"[bridge] {len(rec['t'])} steps, {n_pub} published -> {log_dir / 'act_tilt_run.npz'}")
        # summary.json: the one file the s2r console card reads (11.19 s2r:deploy)
        lat = np.array(rec["latency"], dtype=float)   # already ms
        lat = lat[~np.isnan(lat)]              # ramp steps make no policy call
        both = rec["target"] and len(rec["target"]) == len(rec["q_meas"])
        d = np.abs(np.array(rec["target"]) - np.array(rec["q_meas"])) if both else None
        gap = d[:, :14].max() if both else None
        summary = {"ckpt": str(args.ckpt), "executed": bool(args.execute), "steps": len(rec["t"]), "published": n_pub,
                   "seconds": round(rec["t"][-1] - rec["t"][0], 2) if len(rec["t"]) > 1 else 0.0,
                   "result": "abort" if error else "ok", "error": str(error or ""),
                   "latency_ms": ({"p50": round(float(np.percentile(lat, 50)), 1),
                                   "p95": round(float(np.percentile(lat, 95)), 1),
                                   "max": round(float(lat.max()), 1)} if lat.size else None),
                   "max_target_minus_measured_rad": None if gap is None else round(float(gap), 4),
                   "max_img_age_s": round(float(max(rec["img_age"])), 3) if rec["img_age"] else None,
                   "max_state_age_s": round(float(max(rec["state_age"])), 3) if rec["state_age"] else None,
                   "max_vel": args.max_vel,
                   "start_deg": {k: dict(zip(NAMES + HEAD, np.round(np.rad2deg(v), 1).tolist())) for k, v in start.items()},
                   **({"max_head_target_minus_measured_deg": round(float(np.rad2deg(d[:, 14:].max())), 2) if both else None,
                       "max_head_vel_deg_s": args.max_head_vel} if n_dim == 16 else {})}
        (log_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        if frames:   # after the run, so the 30 Hz loop pays nothing; same decode + resize as the policy input
            # mp4v: avc1 goes to h264_v4l2m2m under the mission shell on 5090 and fails (11.20 runs 141522/141648)
            vw = cv2.VideoWriter(str(log_dir / "policy_input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 1 / DT, (W, H))
            if vw.isOpened():
                for _, jpg in frames:
                    vw.write(cv2.resize(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), (W, H),
                                        interpolation=cv2.INTER_AREA))
                vw.release()
                print(f"[bridge] {len(frames)} policy frames -> {log_dir / 'policy_input.mp4'}")
            else:            # keep the camera JPEGs as they came (no re-encode) so nothing is lost
                d = log_dir / "policy_input_jpg"
                d.mkdir(exist_ok=True)
                for k, jpg in frames:
                    (d / f"{k:05d}.jpg").write_bytes(jpg)
                print(f"[bridge] VideoWriter mp4v failed; {len(frames)} policy frames -> {d}/<step>.jpg")

    try:
        proc = launch_server(args, key)
        conn = connect(args, key, proc, stop)
        if not conn.poll(30.0):
            raise RuntimeError("no hello from the server")
        hello = conn.recv()
        print(f"[bridge] policy {json.dumps(hello)}")
        n_dim = check_hello(hello)
        if n_dim == 16:
            hlo, hhi = head_window()
            print(f"[bridge] head window deg pan {np.rad2deg([hlo[0], hhi[0]])} tilt {np.rad2deg([hlo[1], hhi[1]])}")

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = Node("act_tilt_bridge")

        def on_state(m):
            d = dict(zip(m.name, m.position))
            if all(n in d for n in MEAS):
                latest["q"] = (time.monotonic(), np.array([d[n] for n in MEAS]))

        def on_head(m):
            d = dict(zip(m.name, m.position))
            if all(j in d for j in HEAD_JOINTS):
                latest["h"] = (time.monotonic(), head_from_js([d[j] for j in HEAD_JOINTS]))

        def on_image(m):
            latest["img"] = (time.monotonic(), bytes(m.data), m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec)

        node.create_subscription(JointState, args.state_topic, on_state, qos_profile_sensor_data)
        node.create_subscription(CompressedImage, CAM_TOPIC, on_image, qos_profile_sensor_data)
        if n_dim == 16:
            node.create_subscription(JointState, HEAD_STATE_TOPIC, on_head, qos_profile_sensor_data)
        for s in SIDES:
            node.create_subscription(String, PD_STATUS.format(side=s), lambda m, s=s: pd.update({s: _target_of(m.data)}), 10)
        if args.execute:
            pub = node.create_publisher(JointState, TOPIC, 10)
            latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            ep_pubs = [node.create_publisher(String, EPISODE_TOPIC_SIDE.format(side=s), latched) for s in SIDES]
            if n_dim == 16:
                head_pub = node.create_publisher(String, HEAD_CMD_TOPIC, 10)
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        spin_th = threading.Thread(target=ex.spin, daemon=True)
        spin_th.start()

        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0 and not stop.is_set():
            try:
                inputs()
                break
            except RuntimeError:
                time.sleep(0.05)
        if args.execute:
            def names():
                return {i.node_name for i in node.get_subscriptions_info_by_topic(TOPIC)}

            def ready():
                nm = names()
                return (not missing_pd(nm, SIDES) and pub.get_subscription_count() >= need_subs(nm, SIDES, args.min_subs)
                        and (head_pub is None or head_pub.get_subscription_count() >= 1))

            if not wait_stable(ready, lambda: time.sleep(SUB_STABLE_DT), SUB_STABLE_N, args.sub_timeout):
                raise RuntimeError(f"pd not subscribed: missing {missing_pd(names(), SIDES)}, "
                                   f"subs {pub.get_subscription_count()}, {HEAD_CMD_TOPIC} subs "
                                   f"{head_pub and head_pub.get_subscription_count()} ({args.sub_timeout:g} s)")
            print(f"[bridge] {TOPIC} subscribers: {sorted(names())}")
            t_ok = time.monotonic()           # measurement taken during the wait may be old: need a new one
            while time.monotonic() - t_ok < MEAS_FRESH_S and (latest["q"] is None or latest["q"][0] <= t_ok):
                time.sleep(0.01)
            if latest["q"] is None or latest["q"][0] <= t_ok:
                raise RuntimeError(f"no fresh {args.state_topic} within {MEAS_FRESH_S} s after the pd wait")
        q, img, _, _ = inputs()
        call(conn, img, q, True, 30.0)        # warm-up (CUDA init); the real run resets again
        print(f"[bridge] {'EXECUTE' if args.execute else 'dry run'} ep {ep_id}, {args.max_s:g} s")
        sec = {"lat": [], "ia": [], "sa": [], "err": 0.0, "clip": 0, "resync": 0}
        t_start = t_begin = time.monotonic()   # t_start shifts on resync, t_begin does not
        k = n_vel = 0
        # start ramp (11.20): the first (ensembled) policy target is up to ~0.2 rad from the arm; go there slowly
        # (--ramp-vel) WITHOUT querying the policy, then hand over to the policy loop at that target (no jump).
        q, img, tq, ti = inputs()
        tc = time.perf_counter()
        raw = call(conn, img, q, True, INFER_TIMEOUT_S)
        lat = (time.perf_counter() - tc) * 1000
        sa, ia = fresh(tq, ti)
        q, _, tq, ti = inputs()               # ramp from the pose after the first inference, not before it
        start.update(q_meas=q.copy(), action_raw=raw.copy())
        frames.append((0, last_jpg[0]))
        a0 = np.concatenate([np.clip(raw[:14], lo, hi)] + ([np.clip(raw[14:], hlo, hhi)] if n_dim == 16 else []))
        if n_dim == 16:
            hg = check_start_gap(np.rad2deg(a0[14:]), np.rad2deg(q[14:]), args.max_head_start_gap,
                                 "deg (--max-head-start-gap)", HEAD)
            print(f"[bridge] head start gap {hg:.1f} deg")
        ramp = ramp_targets(q[:14], a0[:14], args.ramp_vel, DT, args.max_ramp_gap, args.max_ramp_s)
        if n_dim == 16:   # the neck needs its own time at HEAD_RAMP_DEG_S: the arm waits at a0 until it is there
            nh = int(np.ceil(float(np.rad2deg(np.abs(a0[14:] - q[14:])).max()) / (min(HEAD_RAMP_DEG_S, args.max_head_vel) * DT)))
            ramp += [a0[:14]] * max(0, nh - len(ramp))
        print(f"[bridge] start ramp {float(np.abs(a0[:14] - q[:14]).max()):.3f} rad in {len(ramp)} steps "
              f"({len(ramp) * DT:.2f} s at <= {args.ramp_vel} rad/s)")
        q_ramp0 = q.copy()
        t_start = time.monotonic()            # schedule from here, else the inference time bursts the first steps
        for i, arm in enumerate(ramp, 1):
            if stop.is_set():
                break
            hstep = np.deg2rad(min(HEAD_RAMP_DEG_S, args.max_head_vel)) * DT * i
            target = arm if n_dim == 14 else np.concatenate([arm, q_ramp0[14:] + np.clip(a0[14:] - q_ramp0[14:], -hstep, hstep)])
            q, _, tq, ti = inputs()
            sa, ia = fresh(tq, ti)
            n_vel = guard(target[:14], q[:14], 0, False, args.max_track_err, n_pub > 0)
            if args.execute:
                send(k, target[:14], (target[:14] - (q_ramp0[:14] if i == 1 else prev[:14])) / DT)
                if head_pub is not None:
                    head_pub.publish(String(data=head_stream_body(k, target[14:])))
                n_pub += 1
            prev = target
            for name, v in zip(rec, (time.monotonic() - t_begin, q, raw, target, ia, sa, lat if i == 1 else np.nan)):
                rec[name].append(v)
            k += 1
            time.sleep(max(0.0, t_start + k * DT - time.monotonic()))
        n_ramp = k
        while not stop.is_set() and time.monotonic() - t_begin < args.max_s:
            q, img, tq, ti = inputs()
            tc = time.perf_counter()
            raw = call(conn, img, q, False, INFER_TIMEOUT_S)
            frames.append((k, last_jpg[0]))
            lat = (time.perf_counter() - tc) * 1000
            sa, ia = fresh(tq, ti)            # again after the reply: inference time counts
            if k == n_ramp:                   # policy hand-over: its next target must sit next to the ramp's end
                print(f"[bridge] hand-over gap {check_start_gap(raw[:14], prev[:14], args.max_start_gap):.3f} rad")
            m = k - n_ramp + 1
            vmax = args.max_vel if m >= HANDOVER_FRAMES else args.ramp_vel + (args.max_vel - args.ramp_vel) * m / HANDOVER_FRAMES
            target, lim_c, vel_c = limit_step(raw[:14], prev[:14], lo, hi, vmax * DT)
            n_vel = guard(target, q[:14], n_vel, vel_c, args.max_track_err, n_pub > 0)
            if n_dim == 16:   # head: window + speed clip only; the driver clamps again and leaves stream mode on a stall
                ht, hl, hv = limit_step(raw[14:], prev[14:], hlo, hhi, np.deg2rad(args.max_head_vel) * DT)
                target, lim_c = np.concatenate([target, ht]), lim_c or hl or hv
            if args.execute:
                send(k, target[:14], (target[:14] - prev[:14]) / DT)
                if head_pub is not None:
                    head_pub.publish(String(data=head_stream_body(k, target[14:])))
                n_pub += 1
            prev = target
            for name, v in zip(rec, (time.monotonic() - t_begin, q, raw, target, ia, sa, lat)):
                rec[name].append(v)
            for name, v in (("lat", lat), ("ia", ia), ("sa", sa)):
                sec[name].append(v)
            sec["err"] = max(sec["err"], float(np.abs(target[:14] - q[:14]).max()))
            sec["clip"] += lim_c or vel_c
            k += 1
            if k % 30 == 0:
                print(f"[bridge] {k / 30:4.0f} s  infer ms mean {np.mean(sec['lat']):.1f} max {max(sec['lat']):.1f}  "
                      f"age ms img {1000 * max(sec['ia']):.0f} state {1000 * max(sec['sa']):.0f}  "
                      f"max|target-meas| {sec['err']:.3f}  clipped {sec['clip']}/30  resync {sec['resync']}", flush=True)
                sec = {"lat": [], "ia": [], "sa": [], "err": 0.0, "clip": 0, "resync": 0}
            wait = t_start + k * DT - time.monotonic()
            if wait < -0.5 * DT:              # late by half a frame: shift the schedule so no two targets go back to back
                t_start -= wait
                wait = 0.0
                sec["resync"] += 1
            time.sleep(max(0.0, wait))
    except Exception as e:  # any failure ends in an abort event (if anything was sent) and a non-zero exit
        error = f"{type(e).__name__}: {e}"
        print(f"[bridge] ERROR {error}")
    finally:
        if n_pub:
            _safe("episode event", finish)
        elif error and args.execute:
            print("[bridge] nothing was published")
        _safe("npz", save)  # also when nothing ran: the console card always finds summary.json
        if conn is not None:
            _safe("conn", conn.close)
        if proc is not None:
            _safe("server", lambda: stop_server(proc))
        if ex is not None:
            _safe("executor", ex.shutdown)
        if spin_th is not None:   # 11.20 s2r:deploy: rclpy.shutdown under a live spin thread aborted (rc 134)
            spin_th.join(timeout=2.0)
        if node is not None:
            _safe("node", node.destroy_node)
        _safe("rclpy", lambda: rclpy.ok() and rclpy.shutdown())
    return 2 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())
