"""STEP 3 hand controller: enable rules, faults, freeze, hand_id, parity with sim2real."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import yaml

from hand_fixtures import CONFIG, make_calibration

from motion_acq.hand.calibration import CalibrationError, HandCalibration
from motion_acq.hand.controller import (
    ControllerConfig,
    HandController,
    Mode,
    implausible_registers,
)
from motion_acq.hand.retarget import HandRetargeter
from motion_acq.hand.rh56f1 import load_rh56f1_map
from motion_acq.hand.synthetic import POSE_ANGLES, synthetic_angles

HAND_MAP = load_rh56f1_map()
DT = 1 / 30


def make_controller(side: str = "right", amplitude: float = 1.0, reference_s: float = 0.0, haptics: bool = False,
                    **cfg) -> HandController:
    """reference_s 0: follow right after home (the reference take has its own tests). haptics: the glove
    feedback on (the station config has it off since 10.06)."""
    import dataclasses

    config = dataclasses.replace(CONFIG, reference_s=reference_s)
    if haptics:
        config = dataclasses.replace(config, feedback=dataclasses.replace(config.feedback, enabled=True))
    rt = HandRetargeter(config, make_calibration(side), HAND_MAP, side, amplitude=amplitude)
    return HandController(rt, HAND_MAP, side, ControllerConfig(**cfg))


HOME_R = HAND_MAP.to_registers(CONFIG.home_rad, side="right")
REST_R = HAND_MAP.to_registers(CONFIG.park_rad, side="right")  # fist


class Rig:
    """Drives a controller with a glove and a hand that follows its commands."""

    def __init__(self, ctl: HandController, hand_id: int = 3) -> None:
        self.ctl, self.t, self.hand_id = ctl, 0.0, hand_id
        self.hand = list(HOME_R)
        self.sent: list = []

    def step(self, angles=None, *, measured=True, subscribers=True, jitter=True):
        self.t += DT
        if angles is not None:
            if jitter:  # a worn glove never repeats exactly (frozen data means SenseCom died)
                noise = 1e-5 if len(self.sent) % 2 else -1e-5
                angles = {k: v + noise for k, v in angles.items()}
            self.ctl.on_glove(angles, self.t)
        if measured:
            self.ctl.on_measured(self.hand, self.hand_id, self.t)
        out = self.ctl.tick(self.t, subscribers_ready=subscribers)
        if out.angle is not None:
            self.hand = [v if v != -1 else h for v, h in zip(out.angle, self.hand, strict=True)]
        self.sent.append(out)
        return out


def test_disabled_publishes_nothing():
    rig = Rig(make_controller())
    for _ in range(10):
        out = rig.step(POSE_ANGLES["fist"])
        assert out.angle is None and out.speed is None
    assert rig.ctl.mode is Mode.DISABLED


@pytest.mark.parametrize(
    ("measured", "subscribers", "reason"),
    [(False, True, "no fresh angle_actual"), (True, False, "no subscriber")],
)
def test_enable_needs_feedback_and_subscribers(measured, subscribers, reason):
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    out = rig.step(POSE_ANGLES["open"], measured=measured, subscribers=subscribers)
    assert rig.ctl.mode is Mode.DISABLED and out.angle is None
    assert reason in out.record["refusal"]


@pytest.mark.parametrize("bad", [[0] * 6, [-1] * 6, [65535] * 6, [1740, 1740, 1740, 1740, 1350, 300]])
def test_enable_refuses_implausible_feedback(bad):
    rig = Rig(make_controller())
    rig.hand = list(bad)
    rig.ctl.request_enable(True)
    out = rig.step(POSE_ANGLES["open"])
    assert rig.ctl.mode is Mode.DISABLED and out.angle is None
    assert "implausible" in out.record["refusal"]
    assert implausible_registers(bad, HAND_MAP, "right")


def test_enable_starts_at_measured_pose_with_driver_hand_id():
    rig = Rig(make_controller())
    rig.hand = [1300, 1250, 1200, 1150, 1250, 1200]
    rig.ctl.request_enable(True)
    out = rig.step(POSE_ANGLES["fist"])
    assert rig.ctl.mode is Mode.ENABLED
    assert out.hand_id == 3
    assert out.speed == [2000] * 6 and out.force == [600] * 6
    assert max(abs(a - b) for a, b in zip(out.angle, [1300, 1250, 1200, 1150, 1250, 1200], strict=True)) <= 2


def test_speed_and_force_are_resent_every_second():
    rig = Rig(make_controller(driver_speed=1000, driver_force=300))
    rig.ctl.request_enable(True)
    for _ in range(95):
        rig.step(POSE_ANGLES["open"])
    resends = [i for i, o in enumerate(rig.sent) if o.speed is not None]
    assert len(resends) == 4  # t = 0, 1, 2, 3 s (95 ticks at 30 Hz)
    assert rig.sent[resends[0]].speed == [1000] * 6 and rig.sent[resends[0]].force == [300] * 6


def test_driver_limits_are_validated():
    with pytest.raises(ValueError):
        ControllerConfig(driver_speed=5000)
    with pytest.raises(ValueError):
        ControllerConfig(driver_force=0)


def test_glove_hold_publishes_nothing_and_resumes_without_jump():
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    for _ in range(60):
        rig.step(synthetic_angles(0.5, 0.5, 0.5))
    states = []
    for _ in range(30):  # glove silent for 1 s; the last sample stays valid for stale_s
        out = rig.step(None)
        states.append(out.record["state"])
        if out.record["state"] == "hold":
            assert out.angle is None
    assert states.count("hold") >= 30 - math.ceil(0.2 / DT) - 1
    last = next(o.angle for o in reversed(rig.sent) if o.angle is not None)
    out = rig.step(synthetic_angles(1.0, 1.0, 1.0))
    # From rest, one cycle moves at most a*dt^2 rad (~1.3 deg ~ 13 registers).
    step_regs = math.ceil(math.degrees(CONFIG.max_acceleration_rad_s2 * DT * DT) * 10 / 0.98) + 1
    assert max(abs(a - b) for a, b in zip(out.angle, last, strict=True)) <= step_regs


def test_feedback_loss_latches_fault_until_reenabled():
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    for _ in range(10):
        rig.step(POSE_ANGLES["open"])
    for _ in range(20):
        out = rig.step(POSE_ANGLES["fist"], measured=False)
    assert rig.ctl.mode is Mode.FAULT and out.angle is None
    assert "angle_actual lost" in out.record["fault"]
    out = rig.step(POSE_ANGLES["fist"])  # feedback back: still latched
    assert rig.ctl.mode is Mode.FAULT and out.angle is None
    rig.ctl.request_enable(False)
    rig.ctl.request_enable(True)
    out = rig.step(POSE_ANGLES["fist"])
    assert rig.ctl.mode is Mode.ENABLED and out.angle is not None


def run_until(rig, angles, predicate, limit=400):
    for _ in range(limit):
        out = rig.step(angles)
        if predicate(out):
            return out
    raise AssertionError("condition not reached")


def test_enable_walks_home_before_following_the_glove():
    """Start pose = home (hand open), whatever the glove does meanwhile."""
    rig = Rig(make_controller())
    rig.hand = [1300, 1250, 1200, 1150, 1250, 1200]
    rig.ctl.request_enable(True)
    out = rig.step(POSE_ANGLES["fist"])
    assert out.record["state"] == "homing" and out.record["phase"] == "to_home"
    out = run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["state"] == "running")
    homing = [o for o in rig.sent if o.record["state"] == "homing"]
    assert max(abs(a - b) for a, b in zip(homing[-1].angle, HOME_R, strict=True)) <= 2
    out = run_until(rig, POSE_ANGLES["fist"], lambda o: o.angle[3] < 1000)  # index closes after
    assert rig.ctl.mode is Mode.ENABLED


def test_disable_walks_to_the_fist_then_disables():
    """End pose = rest (fist, 10.06 user): a disable closes the hand under the rate limit, then stops."""
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.angle is not None and o.angle[3] < 1000)
    rig.ctl.request_enable(False)
    out = rig.step(POSE_ANGLES["fist"])
    assert out.record["state"] == "homing" and rig.ctl.busy
    run_until(rig, POSE_ANGLES["fist"], lambda o: rig.ctl.mode is Mode.DISABLED)
    assert max(abs(a - b) for a, b in zip(rig.hand, REST_R, strict=True)) <= 2
    assert not rig.ctl.busy
    assert all(rig.step(POSE_ANGLES["fist"]).angle is None for _ in range(10))


def test_home_not_reached_is_a_fault_at_start_and_rest_not_reached_a_disable_at_the_end():
    ctl = make_controller(home_timeout_s=1.0)
    rig = Rig(ctl)
    rig.hand = [1300, 1250, 1200, 1150, 1250, 1200]
    ctl.request_enable(True)
    stuck = list(rig.hand)
    for _ in range(int(1.5 / DT)):
        rig.step(POSE_ANGLES["open"])
        rig.hand = list(stuck)  # the hand does not move
    assert ctl.mode is Mode.FAULT and "home not reached" in ctl.fault_reason
    ctl.request_enable(False)
    rig.hand = list(HOME_R)
    ctl.request_enable(True)
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.angle is not None and o.angle[3] < 1000)
    ctl.request_enable(False)
    stuck = list(rig.hand)
    for _ in range(int(1.5 / DT)):
        rig.step(POSE_ANGLES["fist"])
        rig.hand = list(stuck)
    assert ctl.mode is Mode.DISABLED and "rest (fist) not reached" in rig.sent[-1].record["refusal"]


def test_reenable_reseeds_from_the_new_measured_pose():
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.angle is not None and o.angle[3] < 1000)
    rig.ctl.request_enable(False)
    run_until(rig, POSE_ANGLES["fist"], lambda o: rig.ctl.mode is Mode.DISABLED)
    moved = [1000, 1000, 1000, 1000, 1200, 1300]  # someone moved the hand while disabled
    rig.hand = list(moved)
    rig.ctl.request_enable(True)
    out = rig.step(POSE_ANGLES["fist"])
    assert max(abs(a - b) for a, b in zip(out.angle, moved, strict=True)) <= 30  # no jump
    assert out.record["state"] == "homing"


def test_amplitude_scales_travel():
    rig = Rig(make_controller(amplitude=0.3))
    rig.ctl.request_enable(True)
    for _ in range(120):
        out = rig.step(POSE_ANGLES["fist"])
    assert out.record["q_command_rad"]["index_1"] == pytest.approx(0.3 * 1.5285594, abs=1e-3)
    with pytest.raises(ValueError):
        make_controller(amplitude=1.5)


@pytest.mark.parametrize("side", ["right", "left"])
def test_thumb_rotation_register_falls_toward_opposition(side):
    """10.05 on the hand: a lower thumb_1 register is across the palm; the mapping closes toward it."""
    regs = [HAND_MAP.to_registers({**CONFIG.home_rad, "thumb_1": q}, side=side)[5]
            for q in (1.57, 1.7, 1.85, 1.95)]
    assert regs == sorted(regs, reverse=True) and regs[0] > regs[-1]


def test_left_hand_full_range():
    rig = Rig(make_controller("left"))
    rig.hand = HAND_MAP.to_registers(CONFIG.home_rad, side="left")
    rig.ctl.request_enable(True)
    for _ in range(120):
        out = rig.step(POSE_ANGLES["fist"])
    assert out.angle[:4] == HAND_MAP.to_registers(out.record["q_command_rad"], side="left")[:4]
    assert all(900 <= v <= 960 for v in out.angle[:4])


def test_calibration_file_with_nan_is_rejected(tmp_path):
    data = make_calibration("right").to_dict()
    data["models"]["thumb"]["bias"][0] = float("nan")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(CalibrationError, match="non-finite"):
        HandCalibration.load(path)


def test_calibration_for_other_joints_is_rejected():
    import dataclasses

    cal = make_calibration("right")
    ring = dataclasses.replace(cal.models["ring"], joints=("ring_1", "little_1"))
    with pytest.raises(ValueError, match="recalibrate"):
        HandRetargeter(CONFIG, dataclasses.replace(cal, models={**cal.models, "ring": ring}), HAND_MAP, "right")


SIM2REAL = Path.home() / "rl_ws/sim2real/deploy/policy_control"


@pytest.mark.skipif(not (SIM2REAL / "policy_control/rh56f1_map.py").exists(), reason="sim2real not present")
def test_register_parity_with_sim2real():
    spec = importlib.util.spec_from_file_location("s2r_map", SIM2REAL / "policy_control/rh56f1_map.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s2r_map"] = mod
    spec.loader.exec_module(mod)
    s2r = mod.load(SIM2REAL / "config/rh56f1_hand_map.yaml")
    import random

    rng = random.Random(0)
    for side in (None, "right", "left"):
        for _ in range(1000):
            q = [rng.uniform(-0.2, 2.3) for _ in range(6)]
            ours = HAND_MAP.to_registers(dict(zip(HAND_MAP.joint_order, q, strict=True)), side=side)
            assert ours == s2r.to_register(q, side=side)
            regs = [rng.randint(500, 1900) for _ in range(6)]
            theirs = s2r.to_rad(regs, side=side)
            mine = HAND_MAP.to_rad(regs, side=side)
            assert all(math.isclose(mine[n], float(t)) for n, t in zip(HAND_MAP.joint_order, theirs, strict=True))


def test_frozen_glove_holds_until_it_changes_again():
    """Dead SenseCom: senseglove_ros republishes the last values on time (bumsu 09-22)."""
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    frozen = synthetic_angles(0.6, 0.3, 0.2)
    for _ in range(int(0.9 / DT)):  # identical samples for 0.9 s: still RUNNING
        out = rig.step(frozen, jitter=False)
    assert out.record["state"] == "running" and not out.record["glove_frozen"]
    for _ in range(int(0.3 / DT)):  # past glove_frozen_s (1.0 s): HOLD, nothing sent
        out = rig.step(frozen, jitter=False)
    assert out.record["state"] == "hold" and out.record["glove_frozen"] and out.angle is None
    out = rig.step(synthetic_angles(0.61, 0.3, 0.2))
    assert out.record["state"] == "running" and out.angle is not None


def test_haptics_only_while_following_and_sensors_recorded():
    """10.05: robot tip contact brakes the glove finger only once the hand follows the glove."""
    rig = Rig(make_controller(haptics=True))
    touch = [0, 0, 0, 400, 0]  # index 4 N
    rig.ctl.on_touch(touch, [0] * 9, rig.t)
    out = rig.step(POSE_ANGLES["open"])
    assert out.haptics.brake["index"] == 0.0  # disabled
    rig.ctl.request_enable(True)
    for k in range(120):  # live readings are never exactly still (a frozen hand is a fault)
        rig.ctl.on_touch([0, 0, 0, 400 + k % 2, 0], [0] * 9, rig.t)
        rig.ctl.on_joint_force(["r_hj_index_1"], [20 + k % 2], rig.t)
        out = rig.step(POSE_ANGLES["open"])
    assert out.record["state"] == "running"
    assert out.haptics.brake["index"] == 1.0
    assert out.record["haptics"]["brake"]["index"] == 1.0
    assert out.record["tip_force_n"]["index"] == pytest.approx(4.0, abs=0.02)
    assert out.record["joint_force"]["index_1"] in (20.0, 21.0)
    rig.ctl.request_enable(False)
    rig.ctl.on_touch(touch, [0] * 9, rig.t)
    out = rig.step(POSE_ANGLES["open"])
    assert out.haptics.brake["index"] == 0.0  # returning home: no feedback


def _sensors(rig, touch, force, t):
    rig.ctl.on_touch(touch, [0] * 9, t)
    rig.ctl.on_joint_force(["l_hj_index_1"], [force], t)


def test_a_hand_that_stops_answering_is_a_fault_and_releases_the_glove():
    """10.05 22:24: the left RH56F1 dropped off EtherCAT holding a cup; its state kept coming,
    bit-identical, for 24 s. The hand ignored the open command and the stale contact kept
    the glove braked."""
    rig = Rig(make_controller(haptics=True))
    rig.ctl.request_enable(True)
    for k in range(120):
        _sensors(rig, [0, 0, 0, 300 + k % 3, 0], 400 + k % 5, rig.t)
        out = rig.step(POSE_ANGLES["fist"])
    assert rig.ctl.mode is Mode.ENABLED and out.haptics.brake["index"] == 1.0
    frozen_hand = list(rig.hand)
    for _ in range(30):  # 1 s: same angles, same forces, still on time
        _sensors(rig, [0, 0, 0, 300, 0], 400, rig.t)
        rig.hand = list(frozen_hand)
        out = rig.step(POSE_ANGLES["open"])
    assert rig.ctl.mode is Mode.FAULT and "unchanged" in rig.ctl.fault_reason
    assert out.haptics.brake["index"] == 0.0 and out.angle is None
    rig.ctl.request_enable(False)
    rig.step(POSE_ANGLES["open"])
    rig.ctl.request_enable(True)
    _sensors(rig, [0, 0, 0, 300, 0], 400, rig.t)
    out = rig.step(POSE_ANGLES["open"])
    assert rig.ctl.mode is not Mode.ENABLED and "frozen" in (out.record["refusal"] or "")


def _status(cycles, wkc_bad=0, op=True):
    return {"op": op, "node_ok": True, "cycles": cycles, "wkc_bad": wkc_bad}


def test_a_still_hand_on_a_live_link_is_not_frozen():
    """10.11 arm4090: the right hand waiting at home read bit-identical angles, forces and
    currents for 0.5 s while ecat_status said OP, wkc_bad 0, cycles counting: a false FAULT."""
    rig = Rig(make_controller())
    rig.ctl.on_status(_status(900), rig.t - 0.5)  # the driver's status runs before the hand is enabled
    rig.ctl.request_enable(True)
    for k in range(int(3.0 / DT)):
        if k % int(1.0 / DT) == 0:
            rig.ctl.on_status(_status(1000 + k * 10), rig.t)
        _sensors(rig, [0, 0, 0, 0, 0], -13, rig.t)
        out = rig.step(POSE_ANGLES["open"])
    assert rig.ctl.mode is Mode.ENABLED and out.record["state"] == "running"


def test_a_still_hand_on_a_bad_link_is_a_fault():
    """The same still readings with the link reporting new bad WKC (or the status gone) fault."""
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    rig.ctl.on_status(_status(1000), rig.t)
    for k in range(int(2.0 / DT)):
        if k == int(0.5 / DT):
            rig.ctl.on_status(_status(1500, wkc_bad=100), rig.t)
        _sensors(rig, [0, 0, 0, 0, 0], -13, rig.t)
        rig.step(POSE_ANGLES["open"])
    assert rig.ctl.mode is Mode.FAULT and "unchanged" in rig.ctl.fault_reason
    rig = Rig(make_controller())  # a status that stopped coming vouches for nothing after link_status_s
    rig.ctl.request_enable(True)
    rig.ctl.on_status(_status(1000), rig.t)
    rig.ctl.on_status(_status(1500), rig.t)
    for _ in range(int(4.0 / DT)):
        _sensors(rig, [0, 0, 0, 0, 0], -13, rig.t)
        rig.step(POSE_ANGLES["open"])
    assert rig.ctl.mode is Mode.FAULT


def test_a_still_hand_without_sensor_streams_is_not_frozen():
    """Only angles (an old driver): a hand at rest repeats its registers exactly."""
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    for _ in range(200):
        out = rig.step(POSE_ANGLES["open"])
    assert rig.ctl.mode is Mode.ENABLED and out.record["state"] == "running"



def test_enable_takes_the_reference_pose_before_following():
    """10.06 user: at [켜기] take the current pose as the reference, then link the glove. At
    home the operator holds the home pose (flat); its glove reading shifted since the
    calibration (a SenseCom restart) is re-zeroed before following."""
    rig = Rig(make_controller(reference_s=1.0))
    shift = {k: (0.25 if k.endswith(("_mcp", "_pip")) else 0.0) for k in POSE_ANGLES["flat"]}
    today = {p: {k: v + shift.get(k, 0.0) for k, v in a.items()} for p, a in POSE_ANGLES.items()}
    rig.ctl.request_enable(True)
    phases_seen = []
    for _ in range(200):
        out = rig.step(today["flat"])
        phases_seen.append(out.record["phase"])
    assert "reference" in phases_seen and phases_seen[-1] == "follow"
    assert out.record["reference"].startswith("reference taken")
    assert out.record["q_command_rad"]["index_1"] < 0.05  # the shifted flat hand reads flat again
    for _ in range(120):
        out = rig.step(today["fist"])
    assert out.record["q_command_rad"]["index_1"] > 1.4


def test_a_moving_hand_at_reference_times_out_to_the_saved_calibration():
    rig = Rig(make_controller(reference_s=1.0))
    rig.ctl.request_enable(True)
    for k in range(int(12 / DT)):
        out = rig.step(POSE_ANGLES["flat"] if k % 2 else POSE_ANGLES["fist"], jitter=False)
        if out.record["phase"] == "follow":
            break
    assert "saved calibration" in (out.record["reference"] or "")


def test_arm_path_holds_the_fist_then_home_opens_and_follows():
    """10.06 user: fist -> arm home -> hand open -> glove."""
    rig = Rig(make_controller())
    rig.ctl.request_enable(True)
    run_until(rig, POSE_ANGLES["open"], lambda o: o.record["state"] == "running")
    rig.ctl.set_arm_phase("path")
    out = rig.step(POSE_ANGLES["open"])
    assert out.record["phase"] == "rest" and out.record["arm"] == "path"
    run_until(rig, POSE_ANGLES["open"], lambda o: rig.ctl.at_rest(rig.t))
    for _ in range(int(6.0 / DT)):  # held as long as the arm moves, past home_timeout_s
        out = rig.step(POSE_ANGLES["open"])
    assert rig.ctl.mode is Mode.ENABLED and out.record["phase"] == "rest" and rig.ctl.at_rest(rig.t)
    rig.ctl.set_arm_phase("home")
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["phase"] == "wait_arm")
    for _ in range(int(6.0 / DT)):    # open at home, the glove ignored, no timeout while the arm idles
        out = rig.step(POSE_ANGLES["fist"])
    assert out.record["phase"] == "wait_arm" and rig.ctl.mode is Mode.ENABLED
    assert max(abs(a - b) for a, b in zip(rig.hand, HOME_R, strict=True)) <= 2
    rig.ctl.set_arm_phase("teleop")   # the arm follows the operator: now the glove
    out = run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["state"] == "running")
    rig.ctl.set_arm_phase("home")     # the arm parked: back to the open hand
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["phase"] == "wait_arm")


def test_arm_start_parks_a_disabled_hand_then_home_hands_it_the_glove():
    """10.06 user: [팔 시작] = fist -> rest -> home, then the fingers follow the glove."""
    rig = Rig(make_controller())
    assert rig.step(POSE_ANGLES["open"]).angle is None   # node up, disabled: nothing sent
    rig.ctl.set_arm_phase("rest")                        # the arm process came up at rest: hold the fist
    rig.ctl.set_arm_phase("path")
    run_until(rig, POSE_ANGLES["open"], lambda o: rig.ctl.at_rest(rig.t))
    assert not rig.ctl.want_enable
    rig.ctl.set_arm_phase("home")
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["phase"] == "wait_arm")   # opened, waiting
    rig.ctl.set_arm_phase("teleop")
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["state"] == "running")
    rig.ctl.set_arm_phase("path")                                  # the stop: fist again
    run_until(rig, POSE_ANGLES["fist"], lambda o: rig.ctl.at_rest(rig.t))
    rig.ctl.set_arm_phase("rest")
    for _ in range(50):
        out = rig.step(POSE_ANGLES["open"])
    assert out.record["phase"] == "rest" and rig.ctl.at_rest(rig.t)



def test_operator_home_and_follow_work_alone_and_override_the_arm_at_home():
    """10.11 user: each hand on its own first ([홈] = open and still, [따라가기] = the glove), then together."""
    rig = Rig(make_controller())
    rig.ctl.command("home")                                   # no arm: open at home, the glove ignored
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["phase"] == "wait_arm")
    for _ in range(int(6.0 / DT)):                            # no home timeout while it waits
        out = rig.step(POSE_ANGLES["fist"])
    assert out.record["phase"] == "wait_arm" and out.record["manual"] == "home"
    assert max(abs(a - b) for a, b in zip(rig.hand, HOME_R, strict=True)) <= 2
    rig.ctl.command("follow")
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["state"] == "running")
    rig.ctl.command("home")                                   # following -> back to the open hand
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["phase"] == "wait_arm")
    rig.ctl.set_arm_phase("teleop")                           # [홈] wins over the arm following
    for _ in range(30):
        out = rig.step(POSE_ANGLES["fist"])
    assert out.record["phase"] == "wait_arm"
    rig.ctl.set_arm_phase("home")
    rig.ctl.command("follow")                                 # [따라가기] wins over the arm at home
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["state"] == "running")
    rig.ctl.set_arm_phase("path")                             # the arm's path still holds the fist
    out = rig.step(POSE_ANGLES["open"])
    assert out.record["phase"] == "rest"
    run_until(rig, POSE_ANGLES["open"], lambda o: rig.ctl.at_rest(rig.t))
    rig.ctl.set_arm_phase("home")
    rig.ctl.command("auto")                                   # all at once: the arm decides again
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["phase"] == "wait_arm")
    assert rig.ctl.manual is None
    with pytest.raises(ValueError):
        rig.ctl.command("dance")


def test_fist_holds_the_hand_closed_through_the_arm_path_and_at_home():
    """10.11 user, option B: one arm's [홈] closes its hand and leaves it closed at home; only the
    operator's [홈] / [따라가기] opens it. No glove needed."""
    rig = Rig(make_controller())
    rig.ctl.command("fist")
    run_until(rig, None, lambda o: o.record["phase"] == "rest" and rig.ctl.at_rest(rig.t))
    rig.ctl.set_arm_phase("path")
    for _ in range(30):
        rig.step(None)
    rig.ctl.set_arm_phase("home")                             # the arm arrives home: the hand stays closed
    for _ in range(int(6.0 / DT)):                            # no timeout, no fault while it holds
        out = rig.step(None)
    assert out.record["mode"] == "enabled" and out.record["phase"] == "rest" and rig.ctl.at_rest(rig.t)
    rig.ctl.command("home")                                   # the operator opens it
    run_until(rig, None, lambda o: o.record["phase"] == "wait_arm")
    assert max(abs(a - b) for a, b in zip(rig.hand, HOME_R, strict=True)) <= 2
    rig.ctl.command("fist")                                   # and closes it again, the node stays up
    run_until(rig, None, lambda o: o.record["phase"] == "rest" and rig.ctl.at_rest(rig.t))
    assert rig.ctl.mode is Mode.ENABLED


def test_an_operator_command_clears_a_latched_fault():
    rig = Rig(make_controller())
    rig.ctl.command("home")
    run_until(rig, POSE_ANGLES["open"], lambda o: o.record["phase"] == "wait_arm")
    for _ in range(20):
        rig.step(POSE_ANGLES["open"], measured=False)
    assert rig.ctl.mode is Mode.FAULT
    rig.ctl.command("auto")                                   # auto leaves a fault alone
    assert rig.ctl.mode is Mode.FAULT
    rig.ctl.command("follow")
    run_until(rig, POSE_ANGLES["fist"], lambda o: o.record["state"] == "running")
    assert rig.ctl.fault_reason is None

def test_home_without_a_path_does_not_enable():
    rig = Rig(make_controller())
    rig.ctl.set_arm_phase("home")                       # the arm was already home (no path played)
    assert not rig.ctl.want_enable and rig.step(POSE_ANGLES["open"]).angle is None


def test_a_blocked_fist_is_a_fault_the_arm_sees():
    ctl = make_controller(home_timeout_s=1.0)
    rig = Rig(ctl)
    ctl.set_arm_phase("path")
    stuck = list(rig.hand)
    for _ in range(int(1.5 / DT)):
        rig.step(POSE_ANGLES["open"])
        rig.hand = list(stuck)  # something in the hand
    assert ctl.mode is Mode.FAULT and "rest (fist) not reached" in ctl.fault_reason and not ctl.at_rest(rig.t)
    with pytest.raises(ValueError):
        ctl.set_arm_phase("dance")


def test_follow_without_reference_take_still_learns_the_fingertip_rest_bias():
    """11.04: the direct method skips the reference take, so the left index tip's 0.72 N was never removed."""
    import dataclasses

    rig = Rig(make_controller())
    guard = rig.ctl.grip_guard
    guard.config = dataclasses.replace(guard.config, bias_samples=20)  # the rig ticks at 30 Hz, the node at 120 Hz
    rig.ctl.request_enable(True)
    for _ in range(400):
        rig.ctl.grip_guard.on_tips({"index": 0.72, "middle": 0.0}, rig.t + DT)
        out = rig.step(POSE_ANGLES["open"])
        if out.record["phase"] == "follow":
            break
    assert out.record["phase"] == "follow"
    assert rig.ctl.grip_guard.tip_bias["index"] == pytest.approx(0.72)


def test_glove_angles_come_from_the_raw_glove_when_control_uses_sdk_values():
    """bumsu 11.17: method direct fed only sdk_* values, so every recorded glove angle was 0."""
    from motion_acq.hand.nova2 import glove_joint_names

    ctl = make_controller()
    names = [n[2:] for n in glove_joint_names("right")]
    raw = {n: 0.01 * i for i, n in enumerate(names)}
    ctl.on_glove({"sdk_nflex_index": 0.3, "sdk_thumb_0_x": 0.1}, 1.0)
    assert ctl.tick(1.0, subscribers_ready=True).record["glove_angles"] is None
    ctl.on_glove_record(raw, 1.0)
    assert ctl.tick(1.05, subscribers_ready=True).record["glove_angles"] == [raw[n] for n in names]
    assert ctl.tick(2.0, subscribers_ready=True).record["glove_angles"] is None  # stale raw glove: no data
    ctl.on_glove(POSE_ANGLES["open"], 2.0)  # other methods: the control input itself, as before
    assert ctl.tick(2.0, subscribers_ready=True).record["glove_angles"] == [
        float(POSE_ANGLES["open"][n]) for n in names]
