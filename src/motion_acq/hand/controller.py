"""Hand enable/fault state machine around HandRetargeter, free of ROS.

The ROS hand_node feeds it glove samples, driver feedback and enable
requests, calls tick() at the control rate and publishes what it returns.

States
    DISABLED  nothing is published.
    ENABLED   streaming the driver command. After enable the hand walks home (open, HOMING), takes the
              operator's reference pose (REFERENCE, see below) and only then follows
              the glove (RUNNING, or HOLD with nothing published while the
              glove is stale or frozen); a disable walks it to rest (fist, the park pose, 10.06 user)
              and then disables. Not reaching home in home_timeout_s is a FAULT
              at the start, not reaching rest a plain disable at the end.
    FAULT     latched; nothing is published until a disable and a new enable.

Arm link (10.06 user: fist -> arm home -> hand open): while the arm moves along its stored rest <-> home
path or rests (set_arm_phase "path" / "rest"), the hand is held at rest (phase REST), a disabled hand
included (the arm start was approved with it); when the arm arrives home from its path the hand is
enabled and opens (home) and waits there (WAIT_ARM); it takes the reference and follows the glove only
once the arm follows the operator ("teleop", 10.06 user: not when the hand opens at home), and goes back
to the open hand when the arm parks ("home"). at_rest() is what the arm waits for.

Operator command (10.11 user: check each hand on its own before everything together): command("home")
enables the hand and keeps it open at home, command("follow") enables it and follows the glove, whatever
the arm does at home or in teleop; command("auto") gives the decision back to the arm (the all-at-once
start). The arm's path and rest still hold the fist (the stored paths assume it). An explicit home /
follow also clears a latched FAULT (the operator asks for that hand again). command("fist") (10.11 user,
option B) enables the hand and holds it at rest (fist) whatever the arm does: one arm's own [홈] sends it,
so the hand stays closed at home too and only opens on the operator's [홈] / [따라가기].

Enable needs: a fresh angle_actual whose six registers are plausible (no 0,
-1 or 65535 sentinels, within each axis' command range ± margin), and every
driver topic subscribed. The hand then starts from that measured pose;
speed/force are sent at enable and re-sent every resend_s. Losing
angle_actual for longer than measured_stale_s while enabled is a FAULT.
A FAULT does not move the hand (its feedback cannot be trusted).

Reference (10.06 user: take the current pose as the reference before linking the glove):
at home the operator holds the reference pose (configs reference.pose, the robot's home:
fingers straight, thumb and index in a C) still for reference_s; that take re-zeroes the
operator's saved map and re-aligns the glove hand model (calibration.rezero), then the
hand follows. Not still within reference_timeout_s: it follows the saved calibration and
says so.

Frozen hand: 10.05 22:24 the left RH56F1 dropped off EtherCAT during a firm cup grasp
(master: "WKC -1 < 3 for 100 cycles") and the driver kept publishing its last state on
time: angles, joint forces and tip forces bit-identical for 24 s. The hand ignored the
open command, and the stale contact kept the glove braked. Live RH56F1 data changes at
least every ~70 ms (forces are never exactly still), so with the force or touch stream
present, a state with nothing changed for hand_frozen_s while enabled is a FAULT; the
glove feedback goes off with it.

Frozen glove: when SenseCom dies, senseglove_ros keeps publishing its last
values on time and without error (seen on bumsu's setup, 2026-09-22). A glove
whose 20 angles have not changed at all for glove_frozen_s is therefore
treated as stale; any change resumes it. A worn glove never repeats exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

from motion_acq.hand.grip_guard import GripGuard
from motion_acq.hand.admittance import Admittance
from motion_acq.hand.feedback import OFF, HapticFeedback, Haptics, tip_forces_n
from motion_acq.hand_link import ARM_PHASES
from motion_acq.hand.nova2 import SIDE_PREFIX, glove_joint_names
from motion_acq.hand.retarget import HandRetargeter, HandState
from motion_acq.hand.rh56f1 import N_SLOTS, Rh56f1Map

COMMANDS = ("home", "follow", "fist", "auto")
MEASURED_MARGIN = 100  # registers beyond the command range still accepted as plausible
SENTINELS = (-1, 0, 65535)
REST_BIAS_WAIT_S = 1.0  # at most this long at home for the force / fingertip rest bias before following


class Mode(str, Enum):
    DISABLED = "disabled"
    ENABLED = "enabled"
    FAULT = "fault"


class Phase(str, Enum):
    TO_HOME = "to_home"  # after enable: walk home before following
    REFERENCE = "reference"  # at home: the operator holds the reference pose still (re-zero, align)
    FOLLOW = "follow"
    RETURN = "return_home"  # after disable: walk to rest (fist), then disable
    REST = "rest"  # the arm moves along its path or rests: hold the fist
    WAIT_ARM = "wait_arm"  # at home (open), not following: [홈], or the arm is home but not following yet


@dataclass(frozen=True)
class ControllerConfig:
    glove_stale_s: float = 0.2
    glove_frozen_s: float = 1.0
    measured_stale_s: float = 0.5
    hand_frozen_s: float = 0.5
    # A driver status (1 Hz ecat_status) this recent that says the link is alive (OP, no new bad WKC,
    # cycles counting) vouches for a hand whose readings are still: 10.11 arm4090 the right hand at
    # home read bit-identical angles, forces and currents for 0.5 s with the link healthy (false FAULT).
    link_status_s: float = 2.5
    resend_s: float = 1.0
    home_timeout_s: float = 5.0
    home_tolerance_registers: int = 30  # ~3 deg on the fingers
    driver_speed: int = 2000
    driver_force: int = 600

    def __post_init__(self) -> None:
        if not 0 < self.driver_speed <= 4000:
            raise ValueError(f"driver_speed must be in (0, 4000], not {self.driver_speed}")
        if not 0 < self.driver_force <= 1000:
            raise ValueError(f"driver_force must be in (0, 1000] g, not {self.driver_force}")


@dataclass
class Outputs:
    hand_id: int | None = None
    angle: list[int] | None = None
    speed: list[int] | None = None
    force: list[int] | None = None
    haptics: Haptics = OFF  # Nova 2 feedback for this tick (all off unless following the glove)
    record: dict = field(default_factory=dict)


def implausible_registers(registers: Sequence[int], hand_map: Rh56f1Map, side: str) -> list[str]:
    """Reasons a driver feedback vector cannot seed the start pose (empty = plausible)."""
    if len(registers) != N_SLOTS:
        return [f"{len(registers)} registers, expected {N_SLOTS}"]
    reasons = []
    for axis in hand_map.axes_of(side):
        value = int(registers[axis.slot])
        lo, hi = axis.command_range
        if value in SENTINELS or not lo - MEASURED_MARGIN <= value <= hi + MEASURED_MARGIN:
            reasons.append(f"{axis.name} (slot {axis.slot}) = {value}, expected {lo}..{hi}")
    return reasons


class HandController:
    def __init__(
        self,
        retargeter: HandRetargeter,
        hand_map: Rh56f1Map,
        side: str,
        config: ControllerConfig,
    ) -> None:
        self.retargeter = retargeter
        self.hand_map = hand_map
        self.side = side
        self.config = config
        self.mode = Mode.DISABLED
        self.fault_reason: str | None = None
        self.want_enable = False
        self.glove: tuple[Mapping[str, float], float] | None = None
        # bumsu 11.17: raw Nova 2 angles for the dataset only (method direct controls from the SDK values)
        self.glove_record: tuple[Mapping[str, float], float] | None = None
        self._glove_changed_t = -math.inf  # last arrival whose angles differed from the previous
        self.glove_errors = 0
        self.measured: tuple[list[int], int, float] | None = None  # registers, hand_id, t
        self._last_resend = -math.inf
        self.phase = Phase.TO_HOME
        self._phase_t0: float | None = None
        self._home_since: float | None = None
        self.last_refusal: str | None = None
        self.home_rad = dict(retargeter.config.home_rad)
        self._home_registers = hand_map.to_registers(self.home_rad, side=side)
        self.rest_rad = retargeter.config.park_rad
        self._rest_registers = hand_map.to_registers(self.rest_rad, side=side)
        self.arm_phase: str | None = None  # from the arm (path / home / rest); None: no arm link heard
        self.manual: str | None = None  # operator command: home / follow / fist; None: the arm decides (auto)
        self.feedback = HapticFeedback(retargeter.config.feedback, retargeter.config.closed_rad)
        self.grip_guard = GripGuard(retargeter.config.grip_guard)
        self._operator_target: dict[str, float] | None = None
        self._speeds_sent: list[int] | None = None
        self.admittance = Admittance(retargeter.config.admittance)
        self._driver_adm: list[int] | None = None
        self._last_reading: dict[str, object] = {}
        self._reference: list[tuple[float, dict]] = []  # (t, glove signals) while in REFERENCE
        self.reference_note: str | None = None
        self._status: dict | None = None
        self._hand_changed_t = -math.inf
        self._sensor_streams = False
        self._link_ok_t = -math.inf  # last driver status that said the EtherCAT link is alive
        self._link_status: dict | None = None  # the status before it (counters)

    # -- inputs -----------------------------------------------------------
    def on_glove(self, angles: Mapping[str, float], t: float) -> None:
        if self.glove is None or dict(angles) != dict(self.glove[0]):
            self._glove_changed_t = t
        self.glove = (angles, t)

    def on_glove_record(self, angles: Mapping[str, float], t: float) -> None:
        """Raw senseglove_ros angles kept for recording only; never used to move the hand."""
        self.glove_record = (angles, t)

    def glove_frozen(self, t: float) -> bool:
        return self.glove is not None and t - self._glove_changed_t > self.config.glove_frozen_s

    def on_touch(self, finger_forces, palm_data, t: float) -> None:
        self._hand_changed("touch", (tuple(finger_forces), tuple(palm_data)), t)
        self.feedback.on_touch(finger_forces, palm_data, t)
        self.grip_guard.on_tips(tip_forces_n(finger_forces), t)

    def on_joint_force(self, names, values, t: float) -> None:
        self._hand_changed("force", tuple(values), t)
        self.feedback.on_joint_force(names, values, t)
        self.grip_guard.on_force(names, values, t)

    def on_driver_admittance(self, offsets: Sequence[int]) -> None:
        """/hand_<s>/admittance_offset: registers the driver's admittance opened each finger (slot order)."""
        self._driver_adm = [int(v) for v in offsets] if any(offsets) else None

    def on_current(self, names, values, t: float) -> None:
        """GetCurrentAct1 (mA per actuator): the grip guard's second reading."""
        self.grip_guard.on_current(names, values, t)

    def _hand_changed(self, stream: str, value, t: float) -> None:
        """Remember when any RH56F1 reading last changed (frozen-hand check)."""
        if stream != "angle":
            self._sensor_streams = True
        if self._last_reading.get(stream) != value:
            self._last_reading[stream] = value
            self._hand_changed_t = t

    def hand_frozen(self, t: float) -> bool:
        """Readings unchanged for hand_frozen_s, unless a recent driver status says the link is alive."""
        if t - self._link_ok_t <= self.config.link_status_s:
            return False
        return self._sensor_streams and t - self._hand_changed_t > self.config.hand_frozen_s

    def on_status(self, status: dict, t: float | None = None) -> None:
        """The driver's 1 Hz status (state codes, errors, WKC): logged on the next tick, and with t
        the link health: OP, wkc_bad not grown and the cycle counter moving since the last one."""
        self._status = status  # cleared once logged
        prev, self._link_status = self._link_status, status
        if t is None or not isinstance(prev, dict):
            return
        alive = (status.get("op") is True and status.get("node_ok", True) is not False
                 and isinstance(status.get("cycles"), int) and isinstance(prev.get("cycles"), int)
                 and status["cycles"] > prev["cycles"]
                 and int(status.get("wkc_bad", 0) or 0) <= int(prev.get("wkc_bad", 0) or 0))
        if alive:
            self._link_ok_t = t
        else:
            self._link_ok_t = -math.inf

    def on_glove_error(self) -> None:
        self.glove_errors += 1

    def on_measured(self, registers: Sequence[int], hand_id: int, t: float) -> None:
        self.measured = ([int(v) for v in registers], int(hand_id), t)
        self._hand_changed("angle", tuple(self.measured[0]), t)

    def request_enable(self, enable: bool) -> None:
        self.want_enable = bool(enable)
        if self.mode is Mode.ENABLED:
            if enable and self.phase is Phase.RETURN:
                self._set_phase(Phase.TO_HOME, None)
            elif not enable and self.phase is not Phase.RETURN:
                self._set_phase(Phase.RETURN, None)
            return
        if not enable and self.mode is Mode.FAULT:
            self.mode = Mode.DISABLED
            self.fault_reason = None
            self.retargeter.state = HandState.IDLE

    def command(self, kind: str) -> None:
        """Operator [홈] / [따라가기] / [주먹] for this hand alone, or auto (the arm decides again)."""
        if kind not in COMMANDS:
            raise ValueError(f"hand command must be one of {COMMANDS}, not {kind!r}")
        self.manual = None if kind == "auto" else kind
        if kind == "auto":
            return
        if self.mode is Mode.FAULT:
            self.request_enable(False)  # the operator asks for this hand again: clear the latch
        self.request_enable(True)

    def _hold_home(self) -> bool:
        """Stay open at home instead of following: the operator's [홈], or (auto) the arm home, not following."""
        if self.manual is not None:
            return self.manual == "home"
        return self.arm_phase == "home"

    @property
    def arm_hold(self) -> bool:
        """Held at rest (fist): the arm moves along its path or rests, or the operator's [주먹]."""
        return self.arm_phase in ("path", "rest") or self.manual == "fist"

    def set_arm_phase(self, phase: str) -> None:
        """10.06 user: [팔 시작] = rest -> home, and from home the fingers follow the glove: an arm that
        arrives home from its path enables the hand."""
        if phase not in ARM_PHASES:
            raise ValueError(f"arm phase must be one of {ARM_PHASES}, not {phase!r}")
        if phase in ("home", "teleop") and self.arm_phase == "path" and self.mode is not Mode.FAULT:
            self.want_enable = True
        self.arm_phase = phase

    def at_rest(self, t: float) -> bool:
        """The measured hand is at rest (fist), whatever the mode: what the arm waits for before its path."""
        return self._measured_near(self._rest_registers, t)

    def _set_phase(self, phase: Phase, t: float | None) -> None:
        """t None: the phase clock starts at the next tick (request_enable has no time)."""
        self.phase = phase
        self._phase_t0 = t
        self._home_since = None
        self._operator_target = None
        if phase is not Phase.FOLLOW:
            self.grip_guard.release_touch()  # the next follow starts without old touch points

    @property
    def busy(self) -> bool:
        """Still moving to its end pose (the node keeps spinning until False)."""
        return self.mode is Mode.ENABLED and self.phase is Phase.RETURN

    def _at(self, pose: Mapping[str, float], registers: Sequence[int], t: float) -> bool:
        command = self.retargeter.command()
        if any(abs(command[j] - q) > 1e-3 for j, q in pose.items()):
            return False
        return self._measured_near(registers, t)

    def _measured_near(self, registers: Sequence[int], t: float) -> bool:
        if not self._measured_fresh(t):
            return False
        assert self.measured is not None
        tol = self.config.home_tolerance_registers
        return all(abs(m - h) <= tol for m, h in zip(self.measured[0], registers, strict=True))

    def _at_home(self, t: float) -> bool:
        return self._at(self.home_rad, self._home_registers, t)

    def _measured_rad(self) -> dict[str, float] | None:
        if self.measured is None or implausible_registers(self.measured[0], self.hand_map, self.side):
            return None
        return self.hand_map.to_rad(self.measured[0], side=self.side)

    def _glove_vector(self, t: float) -> list[float] | None:
        """Raw glove angles in glove_joint_names(side) order (dataset layout).

        From the control input when it has them, else (method direct: SDK values only) from the
        recording-only senseglove_ros angles while they are fresh."""
        prefix = len(SIDE_PREFIX[self.side]) + 1
        names = [name[prefix:] for name in glove_joint_names(self.side)]
        sources = [self.glove]
        if self.glove_record is not None and t - self.glove_record[1] <= self.config.glove_stale_s:
            sources.append(self.glove_record)
        for source in sources:
            if source is not None and all(n in source[0] for n in names):
                return [float(source[0][n]) for n in names]
        return None

    # -- control ----------------------------------------------------------
    def _measured_fresh(self, t: float) -> bool:
        return self.measured is not None and t - self.measured[2] <= self.config.measured_stale_s

    def _try_enable(self, t: float, subscribers_ready: bool, phase: Phase = Phase.TO_HOME) -> str | None:
        if not subscribers_ready:
            return "driver topics have no subscriber"
        if not self._measured_fresh(t):
            return "no fresh angle_actual"
        if self.hand_frozen(t):
            return "RH56F1 readings frozen (EtherCAT link or hand power?): restart the hand driver"
        assert self.measured is not None
        reasons = implausible_registers(self.measured[0], self.hand_map, self.side)
        if reasons:
            return "implausible angle_actual: " + "; ".join(reasons)
        self.retargeter.start(self.hand_map.to_rad(self.measured[0], side=self.side), t)
        self.mode = Mode.ENABLED
        self._set_phase(phase, t)
        self._last_resend = -math.inf
        self._speeds_sent = None
        self.admittance.reset()
        self.grip_guard.reset()
        return None

    def _step_enabled(self, t: float):
        """One ENABLED cycle: walk home, follow the glove, or walk home and disable."""
        if self.phase is Phase.FOLLOW:
            glove = self.glove
            fresh = (glove is not None and t - glove[1] <= self.config.glove_stale_s
                     and not self.glove_frozen(t))
            measured = self._measured_rad() if self._measured_fresh(t) else None
            self.grip_guard.observe(measured, self.retargeter.command(), t)  # stalled vs moving joints
            ceilings = self.grip_guard.ceilings(measured, t)
            # contact cap: a touching joint goes at most contact_cap_rad past where it touched (10.11)
            for j, top in self.grip_guard.contact_ceilings(measured, self._operator_target, t).items():
                ceilings[j] = min(top, ceilings.get(j, top))
            # admittance: the operator's target minus the force term (admittance.py), every tick
            offsets = self.admittance.update(t, self.grip_guard.relative_force(t), self.grip_guard.tips_now(t))
            for j, top in self.admittance.ceilings(t, measured, self.retargeter.command()).items():
                ceilings[j] = min(top, ceilings.get(j, top))
            step = self.retargeter.step(glove[0] if fresh and glove else None, t, ceilings, offsets)
            if step.q_target is not None:  # the glove's ask before admittance and caps, for the next tick
                self._operator_target = getattr(self.retargeter, "operator_target", None)
            return step
        if self._phase_t0 is None:
            self._phase_t0 = t
        if self.phase in (Phase.REST, Phase.RETURN):
            return self._step_to_rest(t)
        step = self.retargeter.step_to(self.home_rad, t)
        if self.phase is Phase.REFERENCE:
            self.grip_guard.learn_rest(t)  # home, open and still: the force bias of free joints
            self._take_reference(t)
            return step
        if self._at_home(t):
            # home, open and still: learn the force and fingertip rest bias here too (the direct method
            # has no reference take, 11.04: the left index tip's 0.72 N offset was never removed)
            self.grip_guard.learn_rest(t)
            if self._home_since is None:
                self._home_since = t
            if self._hold_home():   # [홈], or the arm is home but does not follow the operator: wait open
                if self.phase is not Phase.WAIT_ARM:
                    self._set_phase(Phase.WAIT_ARM, t)
                return step
            if not self.grip_guard.rest_learnt(t) and t - self._home_since < REST_BIAS_WAIT_S:
                return step  # a moment at home for the bias before following
            cfg = self.retargeter.config
            self._reference, self.reference_note = [], None
            # direct (Nova2Dex, 10.11): the SDK calibrates the glove itself, there is nothing of ours to re-zero
            reference = cfg.reference_s > 0 and cfg.method != "direct"
            self._set_phase(Phase.REFERENCE if reference else Phase.FOLLOW, t)
        elif self.phase is not Phase.WAIT_ARM and t - self._phase_t0 > self.config.home_timeout_s:
            self.mode = Mode.FAULT
            self.fault_reason = f"home not reached in {self.config.home_timeout_s:g} s"
            self.retargeter.state = HandState.IDLE
        return step

    def _step_to_rest(self, t: float):
        """REST (held while the arm moves or rests) and RETURN (after a disable): walk to the fist."""
        step = self.retargeter.step_to(self.rest_rad, t)
        there = self._at(self.rest_rad, self._rest_registers, t)
        if self.phase is Phase.REST and not self.arm_hold:  # the arm is home
            if self.want_enable:
                self._set_phase(Phase.TO_HOME, t)
            else:  # parked for the arm only: stop at the fist
                self.mode = Mode.DISABLED
                self.retargeter.state = HandState.IDLE
            return step
        if there:
            self._phase_t0 = t  # held: the timeout counts from the last time it was not there
            if self.phase is Phase.RETURN:
                self.mode = Mode.DISABLED
                self.retargeter.state = HandState.IDLE
        elif t - self._phase_t0 > self.config.home_timeout_s:
            reason = f"rest (fist) not reached in {self.config.home_timeout_s:g} s"
            if self.phase is Phase.REST:  # the arm waits for the fist: it will refuse its path
                self.mode = Mode.FAULT
                self.fault_reason = reason
            else:
                self.mode = Mode.DISABLED
                self.last_refusal = reason
            self.retargeter.state = HandState.IDLE
        return step

    def _take_reference(self, t: float) -> None:
        """Collect the operator's still reference pose; then re-zero and align, and follow."""
        from motion_acq.hand.calibration import CalibrationError, rezero, thumb_of, unsteady_inputs

        cfg = self.retargeter.config
        glove = self.glove
        if glove is not None and t - glove[1] <= self.config.glove_stale_s and not self.glove_frozen(t):
            if not self._reference or self._reference[-1][1] is not glove[0]:
                self._reference.append((t, dict(glove[0])))
        self._reference = [(ts, g) for ts, g in self._reference if t - ts <= cfg.reference_s]
        window = [g for _, g in self._reference]
        cal = self.retargeter.calibration
        covered = bool(self._reference) and t - self._reference[0][0] >= 0.9 * cfg.reference_s
        if covered and len(window) >= 10 and not unsteady_inputs(window, cal.inputs):
            try:
                example = cfg.examples.get(cfg.reference_pose)
                self.retargeter.set_calibration(rezero(cal, window, cfg.reference_pose,
                                                       thumb_of(example.target if example else None)))
                aligned = "aligned" if self.retargeter.calibration.alignment is not None else "no hand model"
                opened = self.retargeter.take_reference(window)
                flex = f", flexion open {len(opened)}/5" if self.retargeter.flexion is not None else ""
                self.reference_note = f"reference taken ({len(window)} samples, {aligned}{flex})"
            except CalibrationError as exc:
                self.reference_note = f"reference failed ({exc}): following the saved calibration"
            self._set_phase(Phase.FOLLOW, t)
        elif t - (self._phase_t0 or t) > cfg.reference_timeout_s:
            self.reference_note = (f"reference pose not held still in {cfg.reference_timeout_s:g} s: "
                                   "following the saved calibration")
            self._set_phase(Phase.FOLLOW, t)

    def _slot_speeds(self, t: float, following: bool) -> list[int]:
        """SetSpeed1 per slot: the driver speed, slowed per joint at contact while following."""
        out = [self.config.driver_speed] * N_SLOTS
        if not following:
            self.grip_guard.in_contact = set()
            return out
        speeds = self.grip_guard.speeds(t, self.config.driver_speed)
        for axis in self.hand_map.axes_of(self.side):
            if axis.name in speeds:
                out[axis.slot] = int(round(speeds[axis.name]))
        return out

    def tick(self, t: float, *, subscribers_ready: bool) -> Outputs:
        out = Outputs(hand_id=None if self.measured is None else self.measured[1])
        if self.mode is Mode.DISABLED and (self.want_enable or self.arm_hold):
            # the arm holds the hand at rest: also a hand nobody enabled (the arm start was approved with it)
            self.last_refusal = self._try_enable(t, subscribers_ready,
                                                 Phase.REST if self.arm_hold else Phase.TO_HOME)
        if self.mode is Mode.ENABLED and self.arm_hold and self.phase in (Phase.TO_HOME, Phase.REFERENCE,
                                                                          Phase.FOLLOW, Phase.WAIT_ARM):
            self._set_phase(Phase.REST, t)
        if self.mode is Mode.ENABLED and self._hold_home() and self.phase in (Phase.REFERENCE, Phase.FOLLOW):
            self._set_phase(Phase.TO_HOME, t)   # [홈] or the arm parked: back to the open hand, wait
        if self.mode is Mode.ENABLED and not self._measured_fresh(t):
            self.mode = Mode.FAULT
            self.fault_reason = f"angle_actual lost for > {self.config.measured_stale_s} s"
            self.retargeter.state = HandState.IDLE
        if self.mode is Mode.ENABLED and self.hand_frozen(t):
            self.mode = Mode.FAULT
            self.fault_reason = (f"RH56F1 readings unchanged for > {self.config.hand_frozen_s} s: the hand stopped "
                                 "answering (EtherCAT link or hand power?) / 손 응답 없음: 드라이버 로그의 WKC 확인")
            self.retargeter.state = HandState.IDLE
        step = None
        if self.mode is Mode.ENABLED:
            step = self._step_enabled(t)
            if step.state in (HandState.RUNNING, HandState.HOMING) and step.registers is not None:
                out.angle = list(step.registers)
        following = (self.mode is Mode.ENABLED and self.phase is Phase.FOLLOW
                      and step is not None and step.state is HandState.RUNNING)
        if self.mode is Mode.ENABLED:
            speeds = self._slot_speeds(t, following)
            if t - self._last_resend >= self.config.resend_s or speeds != self._speeds_sent:
                self._last_resend = t
                out.speed = speeds
                out.force = [self.config.driver_force] * N_SLOTS
                self._speeds_sent = speeds
        if not following:
            self.admittance.reset()
        out.haptics = self.feedback.update(t, active=following,
                                           q_command=step.q_command if step else None,
                                           q_measured=self._measured_rad())
        sensors = self.feedback.sensors(t)
        glove_age = None if self.glove is None else round(t - self.glove[1], 4)
        out.record = {
            "t_mono_s": round(t, 6),
            "side": self.side,
            "mode": self.mode.value,
            "phase": self.phase.value if self.mode is Mode.ENABLED else None,
            "arm": self.arm_phase,
            "manual": self.manual,
            "state": step.state.value if step else HandState.IDLE.value,
            "fault": self.fault_reason,
            "refusal": self.last_refusal if self.mode is Mode.DISABLED else None,
            "glove_age_s": glove_age,
            "glove_frozen": self.glove_frozen(t),
            "glove_errors": self.glove_errors,
            "features": step.features if step else None,
            "normalized": step.normalized if step else None,
            "q_target_rad": step.q_target if step else None,
            "missing_inputs": self.retargeter.missing_inputs or None,
            "method": self.retargeter.method_used if following else None,
            "reference": self.reference_note,
            "q_command_rad": step.q_command if step else None,
            "registers": out.angle,
            "measured_registers": None if self.measured is None else self.measured[0],
            "measured_rad": self._measured_rad(),
            "glove_angles": self._glove_vector(t),
            "hand_id": out.hand_id,
            **sensors,
            "haptics": out.haptics.to_dict(),
            "grip_guard": dict(self.grip_guard.engaged) if following and self.grip_guard.engaged else None,
            "current_ma": self.grip_guard.current_now(t),
            "contact_slow": sorted(self.grip_guard.in_contact) or None,
            "contact_touch_rad": ({j: round(q, 4) for j, q in self.grip_guard.touch.items()}
                                  if following and self.grip_guard.touch else None),
            "admittance": self.admittance.record() if following else None,
            "driver_admittance_reg": self._driver_adm,
            "speed": out.speed,
            "hand_status": self._status,  # driver status, only on the tick after one arrived (1 Hz)
        }
        self._status = None
        return out
