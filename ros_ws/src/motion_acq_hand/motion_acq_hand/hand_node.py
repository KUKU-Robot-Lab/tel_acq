"""Nova 2 glove -> RH56F1 hand node (one side). Own process; arms and head never wait on it.

    ros2 run motion_acq_hand hand_node --ros-args -p side:=right \\
        -p calibration:=<repo>/configs/hands/calibration/<user>_right.yaml \\  # not for method direct
        -p amplitude:=0.3 -p driver_speed:=1000 -p driver_force:=300

Disabled at start; enable/disable with std_msgs/Bool on
/motion_acq/hand_<side>/enable, or std_msgs/String home / follow / auto on
/motion_acq/hand_<side>/command (the console's per-hand [홈] / [따라가기]). The enable/fault rules live in
motion_acq.hand.controller (fresh, plausible angle_actual; all driver topics
subscribed; hand_id taken from angle_actual; speed/force re-sent every second;
angle_actual loss -> latched FAULT, the hand stays put). Enable walks home (hand
open) before following the glove; disable, Ctrl+C and SIGTERM walk to rest (fist,
10.06 user) before stopping (a second signal skips the return). arm_link_port: the
arm process holds the hand at the fist while its arm moves (motion_acq.hand_link).
enable_on_start is only accepted on the isolated fake domain. Every cycle is
logged to <log_dir>/hand_<side>_<time>.jsonl and, if udp_target is set, sent
as one JSON datagram to each HOST:PORT of that comma-separated list (recorder
sidecar, macq console).

Feedback (10.05): the RH56F1 tip / palm forces (touch_data) and joint forces
(force_actual) drive the Nova 2 brakes, strap and vibration through the glove
driver's haptics_controller (forward_command_controller, percent per joint,
motion_acq_hand config/nova2_<side>_controllers.yaml); motion_acq.hand.feedback
has the rules; off since 10.06 (feedback.enabled false, the brakes got in the way).
haptics:=false turns it off too. All off when not following the glove and when the node exits.

method direct (configs retarget, 10.11 user: Nova2Dex): the glove comes from the motion_acq_nova2 nova2_sdk
node (/motion_acq/nova2_sdk/<side>, the SenseGlove SDK read straight) instead of senseglove_states; its
SDK calibration state (/motion_acq/nova2_sdk/<side>/calibration) goes into the status as sdk_calibration
(the console reads its steps aloud). direct needs no calibration:= file (the SDK calibrates the glove).
"""

# ruff: noqa: I001  -- motion_acq_hand.common must be imported first (it puts motion_acq on sys.path)
from __future__ import annotations

import json
import math
import socket
import time
from pathlib import Path

from motion_acq_hand.common import (
    REPO_ROOT,
    check_side,
    declare,
    declare_glove_topic,
    fake_isolated,
    glove_qos,
    hand_ns,
    keep_off_rt,
)

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from rh56f1_interfaces.msg import GetAngleAct1, GetCurrentAct1, GetForceAct1, SetAngle1, SetForce1, SetSpeed1, TouchData1
from senseglove_msgs.msg import SenseGloveState
from std_msgs.msg import Bool, Float64MultiArray, Int32MultiArray, String

from motion_acq.hand.calibration import HandCalibration
from motion_acq.hand.controller import ControllerConfig, HandController
from motion_acq.hand.direct import SDK_PREFIX
from motion_acq.hand.feedback import HAPTICS_BEAT_S, HAPTICS_MIN_PERIOD_S, OFF, haptics_topic_for, heartbeat
from motion_acq.hand.kinematic import glove_points
from motion_acq.hand.nova2 import GloveDataError, angles_from_state, tip_signals
from motion_acq.hand.retarget import DEFAULT_RETARGET, HandRetargeter, load_hand_retarget_config
from motion_acq.hand.rh56f1 import DEFAULT_MAP, load_rh56f1_map
from motion_acq.hand_link import hand_link_reply, parse_arm_message
from motion_acq.sidecar import parse_udp_targets


class HandNode(Node):
    def __init__(self) -> None:
        super().__init__("motion_acq_hand")
        self.side = check_side(str(declare(self, "side", "right")))
        topic = declare_glove_topic(self, self.side)
        calibration = str(declare(self, "calibration", ""))
        retarget_path = Path(str(declare(self, "retarget_config", str(DEFAULT_RETARGET))))
        map_path = Path(str(declare(self, "hand_map", str(DEFAULT_MAP))))
        enable_on_start = bool(declare(self, "enable_on_start", False))
        amplitude = float(declare(self, "amplitude", 1.0))
        log_dir = Path(str(declare(self, "log_dir", str(REPO_ROOT / "logs" / "hand"))))
        udp_target = str(declare(self, "udp_target", ""))
        haptics = bool(declare(self, "haptics", True))
        # arm link (motion_acq.hand_link): the arm process holds this hand at the fist while it moves; 0 = off
        arm_link_port = int(declare(self, "arm_link_port", 0))
        haptics_topic = str(declare(self, "haptics_topic", haptics_topic_for(topic)))
        if enable_on_start and not fake_isolated():
            raise SystemExit("enable_on_start is only allowed on the isolated fake domain")

        config = load_hand_retarget_config(retarget_path)
        speed = int(declare(self, "driver_speed", config.driver_speed))
        force = int(declare(self, "driver_force", config.driver_force))
        hand_map = load_rh56f1_map(map_path)
        # direct (Nova2Dex, 10.11 user): the SDK calibrates the glove, there is no file of ours to load
        if not calibration and config.method != "direct":
            raise SystemExit(f"calibration:=<file> is required for method {config.method} "
                             "(run motion_acq_hand calibrate first)")
        self.calibration_path = Path(calibration) if calibration else None
        self._calibration_mtime = self.calibration_path.stat().st_mtime if self.calibration_path else 0.0
        self._calibration_check_t = 0.0
        retargeter = HandRetargeter(
            config, HandCalibration.load(self.calibration_path, side=self.side) if self.calibration_path else None,
            hand_map, self.side, amplitude=amplitude,
        )
        self.controller = HandController(retargeter, hand_map, self.side, ControllerConfig(
            glove_stale_s=config.stale_s, driver_speed=speed, driver_force=force,
        ))
        self.controller.request_enable(enable_on_start)

        ns = hand_ns(self.side)
        # angle_target: the driver's per-finger admittance (500 Hz, shared with the policies); angle_set: position
        self.angle_pub = self.create_publisher(SetAngle1, f"{ns}/{config.driver_command}", 10)
        self.speed_pub = self.create_publisher(SetSpeed1, f"{ns}/speed_set", 10)
        self.force_pub = self.create_publisher(SetForce1, f"{ns}/force_set", 10)
        self.status_pub = self.create_publisher(String, f"/motion_acq/hand_{self.side}/status", 10)
        self.sdk_calibration: str | None = None
        if config.method == "direct":
            sdk = f"/motion_acq/nova2_sdk/{self.side}"
            self.create_subscription(JointState, sdk, self._on_sdk, qos_profile_sensor_data)
            self.create_subscription(String, f"{sdk}/calibration", self._on_sdk_calibration, 10)
            # bumsu 11.17: the raw glove angles too, for the dataset only (they were saved as zeros)
            self.create_subscription(SenseGloveState, topic, self._on_glove_record, glove_qos())
            topic = sdk  # for the log line below
        else:
            self.create_subscription(SenseGloveState, topic, self._on_glove, glove_qos())
        self.create_subscription(GetAngleAct1, f"{ns}/angle_actual", self._on_actual, 10)
        self.create_subscription(Bool, f"/motion_acq/hand_{self.side}/enable", self._on_enable, 10)
        # the console's per-hand [홈] / [따라가기] / auto (HandController.command)
        self.create_subscription(String, f"/motion_acq/hand_{self.side}/command", self._on_command, 10)
        self.create_subscription(TouchData1, f"{ns}/touch_data", self._on_touch, 10)
        self.create_subscription(GetForceAct1, f"{ns}/force_actual", self._on_force, 10)
        self.create_subscription(GetCurrentAct1, f"{ns}/current_actual", self._on_current, 10)
        self.create_subscription(String, f"{ns}/ecat_status", self._on_status, 10)
        # the driver's admittance: registers it opened each finger past the target (logged, slot order)
        self.create_subscription(Int32MultiArray, f"{ns}/admittance_offset",
                                 lambda m: self.controller.on_driver_admittance(list(m.data)), 10)
        self.haptics_pub = self.create_publisher(Float64MultiArray, haptics_topic, 10) if haptics else None
        self._haptics_sent: tuple[list[float], float] | None = None
        self._haptics_beat = False

        self.log_file = self._open_log(log_dir)
        # recorder sidecar and the console: comma-separated HOST:PORT list
        self.udp_targets = parse_udp_targets(udp_target)
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if self.udp_targets else None
        self._last_mode = self.controller.mode
        self.arm_link = None
        if arm_link_port > 0:
            self.arm_link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.arm_link.bind(("127.0.0.1", arm_link_port))
            self.arm_link.setblocking(False)
        self.create_timer(1.0 / config.rate_hz, self._tick)
        self.get_logger().info(
            f"hand {self.side}: glove {topic} -> {ns}/{config.driver_command} at {config.rate_hz:g} Hz, "
            f"amplitude {amplitude:g}, speed {speed}, force {force}, "
            f"haptics {haptics_topic if haptics and config.feedback.enabled else 'off'}, "
            f"arm link {f'UDP {arm_link_port}' if arm_link_port > 0 else 'off'} "
            f"({'enable on start (fake)' if enable_on_start else 'disabled until enabled'})"
        )

    def _open_log(self, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"hand_{self.side}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        self.get_logger().info(f"hand log: {path}")
        return path.open("w", encoding="utf-8", buffering=1)

    def _on_glove(self, msg: SenseGloveState) -> None:
        try:
            angles = angles_from_state(list(msg.joint_names), list(msg.position), self.side)
            angles.update(tip_signals([(p.x, p.y, p.z) for p in msg.finger_tip_position]))
            angles.update(glove_points([(p.x, p.y, p.z) for p in msg.hand_position],
                                     [(p.x, p.y, p.z) for p in msg.finger_tip_position]))
        except GloveDataError as exc:
            self.controller.on_glove_error()
            self.get_logger().warning(f"bad glove sample: {exc}", throttle_duration_sec=2.0)
            return
        self.controller.on_glove(angles, time.monotonic())

    def _on_glove_record(self, msg: SenseGloveState) -> None:
        """method direct: raw angles for the recording only; a bad sample is skipped, never a glove fault."""
        try:
            angles = angles_from_state(list(msg.joint_names), list(msg.position), self.side)
        except GloveDataError as exc:
            self.get_logger().warning(f"bad glove sample (recording only): {exc}", throttle_duration_sec=5.0)
            return
        self.controller.on_glove_record(angles, time.monotonic())

    def _on_sdk(self, msg: JointState) -> None:
        """The nova2_sdk node's values (method direct)."""
        if len(msg.name) != len(msg.position) or not all(math.isfinite(v) for v in msg.position):
            self.controller.on_glove_error()
            self.get_logger().warning("bad SDK glove sample (names/values differ or not finite)",
                                      throttle_duration_sec=2.0)
            return
        self.controller.on_glove({SDK_PREFIX + n: float(v) for n, v in zip(msg.name, msg.position)},
                                 time.monotonic())

    def _on_sdk_calibration(self, msg: String) -> None:
        """Logged and in the status; the console reads the steps aloud (it runs with the glove driver)."""
        if msg.data != self.sdk_calibration:
            self.get_logger().info(f"SDK glove calibration: {msg.data}")
        self.sdk_calibration = msg.data

    def _on_actual(self, msg: GetAngleAct1) -> None:
        self.controller.on_measured([int(v) for v in msg.joint_values], int(msg.hand_id), time.monotonic())

    def _on_touch(self, msg: TouchData1) -> None:
        try:
            self.controller.on_touch(list(msg.finger_forces), list(msg.palm_data), time.monotonic())
        except ValueError as exc:
            self.get_logger().warning(f"bad touch_data: {exc}", throttle_duration_sec=2.0)

    def _on_status(self, msg: String) -> None:
        try:
            status = json.loads(msg.data)
        except ValueError:
            status = {"raw": msg.data}
        self.controller.on_status(status if isinstance(status, dict) else {"raw": status}, time.monotonic())

    def _on_force(self, msg: GetForceAct1) -> None:
        self.controller.on_joint_force(list(msg.joint_names), list(msg.joint_values), time.monotonic())

    def _on_current(self, msg: GetCurrentAct1) -> None:
        self.controller.on_current(list(msg.joint_names), list(msg.joint_values), time.monotonic())

    def send_haptics(self, efforts: list[float], t: float, *, force: bool = False) -> None:
        """Glove haptics at most at the glove rate (60 Hz). While any level is on it is re-sent every
        HAPTICS_BEAT_S with the on levels alternately 0.01 % lower: the patched glove driver releases
        a command that has not changed for 1 s, so the glove lets go if this node dies."""
        if self.haptics_pub is None:
            return
        last = self._haptics_sent
        changed = last is None or efforts != last[0]
        if not force and last is not None:
            if t - last[1] < HAPTICS_MIN_PERIOD_S:
                return
            if not changed and (not any(efforts) or t - last[1] < HAPTICS_BEAT_S):
                return
        self._haptics_beat = not self._haptics_beat
        data = heartbeat(efforts, self._haptics_beat)
        self.haptics_pub.publish(Float64MultiArray(data=data))
        self._haptics_sent = (list(efforts), t)

    def _on_enable(self, msg: Bool) -> None:
        self.get_logger().info(f"enable request: {bool(msg.data)}")
        self.controller.request_enable(bool(msg.data))

    def _on_command(self, msg: String) -> None:
        self.get_logger().info(f"command: {msg.data}")
        try:
            self.controller.command(str(msg.data).strip())
        except ValueError as exc:
            self.get_logger().error(str(exc))

    def _subscribers_ready(self) -> bool:
        return all(p.get_subscription_count() > 0 for p in (self.angle_pub, self.speed_pub, self.force_pub))

    def _publish(self, publisher, msg_type, hand_id: int, values: list[int]) -> None:
        msg = msg_type()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.hand_id = hand_id
        msg.joint_values = values
        publisher.publish(msg)

    def _arm_link_poll(self, t: float) -> None:
        """Arm phase messages (path / home / rest) from the arm process; answer each with where the hand is."""
        while self.arm_link is not None:
            try:
                data, sender = self.arm_link.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                return
            except OSError as exc:
                self.get_logger().warning(f"arm link: {exc}", throttle_duration_sec=5.0)
                return
            phase = parse_arm_message(data)
            if phase is None:
                continue
            if phase != self.controller.arm_phase:
                self.get_logger().info(f"arm link: arm {phase} -> hand {'fist' if phase != 'home' else 'free'}")
            self.controller.set_arm_phase(phase)
            ctl = self.controller
            try:
                self.arm_link.sendto(hand_link_reply(
                    self.side, at_rest=ctl.at_rest(t), mode=ctl.mode.value,
                    phase=ctl.phase.value if ctl.mode.value == "enabled" else None, fault=ctl.fault_reason), sender)
            except OSError as exc:
                self.get_logger().warning(f"arm link reply: {exc}", throttle_duration_sec=5.0)

    def _reload_calibration(self, t: float) -> None:
        """10.06: a [편 손 맞춤] / [보정] while this node runs rewrites the file; use it once the hand is not
        following the glove (at the fist, disabled, on the way home), so the next reference starts from it."""
        if self.calibration_path is None or t - self._calibration_check_t < 1.0:
            return
        self._calibration_check_t = t
        try:
            mtime = self.calibration_path.stat().st_mtime
        except OSError:
            return
        ctl = self.controller
        if mtime == self._calibration_mtime or (ctl.mode.value == "enabled" and ctl.phase.value in ("follow", "reference")):
            return
        try:
            ctl.retargeter.set_calibration(HandCalibration.load(self.calibration_path, side=self.side))
        except Exception as exc:  # noqa: BLE001 - a half-written or bad file: keep the one in use
            self.get_logger().warning(f"calibration {self.calibration_path} not reloaded: {exc}",
                                      throttle_duration_sec=5.0)
            return
        self._calibration_mtime = mtime
        self.get_logger().info(f"calibration reloaded: {self.calibration_path}")

    def _tick(self) -> None:
        self._arm_link_poll(time.monotonic())
        self._reload_calibration(time.monotonic())
        out = self.controller.tick(time.monotonic(), subscribers_ready=self._subscribers_ready())
        if out.hand_id is not None:
            if out.speed is not None:
                self._publish(self.speed_pub, SetSpeed1, out.hand_id, out.speed)
            if out.force is not None:
                self._publish(self.force_pub, SetForce1, out.hand_id, out.force)
            if out.angle is not None:
                self._publish(self.angle_pub, SetAngle1, out.hand_id, out.angle)
        self.send_haptics(out.haptics.efforts(), time.monotonic())
        mode = self.controller.mode
        if mode is not self._last_mode:
            self._last_mode = mode
            detail = self.controller.fault_reason or ""
            # one call site per severity: rclpy refuses a site that changes severity (crashed the node
            # when the fake driver stopped first and the hand faulted after an info here)
            if detail:
                self.get_logger().error(f"hand {self.side} -> {mode.value} {detail}")
            else:
                self.get_logger().info(f"hand {self.side} -> {mode.value}")
        if out.record.get("refusal"):
            self.get_logger().warning(f"enable refused: {out.record['refusal']}", throttle_duration_sec=2.0)
        line = json.dumps(out.record)
        try:
            self.log_file.write(line + "\n")
            if self.udp is not None:
                for target in self.udp_targets:
                    self.udp.sendto(line.encode("utf-8"), target)
        except OSError as exc:  # logging must never stop the control loop
            self.get_logger().warning(f"hand log/udp write failed: {exc}", throttle_duration_sec=5.0)
        status = {k: out.record[k] for k in ("mode", "phase", "arm", "manual", "state", "fault", "refusal", "reference",
                                            "method", "glove_age_s", "glove_frozen", "glove_errors", "registers",
                                            "measured_registers")}
        status["sdk_calibration"] = self.sdk_calibration
        self.status_pub.publish(String(data=json.dumps(status)))

    def return_home(self, interrupted) -> None:
        """End pose = rest (fist): disable walks the hand there; spin until it is."""
        if not self.controller.want_enable and not self.controller.busy:
            return
        self.get_logger().info(f"hand {self.side}: closing to rest (fist) before exit")
        self.controller.request_enable(False)
        deadline = time.monotonic() + self.controller.config.home_timeout_s + 1.0
        while self.controller.busy and time.monotonic() < deadline:
            if interrupted():
                self.get_logger().warning(f"hand {self.side}: second stop, leaving the hand where it is")
                return
            rclpy.spin_once(self, timeout_sec=0.02)
        state = "at rest" if not self.controller.busy else "rest not reached"
        self.get_logger().info(f"hand {self.side}: {state}")

    def destroy_node(self) -> None:
        try:
            for _ in range(3):  # the glove controller holds the last command: leave it off
                self.send_haptics(OFF.efforts(), time.monotonic(), force=True)
            self.log_file.close()
        finally:
            super().destroy_node()


def main() -> None:
    """Spin until SIGINT/SIGTERM, then walk the hand to rest (fist) before exiting.

    rclpy's own signal handler would shut the context down at the first
    Ctrl+C, leaving no way to publish the return; signals are handled here
    instead. A second signal skips the return (the hand stays where it is).
    """
    import signal
    import threading

    from rclpy.signals import SignalHandlerOptions

    print(keep_off_rt(), flush=True)  # off the RH56F1 EtherCAT cores (sim2real cpu plan)
    stops = threading.Semaphore(0)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stops.release())
    node = None
    try:
        node = HandNode()
        while not stops.acquire(blocking=False):
            rclpy.spin_once(node, timeout_sec=0.05)
        node.return_home(lambda: stops.acquire(blocking=False))
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
