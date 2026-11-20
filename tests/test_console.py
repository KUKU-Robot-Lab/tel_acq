"""macq console: unit commands, supervisor, phases, probes parsers, approval and the HTTP guard."""

from __future__ import annotations

import asyncio
import socket
import sys
import time
from pathlib import Path

import pytest

from motion_acq.console import core, phases, probes, units
from motion_acq.console.core import Console
from motion_acq.console.supervisor import Supervisor, left_behind
from motion_acq.sidecar import parse_udp_targets

SPLIT = units.Station.load("arm4090")  # bumsu 11.18: Quest and cameras on the vision PC
ARM4090 = units.Station("arm4090", {k: v for k, v in SPLIT.rig.items() if k != "vision"})  # one-PC layout
ARM5080 = units.Station.load("arm5080")


# -- units ---------------------------------------------------------------------------

def test_station_facts():
    assert ARM4090.robot == "openarm_rh56f1"
    assert ARM4090.hands == ("right", "left")
    assert ARM4090.ros_domain == "126"
    assert ARM4090.can_ports == {"right": "can0", "left": "can1"}
    assert not ARM4090.can_auto_repair and ARM4090.has_head
    assert ARM5080.hands == () and not ARM5080.has_head and ARM5080.ros_domain is None


def test_unknown_station_is_refused():
    with pytest.raises(units.UnitError):
        units.Station.load("arm9999")


def test_arm_real_command_matches_the_first_real_runs():
    launch = units.arm(ARM4090, "real", "right", 0.5)
    argv = list(launch.argv)
    assert argv[1:3] == ["teleop-real", "--device"]
    assert argv[argv.index("--side") + 1] == "right"
    assert argv[argv.index("--translation-scale") + 1] == "0.5"
    assert "--skip-can-repair" in argv and "--space-start" in argv and "--fake-robot" not in argv
    assert argv[argv.index("--controller-tcp-calibration") + 1].endswith("identity.yaml")
    assert launch.pty and launch.moves_robot and launch.stop_grace_s >= 60


def test_arm_fake_and_arm5080():
    fake = units.arm(ARM4090, "fake", "both", 0.5)
    assert "--fake-robot" in fake.argv and not fake.moves_robot
    real5080 = units.arm(ARM5080, "real", "left", 0.5)
    assert "--skip-can-repair" not in real5080.argv  # arm5080 repairs its own CAN
    assert "openarmv1" in real5080.argv


@pytest.mark.parametrize("side,scale", [("up", 0.5), ("right", 0.0), ("right", 2.0)])
def test_arm_rejects_bad_options(side, scale):
    with pytest.raises(units.UnitError):
        units.arm(ARM4090, "real", side, scale)


def test_head_sends_to_quest_view_console_and_recorder():
    launch = units.head(ARM4090, "real")
    targets = [launch.argv[i + 1] for i, a in enumerate(launch.argv) if a == "--udp-target"]
    assert targets == ["127.0.0.1:47121", "127.0.0.1:47131", "127.0.0.1:47101"]
    assert "--unlock" in launch.argv and launch.moves_robot
    with pytest.raises(units.UnitError):
        units.head(ARM5080, "real")


def test_hand_joins_the_s2r_domain_and_starts_disabled(tmp_path):
    launch = units.hand(ARM4090, "real", "right", "op1", tmp_path)
    assert launch.env["ROS_DOMAIN_ID"] == "126"
    assert "127.0.0.1:47111,127.0.0.1:47141" in launch.argv[-1]
    assert "enable_on_start" not in launch.argv[-1] and not launch.moves_robot
    fake = units.hand(ARM4090, "fake", "left", "", tmp_path)
    assert fake.env["ROS_DOMAIN_ID"] == "177" and fake.env["ROS_LOCALHOST_ONLY"] == "1"
    assert "enable_on_start:=false" in fake.argv[-1] and "fake_calibration_left.yaml" in fake.argv[-1]
    with pytest.raises(units.UnitError):
        units.hand(ARM5080, "real", "right", "op1", tmp_path)


def test_hand_commands_home_and_follow_need_approval_auto_does_not():
    home = units.hand_command(ARM4090, "real", "right", "home")
    assert home.moves_robot and home.key == "task_hand_home_right"
    # 10.11: a confirmed send, not `ros2 topic pub --once` (the bag recorder could take the only message)
    assert "hand_command --side right home" in home.argv[-1] and "topic pub" not in home.argv[-1]
    assert home.env["ROS_DOMAIN_ID"] == "126"
    assert units.hand_command(ARM4090, "real", "left", "follow").moves_robot
    assert not units.hand_command(ARM4090, "real", "left", "auto").moves_robot
    assert not units.hand_command(ARM4090, "fake", "left", "follow").moves_robot
    with pytest.raises(units.UnitError):
        units.hand_command(ARM4090, "real", "left", "dance")


def test_one_arm_units_move_only_their_arm():
    right = units.arm(ARM4090, "real", "right", 0.5, key="arm_right")
    assert right.key == "arm_right" and right.argv[right.argv.index("--side") + 1] == "right" and right.moves_robot
    with pytest.raises(units.UnitError):
        units.arm(ARM4090, "real", "left", 0.5, key="arm_right")
    with pytest.raises(units.UnitError):
        units.arm(ARM4090, "real", "right", 0.5, key="arm_up")


@pytest.mark.parametrize("user", ["", "a b", "x;rm", "../x"])
def test_calibration_owner_is_validated(user):
    with pytest.raises(units.UnitError):
        units.calibration_file(user, "right")


def test_tune_window_opens_on_the_desktop_with_the_operators_calibration(monkeypatch):
    """[손가락 튜닝] (10.11 user): the joystick tuning window, on the real glove's domain, never moves the robot."""
    monkeypatch.setenv("DISPLAY", ":1")
    launch = units.tune(ARM4090, "real", "right", "op1")
    cmd = launch.argv[-1]
    assert launch.key == "tune_right" and not launch.moves_robot and not launch.pty
    assert "ros2 run motion_acq_hand tune --side right --user op1 --calibration" in cmd
    assert str(units.calibration_file("op1", "right")) in cmd and "--glove-serial" not in cmd
    assert launch.env["ROS_DOMAIN_ID"] == "126" and launch.env["DISPLAY"] == ":1"
    fake = units.tune(ARM4090, "fake", "left", "")
    assert "--glove-serial 0" in fake.argv[-1] and fake.env["ROS_LOCALHOST_ONLY"] == "1"
    with pytest.raises(units.UnitError):
        units.tune(ARM4090, "real", "right", "x;rm")


def test_record_requires_only_running_streams(tmp_path):
    assert units.record_streams(ARM4090, {"head", "arm"}) == {"head": 47101}
    assert units.record_streams(ARM4090, set()) == {}
    launch = units.record(ARM4090, "real", "right", 0.5, streams={}, task="pour", episodes=2, output_dir=tmp_path)
    assert "--no-sidecars" in launch.argv and launch.moves_robot


def test_glove_tasks_need_real_mode():
    with pytest.raises(units.UnitError):
        units.glove_task(ARM4090, "fake", "up")
    assert units.glove_task(ARM4090, "real", "driver").env["ROS_DOMAIN_ID"] == "126"


def test_parse_udp_targets():
    assert parse_udp_targets("127.0.0.1:47111,127.0.0.1:47141") == [("127.0.0.1", 47111), ("127.0.0.1", 47141)]
    assert parse_udp_targets("") == []
    with pytest.raises(ValueError):
        parse_udp_targets("127.0.0.1")


# -- supervisor -------------------------------------------------------------------------

CHILD = """
import signal, sys, time, tty
tty.setcbreak(sys.stdin.fileno())  # like KeyboardSpaceListener: single keys, no Enter
print("ready", flush=True)
signal.signal(signal.SIGINT, lambda *a: (print("returning home", flush=True), time.sleep(0.3), sys.exit(0)))
c = sys.stdin.read(1)
print("got", repr(c), flush=True)
time.sleep(30)
"""


def _wait(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_supervisor_pty_keys_and_single_sigint(tmp_path):
    sup = Supervisor(tmp_path, tmp_path / "running.json")
    child = sup.start("arm", [sys.executable, "-c", CHILD], cwd=tmp_path, env={}, pty=True)
    assert _wait(lambda: "ready" in sup.log_tail("arm"))
    assert left_behind(tmp_path / "running.json")[0]["pid"] == child.pid
    sup.send_key("arm", " ")
    assert _wait(lambda: any("got ' '" in line for line in sup.log_tail("arm")))
    assert sup.stop("arm") is True
    assert sup.stop("arm") is False  # a second SIGINT would cut the safe-pose return short
    assert _wait(lambda: not child.alive())
    assert "returning home" in sup.log_tail("arm")
    assert sup.snapshot("arm")["rc"] == 0
    assert _wait(lambda: left_behind(tmp_path / "running.json") == [])
    with pytest.raises(RuntimeError):
        sup.send_key("arm", " ")


def test_supervisor_refuses_a_second_copy(tmp_path):
    sup = Supervisor(tmp_path)
    sup.start("x", [sys.executable, "-c", "import time; time.sleep(5)"], cwd=tmp_path, env={}, pty=False)
    with pytest.raises(RuntimeError):
        sup.start("x", [sys.executable, "-c", "pass"], cwd=tmp_path, env={}, pty=False)
    sup.force_stop("x", grace_s=2.0)
    assert not sup.is_running("x")


# -- phases and parsers ----------------------------------------------------------------------

def test_arm_phase_follows_the_latest_line():
    lines = ["Starting tracking before moving real arms.", "OpenArm right: following the stored path (rest -> home), 8.0 s.",
             "Real openarm_rh56f1 is at home. Open a HandUMI gripper ..."]
    assert phases.phase("arm", lines) == ("ok", "home 대기: Space 로 따라가기 시작")
    assert phases.phase("arm", lines + ["Stopping."])[1].startswith("정지")
    assert phases.phase("head", lines) is None
    parked = lines + ["H pressed; right arm returning home (2.3 s); Space follows again."]
    assert phases.phase("arm_right", parked)[1].startswith("home 으로 돌아가는 중")
    assert phases.phase("arm_left", parked + ["Space ignored; arm still returning home (1.0 s)."])[0] == "warn"
    assert phases.phase("arm", lines + ["H pressed; no arm is following."]) == ("ok", "home 대기: Space 로 따라가기 시작")


def test_prompt_detection():
    line = "*** OpenArm right 40 deg from rest. Support the arm, then press Enter to switch the motors off. ***"
    assert phases.prompt([line], "") == line
    assert phases.prompt([], "Override it? [Y/n] ") == "Override it? [Y/n] "
    assert phases.prompt(["Teleop timer started."], "") is None


def test_probe_parsers():
    assert probes.parse_adb_devices("List of devices attached\n2G0YC1ZF8B0B2W\tdevice\n\n") == ["device"]
    assert probes.parse_adb_devices("List of devices attached\n") == []
    link = probes.parse_ip_link("4: can0: <NOARP,UP,LOWER_UP,ECHO> mtu 72 state UP\n  bitrate 1000000 dbitrate 5000000")
    assert link == {"exists": True, "up": True, "fd": True}
    assert probes.parse_topic_info("Type: x\nPublisher count: 1\nSubscription count: 2\n") == (1, 2)
    assert probes.parse_sections("@@list\n/a\n/b\n@@right\nPublisher count: 0") == {
        "list": "/a\n/b", "right": "Publisher count: 0"}
    assert probes.bt_connected("Device X\n\tConnected: yes\n") and not probes.bt_connected("\tConnected: no")
    ss = 'LISTEN 0 128 127.0.0.1:65432 0.0.0.0:* users:(("adb",pid=4321,fd=7))'
    assert probes.parse_ss_listener(ss) == {"name": "adb", "pid": 4321}
    assert probes.parse_ss_listener("") is None


def test_external_quest_source_blocks_the_real_arm(console, monkeypatch):
    from motion_acq.console import gates

    console.set_mode("real")
    data = _fresh({"quest_port": {"name": "macq", "pid": 99}, "quest": {"forward": False},
                   "can": {"right": {"up": True, "fd": True}}})
    monkeypatch.setattr(console, "probe_raw", lambda name: data.get(name))
    assert gates.quest_source(console) == "external"
    assert not any("PID 99" in b for b in console.blockers("arm"))  # 10.11: home / rest need no Quest
    assert any("PID 99" in b for b in console.blockers("record"))
    reply = console.send_key("arm", " ")  # following does
    assert not reply["ok"] and "PID 99" in reply["error"]


def test_publisher_nodes_from_topic_info():
    text = """Type: rh56f1_interfaces/msg/SetAngle1

Publisher count: 1

Node name: motion_acq_hand_right
Node namespace: /
Topic type: rh56f1_interfaces/msg/SetAngle1
Endpoint type: PUBLISHER
GID: 01.0f

Subscription count: 1

Node name: rh56f1_ecat_right
Node namespace: /
Endpoint type: SUBSCRIPTION
"""
    assert probes.parse_publisher_nodes(text) == ["motion_acq_hand_right"]
    assert probes.parse_topic_info(text) == (1, 1)


def test_hand_command_publishers_cover_angle_target():
    """10.06: the hand node sends angle_target; [켜기] waited for it on angle_set and timed out."""
    target = "Publisher count: 1\n\nNode name: motion_acq_hand_left\nEndpoint type: PUBLISHER\n\nSubscription count: 1\n"
    pos = "Publisher count: 1\n\nNode name: pd_node_left\nEndpoint type: PUBLISHER\n\nSubscription count: 1\n"
    assert probes.command_publishers({"left_angle_target": target}, "left") == (1, ["motion_acq_hand_left"], 1)
    assert probes.command_publishers({"left_angle_target": target, "left_angle_set": pos}, "left") == (
        2, ["pd_node_left", "motion_acq_hand_left"], 1)


# -- console model -------------------------------------------------------------------------------

@pytest.fixture
def console(tmp_path):
    return Console(ARM4090, "fake", log_root=tmp_path, probes=False, listen=False)


def test_record_needs_a_quest_source(console):
    result = console.start("record")
    assert not result["ok"] and "Quest" in result["error"]


def test_a_manual_space_cannot_cut_a_solo_run(console, monkeypatch):
    """10.12: a stray Space on the console saved the solo run 10 s in; [중지] is the way out."""
    sent = []
    monkeypatch.setattr(console.sup, "send_key", lambda key, text: sent.append((key, text)))
    console.jobs["solo"] = {"state": "running", "text": "", "at": 0.0}
    for key in ("record", "head"):
        reply = console.send_key(key, " ")
        assert not reply["ok"] and "중지" in reply["error"]
    assert console.send_key("record", "r")["ok"] and sent == [("record", "r")]
    console.jobs["solo"] = {"state": "ok", "text": "", "at": 0.0}
    assert console.send_key("record", " ")["ok"]


def test_arm_starts_without_the_quest_and_only_space_needs_it(console, monkeypatch):
    """10.11 user: the arms are independent of the Quest: [홈] / [차렷] without it, [따라가기] with it."""
    console.set_mode("real")
    data = _fresh({"can": {"right": {"port": "can0", "up": True, "fd": True}, "left": {"port": "can1", "up": True, "fd": True}},
                   "quest": {"forward": False}})  # no HandUMI app, no headset view
    monkeypatch.setattr(console, "probe_raw", lambda name: data.get(name))
    assert console.blockers("arm_right") == [] and console.blockers("arm_left") == []
    sent = []
    monkeypatch.setattr(console.sup, "send_key", lambda key, text: sent.append((key, text)))
    reply = console.send_key("arm_right", " ")
    assert not reply["ok"] and "Quest" in reply["error"] and sent == []
    assert console.send_key("arm_right", "h")["ok"] and sent == [("arm_right", "h")]


def test_the_quest_may_connect_while_an_arm_waits_at_home(console, monkeypatch):
    """10.11 user: arms first, then the Quest: only a following arm blocks switching the Quest source."""
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "arm_left")
    tail = ["Real openarm_rh56f1 is at home. Open a HandUMI gripper to start that arm."]
    monkeypatch.setattr(console.sup, "log_tail", lambda key, n: tail)
    console._quest_users_check()
    tail.append("Space pressed; starting left.")
    with pytest.raises(RuntimeError, match="arm_left"):
        console._quest_users_check()


def test_real_motion_needs_the_operator_confirmation(console, monkeypatch):
    console.set_mode("real")
    monkeypatch.setattr(console, "blockers", lambda key: [])
    monkeypatch.setattr(console, "_arm_hand_sides", lambda key: ())  # the hands: test below
    started = []
    monkeypatch.setattr(console, "_spawn", lambda launch, confirmed=False: started.append(launch) or {"ok": True})
    reply = console.start("arm", {"arm_side": "left"})
    assert reply["need_confirm"] and "--side left" in reply["command"] and reply["token"]
    assert started == [] and console.settings["arm_side"] == "left"
    wrong = console.start("arm", confirm=True, token="0" * 16)
    assert wrong["need_confirm"] and started == []  # a guessed token never starts
    changed = console.start("arm", {"arm_side": "right"}, confirm=True, token=wrong["token"])
    assert changed["need_confirm"] and "--side right" in changed["command"] and started == []
    ok = console.start("arm", confirm=True, token=changed["token"])
    assert ok == {"ok": True} and "--side" in started[0].argv and started[0].argv[started[0].argv.index("--side") + 1] == "right"
    again = console.start("arm", confirm=True, token=changed["token"])
    assert again["need_confirm"]  # a token is used once


def test_mode_switch_drops_pending_confirmations(console, monkeypatch):
    console.set_mode("real")
    monkeypatch.setattr(console, "blockers", lambda key: [])
    started = []
    monkeypatch.setattr(console, "_spawn", lambda launch, confirmed=False: started.append(launch) or {"ok": True})
    token = console.start("head")["token"]
    console.set_mode("fake")
    console.set_mode("real")
    assert console.start("head", confirm=True, token=token)["need_confirm"] and started == []


def test_record_output_dir_may_differ_between_ask_and_confirm():
    from motion_acq.console.core import same_command

    a = units.record(ARM4090, "real", "right", 0.5, streams={}, task="t", episodes=1, output_dir=Path("/o/1"))
    b = units.record(ARM4090, "real", "right", 0.5, streams={}, task="t", episodes=1, output_dir=Path("/o/2"))
    c = units.record(ARM4090, "real", "left", 0.5, streams={}, task="t", episodes=1, output_dir=Path("/o/1"))
    assert same_command(a, b) and not same_command(a, c)


def _fresh(data: dict) -> dict:
    return {"fast_at": time.time(), "quest": {"forward": True}, "can_holders": [], **data}


def test_real_arm_blockers(console, monkeypatch):
    console.set_mode("real")
    probes_now = _fresh({"can": {"right": {"port": "can0", "up": True, "fd": True},
                                 "left": {"port": "can1", "up": False, "fd": False}}})
    monkeypatch.setattr(console, "probe_raw", lambda name: probes_now.get(name))
    console.update_settings({"arm_side": "right"})
    assert console.blockers("arm") == []
    console.update_settings({"arm_side": "both"})
    assert any("can1" in b for b in console.blockers("arm"))
    probes_now["can_holders"] = ["1234 ros2_control_node --ros-args"]
    assert any("s2r" in b for b in console.blockers("arm"))
    probes_now["can_holders"] = {"error": "boom"}  # a failed probe never passes as free
    assert any("확인 실패" in b for b in console.blockers("arm"))
    probes_now["fast_at"] = time.time() - 60
    assert any("오래됨" in b for b in console.blockers("arm"))


def test_arm_and_record_exclude_each_other(console, monkeypatch):
    monkeypatch.setattr(console.sup, "is_running", lambda key: key in ("record", "mock_quest"))
    assert any("record" in b for b in console.blockers("arm"))


def test_left_behind_units_block_their_slot(console, monkeypatch):
    monkeypatch.setattr(console, "left_keys", lambda: {"record"})
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "mock_quest")
    assert any("record" in b for b in console.blockers("arm"))
    assert any("이전 콘솔" in b for b in console.blockers("record"))


def test_hand_blockers_follow_the_s2r_driver(console, monkeypatch):
    from motion_acq.console import gates

    console.set_mode("real")
    hand = {"driver": True, "angle_set_publishers": 0, "angle_set_publisher_nodes": []}
    ros = {"domain": "126", "at": time.time(), "glove_topics": {"right": True}, "hands": {"right": hand}}
    assert gates.hand_blockers(console, "right", ros, starting=True) == []
    hand.update(angle_set_publishers=1, angle_set_publisher_nodes=["pd_node_right"])  # s2r commands the hand
    assert any("pd_node_right" in b for b in gates.hand_blockers(console, "right", ros, starting=True))
    hand.update(angle_set_publishers=1, angle_set_publisher_nodes=["motion_acq_hand_right"])
    assert gates.hand_blockers(console, "right", ros, starting=False) == []
    hand.update(angle_set_publishers=2, angle_set_publisher_nodes=["motion_acq_hand_right", "pd_node_right"])
    assert gates.hand_blockers(console, "right", ros, starting=False)
    hand.update(angle_set_publishers=1, angle_set_publisher_nodes=[])  # names not read: never assume ours
    assert gates.hand_blockers(console, "right", ros, starting=False)
    ros["domain"] = "177"  # left over from fake mode
    assert any("확인 중" in b for b in gates.hand_blockers(console, "right", ros, starting=True))
    ros.update(domain="126", hands={"right": {"driver": False}})
    assert any("s2r 콘솔" in b for b in gates.hand_blockers(console, "right", ros, starting=True))


def test_closing_console_starts_nothing(console):
    console.begin_shutdown()
    assert "종료" in console.start("mock_quest")["error"]


def test_mode_change_refused_while_running(console, monkeypatch):
    monkeypatch.setattr(console.sup, "running", lambda: ["head"])
    with pytest.raises(units.UnitError):
        console.set_mode("real")


def test_snapshot_shape(console):
    snap = console.snapshot()
    assert snap["mode"] == "fake" and snap["station"]["name"] == "arm4090"
    assert {"arm", "record", "head", "hand_right", "calib_left", "quest_view", "mock_quest"} <= set(snap["units"])


# -- HTTP guard -------------------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_http_guard(console):
    from aiohttp import ClientSession
    from aiohttp.test_utils import TestServer

    from motion_acq.console.server import build_app

    async def body():
        port = _free_port()
        server = TestServer(build_app(console, port=port), host="127.0.0.1", port=port)
        await server.start_server()
        base = f"http://127.0.0.1:{port}"
        try:
            async with ClientSession() as http:
                async with http.get(f"{base}/api/ping") as r:
                    assert r.status == 200 and (await r.json())["app"] == "macq-console"
                async with http.get(f"{base}/api/ping", headers={"Host": "evil.example"}) as r:
                    assert r.status == 403
                async with http.post(f"{base}/api/stop_all", json={}) as r:
                    assert r.status == 403  # no X-Macq-Console header
                hdr = {"X-Macq-Console": "1"}
                async with http.post(f"{base}/api/stop_all", json={}, headers={**hdr, "Origin": "http://evil"}) as r:
                    assert r.status == 403
                async with http.post(f"{base}/api/stop_all", json={}, headers=hdr) as r:
                    assert r.status == 200 and (await r.json())["ok"]
                async with http.post(f"{base}/api/start", json={"key": "nope"}, headers=hdr) as r:
                    assert not (await r.json())["ok"]
                async with http.get(f"{base}/") as r:
                    assert "macq" in await r.text()
        finally:
            await server.close()

    asyncio.run(body())
    assert (Path(console.log_root) / "intents.jsonl").exists()


# -- simplified flow (body view) -----------------------------------------------------------------------

def test_quest_view_fake_is_a_test_pattern_without_the_pose_server():
    fake = units.quest_view(ARM4090, "fake").argv
    assert "--test-pattern" in fake and "--no-pose-server" in fake
    real = units.quest_view(ARM4090, "real").argv
    assert "--test-pattern" not in real and "--no-pose-server" not in real


def test_quest_view_sends_the_size_the_recorder_expects():
    # 10.11: 848x480 keeps the D435i colour sensor's full width (70 deg); 640x480 cropped it to 55.7 deg
    assert ARM4090.quest_view_size == (848, 480)
    for mode in ("real", "fake"):
        argv = units.quest_view(ARM4090, mode).argv
        assert argv[argv.index("--width") + 1] == "848" and argv[argv.index("--height") + 1] == "480"



def test_head_mirror_toggle_is_kept_and_starts_the_head_mirrored(console):
    """11.03 user: neck card mirror toggle, saved and applied when the head starts."""
    assert "--mirror" not in console.build("head").argv  # default off
    assert console.action("head_mirror:on")["ok"]
    assert "--mirror" in console.build("head").argv
    assert Console(ARM4090, "fake", log_root=console.log_root, probes=False, listen=False).settings["head_mirror"] is True
    assert console.action("head_mirror:off")["ok"]
    assert "--mirror" not in console.build("head").argv
    assert not console.action("head_mirror:bogus")["ok"]
    assert console.snapshot()["head_mirror_running"] is None  # head not running

def test_headset_view_toggle_is_kept_and_sent_to_a_running_quest_view(console, monkeypatch):
    """11.02 user: the console switches the headset between the room and the head camera."""
    from motion_acq.console import probes

    argv = console.build("quest_view").argv
    assert argv[argv.index("--view") + 1] == "pip"  # default (11.02 user: room + robot camera window)
    assert console.action("headset_view:camera")["ok"]  # not running: saved for the next start
    argv = console.build("quest_view").argv
    assert argv[argv.index("--view") + 1] == "camera"
    assert Console(ARM4090, "fake", log_root=console.log_root, probes=False, listen=False).settings["headset_view"] == "camera"
    sent = []
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "quest_view")
    monkeypatch.setattr(probes, "view_request", lambda view, timeout=2.0: sent.append(view) or {"ok": True, "view": view})
    assert console.action("headset_view:passthrough")["ok"] and sent == ["passthrough"]
    assert console.action("headset_view:pip")["ok"] and sent == ["passthrough", "pip"]
    monkeypatch.setattr(probes, "view_request", lambda view, timeout=2.0: None)
    assert not console.action("headset_view:camera")["ok"]  # quest-view did not answer
    assert not console.action("headset_view:bogus")["ok"]


def test_record_takes_the_head_camera_from_quest_view(tmp_path):
    launch = units.record(ARM4090, "real", "both", 0.5, streams={"head": 47101}, task="t", episodes=1,
                          output_dir=tmp_path, cameras=("head",))
    argv = list(launch.argv)
    assert "--skip-cameras" not in argv and argv[argv.index("--cameras") + 1] == "head"
    assert ARM4090.cameras == ("head", "right_wrist", "left_wrist") and ARM5080.cameras == ()
    assert ARM4090.camera_type("head") == "quest-view" and ARM4090.camera_type("right_wrist") == "opencv"


def test_quest_source_follows_the_mode(console, monkeypatch):
    from motion_acq.console import gates

    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "quest_view")
    assert gates.quest_source(console) is None  # fake quest-view = test pattern, no poses
    console.set_mode("real")
    assert gates.quest_source(console) == "view"


def test_quest_offhead_wakes_then_connects_and_starts(console, monkeypatch):
    # 10.11 user: [안 쓰고 시작] sets up without wearing the headset
    console.set_mode("real")
    calls = []
    monkeypatch.setattr(console, "_spawn_task", lambda launch: calls.append(launch.argv[-1]) or launch.key)
    monkeypatch.setattr(console, "_wait_exit", lambda key, timeout_s: 0)
    monkeypatch.setattr(console, "_quest_users_check", lambda: None)
    monkeypatch.setattr(console.sup, "is_running", lambda key: False)
    monkeypatch.setattr(console, "_quest_connect", lambda: calls.append("connect") or "connect")
    monkeypatch.setattr(console, "_quest_start", lambda: calls.append("start") or "start")
    assert console._quest_offhead() == "근접 센서 끔 / connect / start"
    assert calls == ["unworn", "connect", "start"]
    calls.clear()
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "quest_view")
    console._quest_offhead()
    assert calls == ["unworn", "start"]  # the page is already open


def test_webxr_arm_needs_the_direction_check(console, monkeypatch):
    console.set_mode("real")
    data = _fresh({"can": {"right": {"port": "can0", "up": True, "fd": True}}, "front": {"set": True}})
    monkeypatch.setattr(console, "probe_raw", lambda name: data.get(name))
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "quest_view")
    monkeypatch.setattr(console.sup, "send_key", lambda key, text: None)
    assert "방향 확인" in console.send_key("arm", " ")["error"]  # 10.11: checked at Space, not at start
    monkeypatch.setattr(console.direction, "stop", lambda: None)
    assert console.action("direction:ok")["ok"] and console.settings["webxr_arm_ok"]
    assert console.send_key("arm", " ")["ok"]
    console.action("direction:reset")
    assert "방향 확인" in console.send_key("arm", " ")["error"]


def test_hand_home_asks_once_for_driver_node_and_command(console, monkeypatch):
    """10.11 user: each hand on its own: [홈] / [따라가기] bring up what is missing, then the command."""
    console.set_mode("real")
    monkeypatch.setattr(console, "_hand_precheck", lambda side, **_: [])
    monkeypatch.setattr(console, "_hand_driver_present", lambda side: False)
    console.update_settings({"user": "op1"})
    jobs = {}
    monkeypatch.setattr(console, "_job", lambda name, fn: jobs.update({name: fn}) or {"ok": True})
    reply = console.action("hand:right:home")
    assert reply["need_confirm"] and jobs == {}
    lines = reply["command"].split("\n")
    assert "rh56f1_driver.py --side right" in lines[0] and "hand_node" in lines[1] and "hand_command --side right home" in lines[2]
    assert reply["summary"].startswith("드라이버 → 노드 → 홈")
    assert console.action("hand:right:home", confirm=True, token=reply["token"]) == {"ok": True}
    spawned = []
    monkeypatch.setattr(console, "_spawn_task_checked", lambda launch: spawned.append(launch.key))
    monkeypatch.setattr(console, "_wait_exit", lambda key, timeout_s: 0)
    monkeypatch.setattr(console, "_wait_hand", lambda *a, **k: None)
    jobs["hand_right"]()
    assert spawned == ["ecat_right", "hand_right", "task_hand_home_right"]
    assert not console.action("hand:right:dance")["ok"]


def test_hand_follow_on_a_running_node_is_just_the_command(console, monkeypatch):
    console.set_mode("real")
    monkeypatch.setattr(console, "_hand_precheck", lambda side, **_: [])
    monkeypatch.setattr(console, "_hand_driver_present", lambda side: True)
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "hand_left")
    console.update_settings({"user": "op1"})
    reply = console.action("hand:left:follow")
    assert "rh56f1_driver.py" not in reply["command"] and "hand_node" not in reply["command"]
    assert reply["summary"].startswith("따라가기.") and "hand_command --side left follow" in reply["command"]


def test_hand_off_waits_only_for_its_own_arm(console, monkeypatch):
    console.set_mode("real")
    running = {"hand_left", "hand_right", "arm_right"}
    monkeypatch.setattr(console.sup, "is_running", lambda key: key in running)
    stopped = []
    monkeypatch.setattr(console, "stop", lambda key: stopped.append(key) or {"ok": True})
    # 10.11 user: each hand turns off on its own, arm on or off
    assert console.action("hand_off:right")["ok"] and console.action("hand_off:left")["ok"]
    assert stopped == ["hand_right", "hand_left"]


def test_arm_rest_waits_for_its_hand_node(console, monkeypatch):
    """The rest path needs the hand at the fist, confirmed by its node: [차렷] asks for [주먹] first."""
    console.set_mode("real")
    running = {"arm_right", "hand_left"}
    monkeypatch.setattr(console.sup, "is_running", lambda key: key in running)
    monkeypatch.setattr(console.sup, "stop", lambda key: True)
    reply = console.stop("arm_right")
    assert not reply["ok"] and "[주먹]" in reply["error"] and "오른손" in reply["error"]
    running.add("hand_right")
    assert console.stop("arm_right")["ok"]


def test_one_arm_units_run_together_but_not_with_everything_at_once(console, monkeypatch):
    console.set_mode("real")
    probes_now = _fresh({"can": {"right": {"port": "can0", "up": True, "fd": True},
                                 "left": {"port": "can1", "up": False, "fd": False}}})
    monkeypatch.setattr(console, "probe_raw", lambda name: probes_now.get(name))
    console.update_settings({"arm_side": "both"})
    assert console.blockers("arm_right") == []                  # its own CAN only
    assert any("can1" in b for b in console.blockers("arm_left"))
    running = {"arm_left"}
    monkeypatch.setattr(console.sup, "is_running", lambda key: key in running)
    assert console.blockers("arm_right") == []
    assert any("arm_left 실행 중" in b for b in console.blockers("arm"))
    assert any("arm_left 실행 중" in b for b in console.blockers("record"))
    running = {"arm"}
    assert any("arm 실행 중" in b for b in console.blockers("arm_right"))
    assert console.arms_on("left") == ["arm"]
    assert console.build("arm_left").argv[console.build("arm_left").argv.index("--side") + 1] == "left"
    assert {"arm_right", "arm_left"} <= set(console.unit_keys())


def test_everything_at_once_puts_the_hands_back_to_auto(console, monkeypatch):
    """A hand left at [홈] / [따라가기] from the one-by-one check follows its arm again in [전체 시작]."""
    console.set_mode("real")
    console.update_settings({"user": "op1", "arm_side": "both"})
    monkeypatch.setattr(console, "blockers", lambda key: [])
    monkeypatch.setattr(console.sup, "is_running", lambda key: key in ("hand_right", "hand_left"))
    recs = {"right": {"mode": "enabled", "manual": "home"}, "left": {"mode": "enabled", "manual": None}}
    for side in ("right", "left"):
        monkeypatch.setitem(console.hand_udp, side, type("Udp", (), {"get": lambda self, s=side: recs[s]})())
    jobs = {}
    monkeypatch.setattr(console, "_job", lambda name, fn: jobs.update({name: fn}) or {"ok": True})
    reply = console.start("arm")
    assert "hand_command --side right auto" in reply["command"] and "--side left auto" not in reply["command"]
    assert console.start("arm", confirm=True, token=reply["token"]) == {"ok": True}
    spawned = []
    monkeypatch.setattr(console, "_spawn_task", lambda launch: spawned.append(launch.key) or launch.key)
    monkeypatch.setattr(console, "_spawn_task_checked", lambda launch: spawned.append(launch.key))
    monkeypatch.setattr(console, "_wait_exit", lambda key, timeout_s: 0)
    monkeypatch.setattr(console, "_wait_hand", lambda *a, **k: None)
    jobs["arm"]()
    assert spawned == ["task_hand_auto_right", "arm"]
    one = console.start("arm_right")                            # one arm alone keeps the operator's choice
    assert " auto" not in one.get("command", "")


def test_hand_driver_command_matches_s2r(tmp_path):
    launch = units.hand_driver(ARM4090, "real", "left")
    assert launch.key == "ecat_left" and launch.moves_robot and launch.env["ROS_DOMAIN_ID"] == "126"
    assert launch.argv[-1].endswith("rh56f1_driver.py --side left")
    with pytest.raises(units.UnitError):
        units.hand_driver(ARM4090, "fake", "left")


def test_driver_off_refused_while_the_hand_node_runs(console, monkeypatch):
    console.set_mode("real")
    monkeypatch.setattr(console.sup, "is_running", lambda key: key in ("hand_right", "ecat_right"))
    assert "끄기" in console.action("driver_off:right")["error"]


def test_stop_all_stops_hands_only_after_the_arms(console, monkeypatch):
    import threading as _threading

    state = {"arm": True, "hand_right": True, "ecat_right": True, "head": True}
    signals = []

    def stop(key):
        signals.append(key)
        if key.startswith("hand_"):
            state[key] = False  # the node opens the hand and exits
        return True

    monkeypatch.setattr(console.sup, "running", lambda: [k for k, v in state.items() if v])
    monkeypatch.setattr(console.sup, "is_running", lambda key: state.get(key, False))
    monkeypatch.setattr(console.sup, "stop", stop)
    started = []
    monkeypatch.setattr(_threading, "Thread", lambda target, **kw: started.append(target) or
                        type("T", (), {"start": lambda self: None})())
    reply = console.stop_all()
    assert set(reply["stopped"]) == {"arm", "head"} and set(reply["later"]) == {"hand_right", "ecat_right"}
    assert "hand_right" not in signals
    state.update(arm=False, head=False)  # the arm reached rest
    started[0]()
    assert signals[-2:] == ["hand_right", "ecat_right"]


def test_record_checklist_lists_every_stream(console, monkeypatch):
    monkeypatch.setattr(console.sup, "running", lambda: ["mock_quest", "quest_view", "head"])
    monkeypatch.setattr(console.sup, "is_running", lambda key: key in ("mock_quest", "quest_view", "head"))
    items = {i["name"]: i["ok"] for i in console.record_checklist()}
    assert items["Quest 자세"] and items["카메라 영상"] and items["목"] and items["로봇 팔"]
    assert not items["로봇 오른손"] and not items["로봇 왼손"]


def test_direction_describe():
    import numpy as np

    from motion_acq.console.direction import describe

    assert describe(np.array([0.12, 0.01, 0.0]))["main"] == "앞 12 cm"
    assert describe(np.array([0.0, -0.05, 0.01]))["main"] == "오른 5 cm"
    assert describe(np.array([0.0, 0.0, 0.005]))["main"] == "거의 그대로"


STREAMER_FAILURE_10_04 = """[21:24:17] ERROR - OpenArm command streamer failed: OpenArm right joint7 following error 0.351 rad exceeds 0.350 rad.
[21:24:17] ERROR - Arms not returned home (streamer failed: OpenArmJointStreamer failed).
Traceback (most recent call last):
  File "/home/user/rl_ws/motion_acq/src/motion_acq/real/openarm/driver.py", line 467, in _run
    raise RuntimeError(
RuntimeError: OpenArm right joint7 following error 0.351 rad exceeds 0.350 rad.

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/home/user/rl_ws/motion_acq/src/motion_acq/real/streamer.py", line 179, in raise_if_failed
    raise RuntimeError(f"{type(self).__name__} failed") from self._error
RuntimeError: OpenArmJointStreamer failed""".splitlines()


def test_error_line_is_the_root_cause_of_a_chained_traceback():
    """10.04: the console showed 'OpenArmJointStreamer failed' instead of the following error."""
    assert phases.error_line(STREAMER_FAILURE_10_04) == "OpenArm right joint7 following error 0.351 rad exceeds 0.350 rad."
    single = ["Traceback (most recent call last):", '  File "x.py", line 1, in <module>',
              "motion_acq.real.openarm.home_path.HomePathError: right j5 15.5 deg from rest"]
    assert phases.error_line(single) == "right j5 15.5 deg from rest"
    assert phases.error_line(["SystemExit: no glove samples"]) == "no glove samples"


def test_untracked_headset_at_space_is_shown():
    lines = ["Space pressed; starting right.",
             "[22:30:01] WARNING - Headset not tracked: right not started (robot forward comes from the headset heading)."]
    assert phases.phase("arm", lines) == ("warn", "헤드셋 추적 안 됨: 팔 시작 안 함 (헤드셋을 쓰거나, 벗고 쓰면 깨운 채 로봇 앞을 보게 두고 Space 다시)")


def test_error_line_ignores_an_earlier_caught_traceback():
    caught = ["[21:22:56] ERROR - Rerun logging failed", "Traceback (most recent call last):",
              '  File "record.py", line 964, in log', "ConnectionError: rerun viewer closed",
              "[21:23:00] INFO - Teleop timer started."]
    assert phases.error_line(caught + STREAMER_FAILURE_10_04) == (
        "OpenArm right joint7 following error 0.351 rad exceeds 0.350 rad.")


def test_error_line_finds_the_cause_when_the_tail_starts_inside_it():
    cut = STREAMER_FAILURE_10_04[STREAMER_FAILURE_10_04.index("    raise RuntimeError("):]
    assert phases.error_line(cut) == "OpenArm right joint7 following error 0.351 rad exceeds 0.350 rad."


def test_hand_link_closes_the_hands_before_the_arm_path(monkeypatch):
    """10.06 user: fist -> arm home -> hand open. A real UDP round trip with a scripted hand node."""
    import json
    import socket
    import threading

    from motion_acq.hand_link import HandLink, HandLinkError, hand_link_reply, parse_arm_message

    hand = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    hand.bind(("127.0.0.1", 0))
    hand.settimeout(0.05)
    port = hand.getsockname()[1]
    seen, closed_after = [], 3   # the hand reports the fist on its 3rd message
    stop = threading.Event()

    def node():
        while not stop.is_set():
            try:
                data, sender = hand.recvfrom(4096)
            except OSError:
                continue
            seen.append(parse_arm_message(data))
            hand.sendto(hand_link_reply("right", at_rest=len(seen) >= closed_after, mode="enabled",
                                        phase="rest", fault=None), sender)

    thread = threading.Thread(target=node, daemon=True)
    thread.start()
    link = HandLink({"right": port}, wait_s=2.0, answer_s=1.0, beat_s=0.05)
    try:
        link.require_rest(["right", "left"])        # left has no link: ignored
        assert seen and set(seen) == {"path"}
        link.announce("home", ["right"])
        time.sleep(0.2)
        assert seen[-1] == "home"
    finally:
        link.close()
        stop.set()
        thread.join(1.0)
        hand.close()
    silent = HandLink({"right": port}, wait_s=1.0, answer_s=0.2, beat_s=0.05)
    try:
        with pytest.raises(HandLinkError, match="응답하지"):
            silent.require_rest(["right"])
    finally:
        silent.close()
    assert parse_arm_message(json.dumps({"arm": "dance"}).encode()) is None


def test_arm_start_brings_up_the_hands_first_in_one_approval(console, monkeypatch):
    """10.06 user: [팔 시작] = hands fist -> rest -> home -> fingers; the hand nodes come up with the arm."""
    console.set_mode("real")
    console.update_settings({"user": "op1", "arm_side": "right"})
    monkeypatch.setattr(console, "blockers", lambda key: [])
    monkeypatch.setattr(console, "_hand_precheck", lambda side, **_: [])
    monkeypatch.setattr(console, "_hand_driver_present", lambda side: False)
    jobs = []
    monkeypatch.setattr(console, "_job", lambda name, fn: jobs.append(name) or {"ok": True})
    reply = console.start("arm")
    assert reply["need_confirm"] and "주먹" in reply["summary"]
    lines = reply["command"].splitlines()
    assert "rh56f1_driver.py --side right" in lines[0] and "arm_link_port:=47161" in reply["command"]
    assert "teleop-real" in lines[-1] or "--side right" in lines[-1]
    assert console.start("arm", confirm=True, token=reply["token"]) == {"ok": True} and jobs == ["arm"]
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "hand_right")   # node already up
    assert "rh56f1_driver" not in console.start("arm")["command"]


def test_one_arm_home_closes_its_hand_without_the_glove(console, monkeypatch):
    """10.11 user, option B: one arm's [홈] goes without the Nova; its hand comes up, closes to the fist and
    stays closed at home (the fist command after the node is up, before the arm)."""
    from motion_acq.console import gates

    console.set_mode("real")
    console.update_settings({"user": "op1"})
    monkeypatch.setattr(console, "blockers", lambda key: [])
    asked = []
    monkeypatch.setattr(console, "_hand_precheck", lambda side, need_glove: asked.append(need_glove) or [])
    monkeypatch.setattr(console, "_hand_driver_present", lambda side: False)
    jobs = {}
    monkeypatch.setattr(console, "_job", lambda name, fn: jobs.update({name: fn}) or {"ok": True})
    reply = console.start("arm_left")
    assert asked == [False] and "장갑 필요 없음" in reply["summary"]
    lines = reply["command"].splitlines()
    assert "rh56f1_driver.py --side left" in lines[0] and "hand_command --side left fist" in lines[2] and "--side left" in lines[3]
    assert console.start("arm_left", confirm=True, token=reply["token"]) == {"ok": True}
    spawned = []
    monkeypatch.setattr(console, "_spawn_task", lambda launch: spawned.append(launch.key) or launch.key)
    monkeypatch.setattr(console, "_spawn_task_checked", lambda launch: spawned.append(launch.key))
    monkeypatch.setattr(console, "_wait_exit", lambda key, timeout_s: 0)
    monkeypatch.setattr(console, "_wait_hand", lambda *a, **k: None)
    jobs["arm_left"]()
    assert spawned == ["ecat_left", "hand_left", "task_hand_fist_left", "arm_left"]
    # a running hand left at [홈]: closed again; one already at [주먹]: nothing to send
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "hand_left")
    rec = {"mode": "enabled", "manual": "home"}
    monkeypatch.setitem(console.hand_udp, "left", type("Udp", (), {"get": lambda self: rec})())
    assert "hand_command --side left fist" in console.start("arm_left")["command"]
    rec["manual"] = "fist"
    assert "hand_left/command" not in console.start("arm_left").get("command", "")
    # the glove only blocks following
    ros = {"domain": "126", "at": time.time(), "glove_topics": {},
           "hands": {"left": {"driver": True, "angle_set_publishers": 0, "angle_set_publisher_nodes": []}}}
    assert gates.hand_blockers(console, "left", ros, starting=True) == []
    assert any("장갑" in b for b in gates.hand_blockers(console, "left", ros, starting=True, need_glove=True))


def test_hand_fist_is_a_command_and_hand_off_works_with_the_arm_on(console, monkeypatch):
    console.set_mode("real")
    monkeypatch.setattr(console, "_hand_precheck", lambda side, need_glove: [] if not need_glove else ["glove"])
    monkeypatch.setattr(console, "_hand_driver_present", lambda side: True)
    monkeypatch.setattr(console.sup, "is_running", lambda key: key in ("hand_right", "arm_right"))
    reply = console.action("hand:right:fist")
    assert reply["need_confirm"] and "hand_command --side right fist" in reply["command"]
    assert console.action("hand:right:follow") == {"ok": False, "error": "glove"}
    stopped = []
    monkeypatch.setattr(console, "stop", lambda key: stopped.append(key) or {"ok": True})
    assert console.action("hand_off:right")["ok"] and stopped == ["hand_right"]


def test_glove_topic_needs_a_publisher_not_just_the_name(monkeypatch):
    """10.11 arm4090: the left glove driver died; the hand node's subscription still listed the topic."""
    from motion_acq.console import probes

    out = ("@@list\n/senseglove/glove00782/rh/senseglove_states\n/senseglove/glove00795/lh/senseglove_states\n"
           "@@glove_right\nType: x\nPublisher count: 1\nSubscription count: 1\n"
           "@@glove_left\nType: x\nPublisher count: 0\nSubscription count: 1\n")
    monkeypatch.setattr(probes, "run", lambda argv, timeout, env: out)
    ros = probes.ros_state(units.Station.load("arm4090"), "real")
    assert ros["glove_topics"] == {"right": True, "left": False}


def test_space_needs_the_robot_front_in_headset_view(console, monkeypatch):
    """10.11: arms take forward from the front set once per VR session; Space waits for it."""
    console.set_mode("real")
    console.settings["webxr_arm_ok"] = True
    data = _fresh({"can": {"right": {"port": "can0", "up": True, "fd": True}}, "front": {"set": False}})
    monkeypatch.setattr(console, "probe_raw", lambda name: data.get(name))
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "quest_view")
    monkeypatch.setattr(console.sup, "send_key", lambda key, text: None)
    assert "정면 맞추기" in console.send_key("arm", " ")["error"]
    data["front"] = {"set": True}
    assert console.send_key("arm", " ")["ok"]


def test_front_button_asks_quest_view(console, monkeypatch):
    from motion_acq.console import probes

    console.set_mode("real")
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "quest_view")
    spoken = []
    monkeypatch.setattr("motion_acq.utils.speech.say", lambda text, **kw: spoken.append(text))
    monkeypatch.setattr(probes, "front_request", lambda method="GET", timeout=0.5: {"ok": True, "text": "정면 저장됨"})
    assert console._quest_front() == "정면 저장됨" and spoken == ["정면 저장"]
    monkeypatch.setattr(probes, "front_request",
                        lambda method="GET", timeout=0.5: {"ok": False, "text": "고개가 움직였습니다 (9°): 다시"})
    with pytest.raises(RuntimeError, match="고개가"):
        console._quest_front()


def test_solo_starts_what_is_missing_with_one_confirmation(console, monkeypatch):
    """10.12 user: one button for the neck, the hands and the recorder (both arms), then the run."""
    monkeypatch.setattr("motion_acq.console.gates.quest_source", lambda c: "mock")
    monkeypatch.setattr(console, "blockers", lambda key: [])
    monkeypatch.setattr(console.sup, "is_running", lambda key: False)
    monkeypatch.setattr(console, "_arm_hands_plan",
                        lambda arm, also_running=frozenset(): (("right", "left"), [arm], ""))
    runs = []
    monkeypatch.setattr(console, "_solo_job", lambda launches, sides, seconds: runs.append(
        ([launch.key for launch in launches], sides, seconds)) or "done")
    reply = console.solo()
    if reply.get("need_confirm"):  # fake mode moves no robot: no confirmation needed
        reply = console.solo(confirm=True, token=reply["token"])
    assert reply["ok"]
    for _ in range(50):
        if runs:
            break
        time.sleep(0.01)
    assert runs == [(["head", "record"], ("right", "left"), 60)]


def test_solo_records_without_the_recorder_s_own_voice(console, monkeypatch):
    """10.12 user: the recorder's espeak cues overlapped the neural countdown (real mode had them on)."""
    console.set_mode("real")
    monkeypatch.setattr("motion_acq.console.gates.quest_source", lambda c: "mock")
    monkeypatch.setattr(console, "blockers", lambda key: [])
    monkeypatch.setattr(console.sup, "is_running", lambda key: False)
    monkeypatch.setattr(console, "_arm_hands_plan",
                        lambda arm, also_running=frozenset(): (("right", "left"), [arm], ""))
    seen = []
    monkeypatch.setattr(console, "_solo_job", lambda launches, sides, seconds: seen.append(launches) or "done")
    reply = console.solo()
    if reply.get("need_confirm"):
        reply = console.solo(confirm=True, token=reply["token"])
    for _ in range(50):
        if seen:
            break
        time.sleep(0.01)
    record = [launch for launch in seen[0] if launch.key == "record"][0]
    assert record.argv.count("--no-sounds") == 1
    assert console.settings["arm_side"] == "both"


def test_the_recorder_records_the_neck_and_hands_started_with_it(console, monkeypatch):
    """10.12: [혼자 녹화] built the recorder before starting the neck and hands -> --no-sidecars."""
    monkeypatch.setattr(console.sup, "is_running", lambda key: False)
    monkeypatch.setattr(console, "_hand_precheck", lambda side, need_glove: [])
    monkeypatch.setattr(console, "_hand_driver_present", lambda side: True)
    console.update_settings({"arm_side": "both"})
    sides, launches, _ = console._arm_hands_plan(console.build("record"), frozenset({"head"}))
    argv = launches[-1].argv
    assert launches[-1].key == "record" and "--no-sidecars" not in argv
    assert {argv[i + 1] for i, a in enumerate(argv) if a == "--sidecar"} == {
        "head=47101", "hand_right=47111", "hand_left=47112"}


def test_the_recorder_alone_records_only_what_runs(console, monkeypatch):
    monkeypatch.setattr(console.sup, "is_running", lambda key: False)
    assert "--no-sidecars" in console.build("record").argv


def test_solo_refuses_while_an_arm_unit_runs(console, monkeypatch):
    monkeypatch.setattr("motion_acq.console.gates.quest_source", lambda c: "mock")
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "arm_right")
    reply = console.solo()
    assert not reply["ok"] and "arm_right" in reply["error"]


def test_solo_length_is_a_setting():
    from motion_acq.console import core

    assert core.DEFAULT_SETTINGS["solo_s"] == 60


def test_record_takes_the_wrist_cameras_without_quest_view(tmp_path, monkeypatch):
    """bumsu 11.16: wrist D405s record in real mode even when quest-view is off; fake mode opens no camera."""
    for mode, quest_view, expected in (("real", False, "right_wrist,left_wrist"),
                                       ("real", True, "head,right_wrist,left_wrist"),
                                       ("fake", True, "head"), ("fake", False, None)):
        console = Console(ARM4090, mode, log_root=tmp_path / f"{mode}{quest_view}", probes=False, listen=False)
        monkeypatch.setattr(console.sup, "is_running", lambda key, qv=quest_view: qv and key == "quest_view")
        argv = console.build("record").argv
        got = argv[argv.index("--cameras") + 1] if "--cameras" in argv else None
        assert got == expected, (mode, quest_view, got)


def test_quit_stops_gloves_only_in_real_mode_and_after_the_hands(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(core.subprocess, "run", lambda argv, **kw: calls.append(argv) or
                        core.subprocess.CompletedProcess(argv, 0, "SenseCom stopped\n", ""))
    assert Console(ARM4090, "fake", log_root=tmp_path / "f", probes=False, listen=False).stop_gloves() == ""
    real = Console(ARM4090, "real", log_root=tmp_path / "r", probes=False, listen=False)
    monkeypatch.setattr(real.sup, "running", lambda: ["hand_right"])
    assert "남김" in real.stop_gloves() and not calls
    monkeypatch.setattr(real.sup, "running", lambda: [])
    assert real.stop_gloves() == "장갑 정리: SenseCom stopped"
    assert calls[0][-1] == "down"


# -- bumsu 11.18: Quest and cameras on the vision PC ------------------------------------------------

def _remote_command(argv) -> str:
    assert argv[0] == "ssh" and "BatchMode=yes" in argv and argv[-2] == "user@192.168.0.40"
    return argv[-1]


def test_vision_pc_is_used_in_real_mode_only():
    assert SPLIT.vision["host"] == "192.168.0.40" and ARM4090.vision is None
    real = units.quest_view(SPLIT, "real")
    assert real.remote and real.pty and real.argv[1] == "-tt"
    command = _remote_command(real.argv)
    assert command.startswith('cd "$HOME"/bumsu/motion_acq_vision && exec env ')
    assert "MACQ_STATION=arm4090" in command and "PYTHONUNBUFFERED=1" in command
    assert ".venv/bin/macq quest-view" in command and "--bind 192.168.0.40 --allow 192.168.0.50" in command
    fake = units.quest_view(SPLIT, "fake")
    assert not fake.remote and fake.argv[0] == units.MACQ and "--bind" not in fake.argv


def test_vision_pc_poses_for_head_arms_and_recorder(tmp_path):
    head = units.head(SPLIT, "real")  # 11.20 user: the neck U2D2 stays on the vision PC (s2r layout)
    assert head.remote and head.pty and head.moves_robot
    command = _remote_command(head.argv)
    assert ".venv/bin/macq head --backend real" in command
    assert ("--udp-target 192.168.0.40:47121 --udp-target 192.168.0.50:47131 --udp-target 192.168.0.50:47101 "
            "--quest-ip 192.168.0.40") in command
    fake_head = units.head(SPLIT, "fake")
    assert not fake_head.remote and fake_head.argv[0] == units.MACQ
    record = units.record(SPLIT, "real", "both", 0.5, streams={}, task="t", episodes=1, output_dir=tmp_path)
    assert record.argv[record.argv.index("--quest-ip") + 1] == "192.168.0.40" and "--skip-cameras" in record.argv
    assert "--quest-ip" not in units.head(SPLIT, "fake").argv
    assert "--quest-ip" not in units.arm(SPLIT, "fake", "right", 0.5).argv


def test_quest_tasks_and_record_video_run_on_the_vision_pc():
    task = units.quest_task(SPLIT, "page")
    assert not task.remote and task.argv[1] == "-T"
    assert _remote_command(task.argv).endswith("bash scripts/quest_usb.sh page")
    video = units.record_video(SPLIT, "real", "arm4090_20261118_100000_video")
    assert video.remote and not video.moves_robot
    assert _remote_command(video.argv).endswith(".venv/bin/macq record-video --cameras head,right_wrist,left_wrist "
                                                "--output-dir outputs/arm4090_20261118_100000_video "
                                                "--control-port 47130")
    with pytest.raises(units.UnitError):
        units.record_video(SPLIT, "fake", "x")
    with pytest.raises(units.UnitError):
        units.record_video(ARM4090, "real", "x")


def test_remote_stop_is_ctrl_c_on_the_pty(tmp_path):
    """ssh -tt forwards Ctrl+C as SIGINT; a SIGINT to ssh itself would only drop the link."""
    sup = Supervisor(tmp_path, tmp_path / "running.json")
    script = ("import signal, sys, time, tty\n"
              "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"  # stands in for ssh: ignores the group SIGINT
              "tty.setraw(sys.stdin.fileno())\n"  # and, like ssh -tt, passes Ctrl+C through as a byte
              "print('ready', flush=True)\n"
              "c = sys.stdin.read(1)\n"
              "print('got', repr(c), flush=True)\n")
    child = sup.start("quest_view", [sys.executable, "-c", script], cwd=tmp_path, env={}, pty=True, remote=True)
    assert _wait(lambda: "ready" in sup.log_tail("quest_view"))
    assert sup.stop("quest_view") is True and sup.stop("quest_view") is False
    assert _wait(lambda: not child.alive())
    assert "got '\\x03'" in " ".join(sup.log_tail("quest_view"))


def test_record_in_split_mode_has_no_cameras_and_starts_record_video(tmp_path, monkeypatch):
    console = Console(SPLIT, "real", log_root=tmp_path, probes=False, listen=False)
    monkeypatch.setattr(console.sup, "is_running", lambda key: key == "quest_view")
    monkeypatch.setattr(console.sup, "running", lambda: ["quest_view"])
    launch = console.build("record")
    assert "--cameras" not in launch.argv and "--skip-cameras" in launch.argv
    i = launch.argv.index("--video-control")  # 11.19: the vision PC cuts video episodes where the recorder does
    assert launch.argv[i + 1] == "192.168.0.40:47130"
    started = []
    monkeypatch.setattr(console, "_spawn", lambda l, confirmed=False: started.append(l) or {"ok": True})
    assert console._start_record_video(launch)["ok"]
    out = Path(launch.argv[launch.argv.index("--output-dir") + 1]).name
    assert started[0].key == "record_video" and f"outputs/{out}_video" in started[0].argv[-1]
    camera = next(i for i in console.record_checklist() if i["name"] == "카메라 영상")
    assert camera["ok"] and "192.168.0.40" in camera["detail"]


def test_quest_view_url_follows_the_mode(monkeypatch):
    monkeypatch.setattr(probes, "_VISION", (SPLIT, lambda: "real"))
    assert probes.quest_view_url() == "http://192.168.0.40:8787"
    monkeypatch.setattr(probes, "_VISION", (SPLIT, lambda: "fake"))
    assert probes.quest_view_url() == probes.QUEST_VIEW_URL


def test_remote_quest_probe_parses_the_vision_pc_reply(monkeypatch):
    monkeypatch.setattr(probes, "run", lambda argv, timeout=5.0, env=None: 'noise\n[{"ready": true, "text": "ok"}, null]\n')
    assert probes.remote_quest(SPLIT) == ({"ready": True, "text": "ok"}, None)
    monkeypatch.setattr(probes, "run", lambda argv, timeout=5.0, env=None: "")
    quest, port = probes.remote_quest(SPLIT)
    assert quest["ready"] is False and "ssh" in quest["text"] and port is None


def test_remote_head_mirror_is_seen_in_the_ssh_command():
    """11.20: the split head's --mirror sits inside the ssh command string."""
    argv = units.head(SPLIT, "real", mirror=True).argv
    assert "--mirror" not in argv and any("--mirror" in a.split() for a in argv)
