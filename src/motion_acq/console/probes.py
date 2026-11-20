"""Read-only station state for the console: Quest link, CAN, head port, RT, gloves, hand driver.

Nothing here writes to a device. Two background threads poll: a fast one
(adb, CAN, port holders, SenseCom, gloves) and a slow one for ROS 2 (topic list
and publisher counts on the station domain, where the s2r console runs the
RH56F1 EtherCAT driver). The head and hand processes also send their records
to the console's UDP ports (LatestUdp).
"""

from __future__ import annotations

import json
import re
import os
import shlex
import socket
import subprocess
import threading
import time
from pathlib import Path

from motion_acq.console.units import FAKE_DOMAIN, ROOT, SIDES, Station, real_vision, remote_argv

FAST_PERIOD_S = 2.5
ROS_PERIOD_S = 6.0
QUEST_TCP = "tcp:65432"
VIEW_REVERSE = "tcp:8787"
GLOVE_DRIVER_PATTERN = "motion_acq_hand nova2.launch.py"


def run(cmd: list[str], timeout: float = 5.0, env: dict[str, str] | None = None) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              env=None if env is None else {**os.environ, **env}).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


# -- parsers (pure) ----------------------------------------------------------------

def parse_adb_devices(text: str) -> list[str]:
    """States of the listed devices ('device', 'unauthorized', 'no permissions ...')."""
    states = []
    for line in text.splitlines()[1:]:
        parts = line.split(None, 1)
        if len(parts) == 2:
            states.append(parts[1].strip())
    return states


def parse_ip_link(text: str) -> dict:
    up = "state UP" in text or ",UP," in text or ",UP>" in text
    return {"exists": bool(text.strip()), "up": up, "fd": "dbitrate 5000000" in text}


def parse_topic_info(text: str) -> tuple[int | None, int | None]:
    pubs = subs = None
    for line in text.splitlines():
        if line.startswith("Publisher count:"):
            pubs = int(line.split(":", 1)[1])
        elif line.startswith("Subscription count:"):
            subs = int(line.split(":", 1)[1])
    return pubs, subs


def parse_publisher_nodes(text: str) -> list[str]:
    """Node names of the publishers in `ros2 topic info -v` output."""
    nodes, name = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Node name:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("Endpoint type:") and name is not None:
            if line.split(":", 1)[1].strip() == "PUBLISHER":
                nodes.append(name)
            name = None
    return nodes


def parse_sections(text: str) -> dict[str, str]:
    """Split '@@name' delimited output of one bash call."""
    out: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("@@"):
            current = line[2:].strip()
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def parse_ss_listener(text: str) -> dict | None:
    """Owner of a listening socket from `ss -ltnpH` output: {"name", "pid"} (None if nobody listens)."""
    for line in text.splitlines():
        if "users:((" not in line:
            continue
        users = line.split("users:((", 1)[1]
        name = users.split('"')[1] if users.count('"') >= 2 else "?"
        pid = users.split("pid=", 1)[1].split(",", 1)[0] if "pid=" in users else ""
        return {"name": name, "pid": int(pid) if pid.isdigit() else None}
    if text.strip():
        return {"name": "?", "pid": None}  # someone else's socket: ss shows no owner
    return None


def bt_connected(text: str) -> bool:
    return any(line.strip() == "Connected: yes" for line in text.splitlines())


# -- UDP records from head / hand processes ----------------------------------------------

class LatestUdp:
    """Keeps the newest JSON record sent to host:port (0.0.0.0 for the head on the vision PC)."""

    def __init__(self, port: int, host: str = "127.0.0.1") -> None:
        self.port = port
        self.latest: dict | None = None
        self.at = 0.0
        self.error = ""
        self._sock: socket.socket | None = None
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.bind((host, port))
            self._sock.settimeout(0.5)
        except OSError as exc:
            self.error = f"UDP {port}: {exc}"
            self._sock = None
            return
        threading.Thread(target=self._run, daemon=True, name=f"console-udp-{port}").start()

    def _run(self) -> None:
        assert self._sock is not None
        while True:
            try:
                data = self._sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                record = json.loads(data)
            except ValueError:
                continue
            if isinstance(record, dict):
                self.latest, self.at = record, time.monotonic()

    def get(self, max_age_s: float = 2.0) -> dict | None:
        if self.latest is None or time.monotonic() - self.at > max_age_s:
            return None
        return {**self.latest, "age_s": round(time.monotonic() - self.at, 2)}


# -- probes ---------------------------------------------------------------------------------------

def adb_path() -> str:
    from motion_acq.quest_view.devtools import adb_path as _adb

    return _adb()


QUEST_VIEW_URL = "http://127.0.0.1:8787"  # macq quest-view --port default
_VISION: tuple | None = None  # (station, mode getter) of the console's Probes


def quest_view_url() -> str:
    """bumsu 11.18: in real mode quest-view runs on the vision PC (its /front, /view answer the console PC)."""
    vision = real_vision(_VISION[0], _VISION[1]()) if _VISION else None
    return f"http://{vision['host']}:8787" if vision else QUEST_VIEW_URL


def _local_open(request, timeout: float):
    """urlopen for 127.0.0.1 that ignores http_proxy (11.03: a console started with a proxy in its
    environment sent /front to the proxy and every [정면 맞추기] read as "quest-view 가 답하지 않는다")."""
    import urllib.request

    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout)


def front_request(method: str = "GET", timeout: float = 0.5) -> dict | None:
    """quest-view's robot front (10.11): GET the state, POST to keep the headset pose of now.
    None when quest-view does not answer."""
    import urllib.error
    import urllib.request

    request = urllib.request.Request(f"{quest_view_url()}/front", method=method, data=b"" if method == "POST" else None)
    try:
        with _local_open(request, timeout) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return json.loads(exc.read().decode("utf-8") or "{}")
    except (OSError, ValueError):
        return None


def view_request(view: str, timeout: float = 2.0) -> dict | None:
    """Switch the headset view of a running quest-view (POST /view, no restart). None when it does not answer."""
    import urllib.error
    import urllib.request

    request = urllib.request.Request(f"{quest_view_url()}/view", method="POST",
                                     data=json.dumps({"view": view}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with _local_open(request, timeout) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return json.loads(exc.read().decode("utf-8") or "{}")
    except (OSError, ValueError):
        return None


def quest_port_owner() -> dict | None:
    """Who listens on 127.0.0.1:65432: adb (the HandUMI forward), quest-view, the mock, or nobody."""
    return parse_ss_listener(run(["ss", "-ltnpH", "sport = :65432"], timeout=3))


def quest_state() -> dict:
    """The Quest over USB or Wi-Fi (10.12, motion_acq.quest_view.link): ready, link, forwards, awake."""
    from motion_acq.quest_view import link

    adb = adb_path()
    if not Path(adb).exists() and "/" in adb:
        return {"adb": False, "text": "adb 없음"}
    device = link.current()
    wifi = link.saved_wifi()
    out: dict = {"adb": True, "devices": [] if device is None else [device.state],
                 "ready": device is not None and device.state == "device",
                 "link": None if device is None else ("wifi" if device.wifi else "usb"), "wifi_saved": wifi}
    if not out["ready"]:
        out["text"] = ("Quest 가 USB·Wi-Fi 에 없다" if device is None else
                       "헤드셋 안에서 USB 디버깅 허용 필요" if device.state == "unauthorized" else
                       f"adb: {device.state}")
        return out
    assert device is not None
    env = {"ANDROID_SERIAL": device.serial}
    out["serial"] = device.serial
    out["forward"] = QUEST_TCP in run([adb, "forward", "--list"], timeout=4)
    out["reverse"] = VIEW_REVERSE in run([adb, "reverse", "--list"], timeout=4, env=env)
    power = run([adb, "shell", "dumpsys power | grep -m1 mWakefulness="], timeout=4, env=env)
    out["awake"] = None if not power else "Awake" in power
    out["text"] = "연결됨 (Wi-Fi)" if device.wifi else "연결됨 (USB)"
    return out


REMOTE_QUEST_PY = ("import json; from motion_acq.console.probes import quest_state, quest_port_owner; "
                   "print(json.dumps([quest_state(), quest_port_owner()]))")


def remote_quest(station: Station) -> tuple[dict, dict | None]:
    """bumsu 11.18: quest_state() and quest_port_owner() run on the vision PC (the Quest's adb is there)."""
    out = run(list(remote_argv(station, (".venv/bin/python", "-c", REMOTE_QUEST_PY), tty=False)), timeout=8)
    try:
        quest, port = json.loads(out.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"adb": True, "ready": False, "text": f"영상 PC {station.vision['host']} 에 ssh 실패"}, None
    return quest, port


def can_state(station: Station) -> dict:
    return {side: {"port": port, **parse_ip_link(run(["ip", "-details", "link", "show", port], timeout=3))}
            for side, port in station.can_ports.items()}


def can_holders() -> list[str]:
    from motion_acq.scripts.station import can_holders as _holders

    return _holders(run(["pgrep", "-af", "ros2_control_node|openarm.bimanual"], timeout=3))


REMOTE_HEAD_PORT_PY = ("import json; from motion_acq.console.probes import head_port; "
                      "from motion_acq.console.units import Station; import os; "
                      "print(json.dumps(head_port(Station.load(os.environ['MACQ_STATION']))))")


def head_port(station: Station, mode: str = "fake") -> dict:
    if not station.has_head:
        return {}
    if real_vision(station, mode):  # 11.20: the neck U2D2 is on the vision PC
        out = run(list(remote_argv(station, (".venv/bin/python", "-c", REMOTE_HEAD_PORT_PY),
                                   {"MACQ_STATION": station.name}, tty=False)), timeout=8)
        try:
            return {**json.loads(out.strip().splitlines()[-1]), "host": station.vision["host"]}
        except (IndexError, ValueError):
            return {"error": f"영상 PC {station.vision['host']} 에 ssh 실패"}
    from motion_acq.head.dynamixel import port_holders

    path = str(station.rig["head"].get("port", ""))
    if not path or not Path(path).exists():
        return {"path": path, "exists": False, "holders": []}
    return {"path": path, "exists": True, "holders": port_holders(path)}


def rt_state() -> dict:
    from motion_acq.cpu import ARM_STREAMER_FIFO, current_plan, format_cpulist, rt_limit

    plan = current_plan()
    limit = rt_limit()
    return {"rtprio": limit, "ok": limit >= ARM_STREAMER_FIFO,
            "plan": (f"일반 {format_cpulist(plan.general)}, EtherCAT {format_cpulist(plan.reserved)}"
                     if plan.rt else plan.note)}


SDK_LOG_DIR = ROOT / "logs" / "nova2"  # scripts/nova2.sh driver_<stamp>.log
_SDK_LINE = re.compile(r"\b(right|left) calibration: ([^\x1b\n]+)")


def sdk_calibration_from_log(log_dir: Path = SDK_LOG_DIR) -> tuple[str | None, dict[str, str]]:
    """(newest driver log, {side: last "<state> | <instructions>"}) of the nova2_sdk node (10.11 user).

    The node logs every change of a glove's SDK calibration; the newest log is the running driver's.
    """
    logs = sorted(log_dir.glob("driver_*.log"))
    if not logs:
        return None, {}
    path = logs[-1]
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 256 * 1024))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return str(path), {}
    out: dict[str, str] = {}
    for side, value in _SDK_LINE.findall(text):
        out[side] = value.strip()
    return str(path), out


def glove_state(station: Station) -> dict:
    if not station.hands:
        return {}
    from motion_acq.hand.nova2 import load_gloves
    from motion_acq.scripts.station import sensecom_started_at

    sensecom = sensecom_started_at()
    gloves = {}
    for side, glove in load_gloves().items():
        info = run(["bluetoothctl", "info", glove.mac], timeout=3) if sensecom else ""
        gloves[side] = {"serial": glove.serial, "connected": bt_connected(info), "topic": glove.topic}
    driver = [line for line in run(["pgrep", "-af", GLOVE_DRIVER_PATTERN], timeout=3).splitlines()
              if line.strip() and "pgrep" not in line]
    pids = [int(line.split()[0]) for line in driver]
    sdk_log, sdk = sdk_calibration_from_log() if pids else (None, {})
    for side in gloves:
        gloves[side]["sdk_calibration"] = sdk.get(side)
    return {"sensecom_started_at": sensecom, "gloves": gloves, "driver_pids": pids, "sdk_log": sdk_log}


def external_hand_drivers() -> dict[str, list[int]]:
    """RH56F1 EtherCAT drivers not started by this console (s2r console / rh56f1_hand_up.sh), by side."""
    out: dict[str, list[int]] = {}
    for line in run(["pgrep", "-af", "rh56f1_ecat_node.py --side"], timeout=3).splitlines():
        parts = line.split()
        if not parts or not parts[0].isdigit() or "pgrep" in line:
            continue
        for side in SIDES:
            if f"--side {side}" in line:
                out.setdefault(side, []).append(int(parts[0]))
    return out


# Hand command inputs of the RH56F1 driver: angle_set (position) and angle_target (the driver's admittance,
# what the motion_acq hand node sends since 10.06). Whoever publishes either commands the hand.
COMMAND_TOPICS = ("angle_set", "angle_target")


def command_publishers(sections: dict, side: str) -> tuple[int, list[str], int]:
    """(publishers, publisher node names, subscribers) over both command topics of one hand."""
    pubs, nodes, subs = 0, [], 0
    for topic in COMMAND_TOPICS:
        text = sections.get(f"{side}_{topic}", "")
        n_pub, n_sub = parse_topic_info(text)
        pubs += n_pub or 0
        subs = max(subs, n_sub or 0)
        nodes += [n for n in parse_publisher_nodes(text) if n not in nodes]
    return pubs, nodes, subs


def ros_state(station: Station, mode: str) -> dict:
    """Hand driver topics and who commands them, on the domain the hand nodes use."""
    from motion_acq.console.units import UnitError, ros_argv

    if mode == "real":
        domain, env = station.ros_domain, {"ROS_DOMAIN_ID": station.ros_domain or "0"}
    else:
        domain, env = FAKE_DOMAIN, {"ROS_DOMAIN_ID": FAKE_DOMAIN, "ROS_LOCALHOST_ONLY": "1"}
    script = "echo @@list; ros2 topic list"
    glove_topics = {}
    if station.hands:
        from motion_acq.hand.nova2 import load_gloves

        glove_topics = {side: glove.topic for side, glove in load_gloves().items() if side in SIDES}
    for side, topic in glove_topics.items():
        script += f"; echo @@glove_{side}; ros2 topic info {shlex.quote(topic)}"
    for side in station.hands:
        for topic in ("angle_actual", *COMMAND_TOPICS):
            script += f"; echo @@{side}_{topic}; ros2 topic info -v /hand_{side}/{topic}"
    try:
        argv = list(ros_argv("bash -c " + shlex.quote(script)))
    except UnitError as exc:
        return {"domain": domain, "error": str(exc)}
    started = time.monotonic()
    sections = parse_sections(run(argv, timeout=25, env=env))
    if "list" not in sections:
        return {"domain": domain, "error": "ros2 응답 없음", "took_s": round(time.monotonic() - started, 1)}
    topics = set(sections["list"].split())
    hands = {}
    for side in station.hands:
        driver_pubs, _ = parse_topic_info(sections.get(f"{side}_angle_actual", ""))
        cmd_pubs, cmd_nodes, cmd_subs = command_publishers(sections, side)
        hands[side] = {"driver": bool(driver_pubs), "angle_set_publishers": cmd_pubs,
                       "angle_set_publisher_nodes": cmd_nodes,
                       "angle_set_subscribers": cmd_subs,
                       "ecat_status": f"/hand_{side}/ecat_status" in topics}
    # a publisher, not just the name: the hand node's subscription lists the topic even when the glove's
    # ros2_control_node died (10.11 arm4090: "Glove with serial '795' not found", left glove silent)
    gloves = {side: (parse_topic_info(sections.get(f"glove_{side}", ""))[0] or 0) > 0
              for side in glove_topics}
    return {"domain": domain, "hands": hands, "glove_topics": gloves,
            "took_s": round(time.monotonic() - started, 1), "at": time.time()}


class Probes:
    """Background pollers; snapshot() returns the latest of everything."""

    def __init__(self, station: Station, mode_getter) -> None:
        self.station = station
        self.mode_getter = mode_getter
        self.data: dict = {"rt": rt_state()}
        self._stop = threading.Event()
        self._sdk_heard: dict[str, tuple[str | None, str | None]] | None = None  # side -> (driver log, state)
        self._ros_kick = threading.Event()
        self._front_set = False
        global _VISION
        _VISION = (station, mode_getter)
        for name, target in (("fast", self._fast_loop), ("ros", self._ros_loop)):
            threading.Thread(target=target, daemon=True, name=f"console-probe-{name}").start()

    def _guard(self, key: str, fn) -> None:
        try:
            self.data[key] = fn()
        except Exception as exc:  # noqa: BLE001 - a probe must never stop the console
            self.data[key] = {"error": f"{type(exc).__name__}: {exc}"}

    def _fast_loop(self) -> None:
        while not self._stop.is_set():
            if real_vision(self.station, self.mode_getter()):  # fake: the mock Quest here, no ssh per loop
                self._guard("quest_pair", lambda: remote_quest(self.station))
                pair = self.data.get("quest_pair")
                self.data["quest"], self.data["quest_port"] = pair if isinstance(pair, tuple) else (pair, None)
            else:
                self._guard("quest", quest_state)
                self._guard("quest_port", quest_port_owner)
            self._guard("front", front_request)
            self._speak_front(self.data.get("front"))
            self._guard("can", lambda: can_state(self.station))
            self._guard("can_holders", can_holders)
            self._guard("head_port", lambda: head_port(self.station, self.mode_getter()))
            self._guard("gloves", lambda: glove_state(self.station))
            self._speak_sdk_calibration(self.data.get("gloves") or {})
            if self.station.hands:
                self._guard("hand_drivers", external_hand_drivers)
            self.data["fast_at"] = time.time()
            self._stop.wait(FAST_PERIOD_S)

    def _speak_front(self, front: dict | None) -> None:
        """10.11: say when the robot's front went away (VR restart, recenter); arms and neck wait for it."""
        was_set, self._front_set = self._front_set, bool(front and front.get("set"))
        if was_set and not self._front_set and front and front.get("vr") is not None and self.mode_getter() == "real":
            from motion_acq.utils.speech import say

            say("정면이 풀렸습니다. 정면 맞추기를 다시 하세요", lang="ko")

    def _speak_sdk_calibration(self, gloves: dict) -> None:
        """Read a new SDK calibration step aloud (10.11 user: the operator wears the gloves and the Quest).

        Silent for what was already there when the console started; a new driver log starts over."""
        from motion_acq.hand.direct import sdk_calibration_speech
        from motion_acq.utils.speech import say

        now = {side: (gloves.get("sdk_log"), (g or {}).get("sdk_calibration"))
               for side, g in (gloves.get("gloves") or {}).items()}
        heard, self._sdk_heard = self._sdk_heard, now
        if heard is None or self.mode_getter() != "real":
            return
        for side, (log, state) in now.items():
            before_log, before = heard.get(side, (None, None))
            line = sdk_calibration_speech(side, before if before_log == log else None, state or "")
            if line:
                say(line, lang="ko")

    def _ros_loop(self) -> None:
        if not self.station.hands:
            return
        while not self._stop.is_set():
            self._guard("ros", lambda: ros_state(self.station, self.mode_getter()))
            self._ros_kick.wait(ROS_PERIOD_S)
            self._ros_kick.clear()

    def refresh_ros(self) -> None:
        self._ros_kick.set()

    def close(self) -> None:
        self._stop.set()
        self._ros_kick.set()

    def snapshot(self) -> dict:
        return dict(self.data)
