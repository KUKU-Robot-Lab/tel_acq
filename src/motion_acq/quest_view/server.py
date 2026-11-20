"""macq quest-view: the head camera in the Quest headset, its poses back to the PC.

    MACQ_STATION=arm4090 macq quest-view            # then: scripts/quest_usb.sh view

Replaces the HandUMI Quest App while the operator needs to see the head
camera. A WebXR page in the Quest Browser (served here, reached over USB by
adb reverse as http://localhost:<port>, a secure context without
certificates) shows the head RealSense image head-locked in front of the
eyes with a status line, and sends the HMD and controller poses back every
XR frame. This server re-publishes them in the HandUMI wire format on
TCP 127.0.0.1:65432 (and answers its UDP time-sync), so macq head,
teleop-real and teleop-record connect to it unchanged (quest_ip 127.0.0.1).
Remove the HandUMI adb forward first: both use local port 65432.

The head process sends its records here with --udp-target 127.0.0.1:47121;
the status line shows locked / following, the HMD offset from the anchor
and the camera pan/tilt from home against the window.

The head camera is opened only while it is needed (user 10.04: no RealSense when
the headset connects, the picture from the moment the neck starts): while head
records arrive on UDP 47121 (macq head runs) or a recorder reads frames
(--camera-on always keeps it open). quest-view owns the camera, so it also
hands every frame to the recorder:
TCP 127.0.0.1:47126 streams raw BGR frames (FRAME_HEADER + pixels) to each
connected client (motion_acq.cameras.questview, camera type "quest-view").
--test-pattern replaces the camera with a moving pattern and --no-pose-server
leaves 65432 to the mock sender (fake recording with video).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import WSMsgType, web

from motion_acq.quest_view.convert import handumi_frame
from motion_acq.quest_view.front import FrontKeeper

log = logging.getLogger("motion_acq.quest_view")

WEB_DIR = Path(__file__).resolve().parent / "web"
PAGE_SCRIPTS = ("view_mode.js", "viewer.js")  # loaded by index.html, in this order
_PING = struct.Struct("<BQ")  # HandUMI time-sync (motion_acq.tracking.meta_quest)
_PONG = struct.Struct("<BQQ")
HEAD_STATUS_PORT = 47121
FRAME_PORT = 47126
# magic, sequence, capture time (time.monotonic_ns), width, height, channels; then height*width*channels bytes (BGR)
FRAME_HEADER = struct.Struct("<4sIQHHB")
FRAME_MAGIC = b"MQVF"
STATUS_PERIOD_S = 0.1
NO_POSE_WARN_S = 10.0
HEAD_FRESH_S = 2.0  # head records younger than this keep the camera open
# What the headset shows while the camera runs (10.12 user): "passthrough" = the room through the Quest
# cameras (the operator watches the robot directly, true depth), "camera" = the head camera picture.
# "pip" (11.02 user) = the room plus the head camera as a small head-locked window (bottom right).
# The recorder gets the camera frames either way.
VIEWS = ("passthrough", "camera", "pip")


@dataclass
class Shared:
    """State shared between the camera thread and the asyncio side."""

    jpeg: bytes | None = None
    jpeg_seq: int = 0
    frame: bytes | None = None  # raw BGR of the same frame, for the recorder
    frame_shape: tuple[int, int, int] = (0, 0, 0)
    frame_ns: int = 0
    camera_on: bool = False
    view: str = "passthrough"  # VIEWS
    head: dict | None = None
    frames_in: int = 0
    last_pose_at: float = 0.0
    front: FrontKeeper = field(default_factory=FrontKeeper)  # the robot's front (10.11)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _publish(shared: Shared, frame, params, captured_ns: int) -> None:
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, params)
    raw = frame.tobytes()
    with shared.lock:
        if ok:
            shared.jpeg = buf.tobytes()
        shared.frame, shared.frame_shape, shared.frame_ns = raw, tuple(frame.shape), captured_ns
        shared.jpeg_seq += 1


V4L2_ROOT = Path("/sys/class/video4linux")
FALLBACK_CAMERA = 4


def find_realsense_color(root: Path = V4L2_ROOT) -> int | None:
    """V4L2 index of the RealSense colour stream: the first node of its RGB interface (USB :1.3).

    Moving the camera to another USB port can renumber /dev/video* (10.04: hub
    trouble, the camera moved to a root port); the interface number does not change."""
    found = []
    for node in sorted(root.glob("video*")):
        try:
            name = (node / "name").read_text().strip()
            iface = Path(os.path.realpath(node / "device")).name
            index = int((node / "index").read_text().strip())
        except (OSError, ValueError):
            continue
        if name.startswith("Intel(R) RealSense") and iface.endswith(":1.3") and index == 0:
            found.append(int(node.name.removeprefix("video")))
    return found[0] if found else None


def resolve_camera(value: str) -> int:
    """--camera: a V4L2 index, -1 (none) or auto (the RealSense colour node, else FALLBACK_CAMERA)."""
    if value != "auto":
        return int(value)
    index = find_realsense_color()
    if index is None:
        log.warning("no RealSense colour node found under %s; trying /dev/video%d", V4L2_ROOT, FALLBACK_CAMERA)
        return FALLBACK_CAMERA
    log.info("RealSense colour stream: /dev/video%d", index)
    return index


def _camera_off(shared: Shared) -> None:
    with shared.lock:
        shared.camera_on = False
        shared.jpeg, shared.frame = None, None


def test_pattern_thread(width: int, height: int, fps: float, quality: int, shared: Shared,
                        stop: threading.Event, want=lambda: True) -> None:
    """A moving pattern instead of the camera (fake runs: recording with video, no hardware)."""
    import cv2
    import numpy as np

    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    period = 1.0 / max(fps, 1.0)
    n = 0
    while not stop.is_set():
        if not want():
            if shared.camera_on:
                _camera_off(shared)
            stop.wait(0.1)
            continue
        shared.camera_on = True
        frame = np.zeros((height, width, 3), np.uint8)
        frame[:, :, 1] = 40
        x = int((n * 7) % width)
        cv2.rectangle(frame, (x, height // 3), (min(x + 60, width - 1), 2 * height // 3), (0, 200, 255), -1)
        cv2.putText(frame, f"quest-view test {n}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        _publish(shared, frame, params, time.monotonic_ns())
        n += 1
        stop.wait(period)


def camera_thread(index: int, width: int, height: int, fps: float, quality: int,
                  shared: Shared, stop: threading.Event, want=lambda: True) -> None:
    """Open the camera while want() (the neck runs or a recorder reads), release it otherwise."""
    import cv2

    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    cap = None
    try:
        while not stop.is_set():
            if not want():
                if cap is not None:
                    cap.release()
                    cap = None
                    _camera_off(shared)
                    log.info("camera %d closed (neck stopped, no recorder)", index)
                stop.wait(0.2)
                continue
            if cap is None:
                cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                if not cap.isOpened():
                    log.error("camera %d did not open: no video in the headset; retrying", index)
                    cap.release()
                    cap = None
                    stop.wait(2.0)
                    continue
                shared.camera_on = True
                log.info("camera %d open: %dx%d @ %g fps", index, width, height, fps)
            ok, frame = cap.read()
            captured_ns = time.monotonic_ns()
            if not ok:
                time.sleep(0.05)
                continue
            _publish(shared, frame, params, captured_ns)
    finally:
        if cap is not None:
            cap.release()


class FrameServer:
    """Raw frames to local readers (the recorder). A slow reader skips frames, never blocks the camera."""

    def __init__(self, shared: Shared) -> None:
        self.shared = shared
        self.clients = 0

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.clients += 1
        log.info("frame reader connected (recorder)")
        sent = 0
        try:
            while not writer.is_closing():
                with self.shared.lock:
                    seq, raw, shape, ns = (self.shared.jpeg_seq, self.shared.frame, self.shared.frame_shape,
                                           self.shared.frame_ns)
                if raw is None or seq == sent:
                    await asyncio.sleep(0.005)
                    continue
                h, w, c = shape
                writer.write(FRAME_HEADER.pack(FRAME_MAGIC, seq & 0xFFFFFFFF, ns, w, h, c) + raw)
                await writer.drain()
                sent = seq
        except (ConnectionError, OSError):
            pass
        finally:
            self.clients -= 1
            writer.close()
            log.info("frame reader left")


class PoseBroadcast:
    """TCP server in the HandUMI wire format (JSON lines) for the tracking providers."""

    def __init__(self) -> None:
        self.writers: set[asyncio.StreamWriter] = set()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        log.info("tracking client connected: %s", peer)
        self.writers.add(writer)
        try:
            await reader.read()  # clients only listen; returns on close
        finally:
            self.writers.discard(writer)
            writer.close()
            log.info("tracking client left: %s", peer)

    def send(self, frame: dict) -> None:
        line = (json.dumps(frame) + "\n").encode("utf-8")
        for writer in list(self.writers):
            if writer.is_closing():
                self.writers.discard(writer)
                continue
            if writer.transport.get_write_buffer_size() > 1 << 20:
                continue  # a stalled client must not grow memory; it gets the next frame
            writer.write(line)


class SyncResponder(asyncio.DatagramProtocol):
    """Answers the providers' clock pings with this PC's monotonic clock (one clock)."""

    def connection_made(self, transport) -> None:
        self.transport = transport

    def datagram_received(self, data: bytes, addr) -> None:
        if len(data) == _PING.size:
            kind, t1 = _PING.unpack(data)
            if kind == 1:
                self.transport.sendto(_PONG.pack(2, t1, time.monotonic_ns()), addr)


class HeadStatus(asyncio.DatagramProtocol):
    def __init__(self, shared: Shared) -> None:
        self.shared = shared

    def datagram_received(self, data: bytes, addr) -> None:
        try:
            record = json.loads(data)
        except ValueError:
            return
        if isinstance(record, dict):
            record["received_at"] = time.monotonic()
            self.shared.head = record


LOCAL = ("127.0.0.1", "::1")


def build_app(shared: Shared, poses: PoseBroadcast, *, video_fps: float,
              allow: tuple[str, ...] = ()) -> web.Application:
    app = web.Application()
    trusted = LOCAL + tuple(allow)  # bumsu 11.18: the console PC (--allow) may set the front / view too

    async def index(_request):
        # The Quest Browser caches scripts hard; version each script by its mtime and
        # never cache the page, so updated scripts are always loaded.
        html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        for script in PAGE_SCRIPTS:
            version = int((WEB_DIR / script).stat().st_mtime)
            html = html.replace(f"/static/{script}", f"/static/{script}?v={version}")
        return web.Response(text=html, content_type="text/html", headers={"Cache-Control": "no-store"})

    async def websocket(request):
        ws = web.WebSocketResponse(heartbeat=5.0, max_msg_size=1 << 20)
        await ws.prepare(request)
        log.info("headset page connected")
        sender = asyncio.create_task(_push(ws, shared, video_fps))
        try:
            async for msg in ws:
                if msg.type is WSMsgType.TEXT:
                    try:
                        message = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(message, dict) and message.get("type") == "pose":
                        before = shared.front.session
                        dropped = shared.front.observe(message)
                        if shared.front.session != before:  # 10.12: why fronts went away was not logged
                            log.info("VR session %s (%s)", shared.front.session, message.get("session_cause"))
                        if dropped:
                            log.warning("front dropped: %s", dropped)
                        frame = handumi_frame(message)
                        frame["front"] = shared.front.wire()  # key always present: quest-view needs a front
                        poses.send(frame)
                        shared.frames_in += 1
                        shared.last_pose_at = time.monotonic()
                elif msg.type is WSMsgType.ERROR:
                    break
        finally:
            sender.cancel()
            log.info("headset page left")
        return ws

    async def front_get(_request):
        return web.json_response(shared.front.status())

    async def front_post(request):
        # 10.11: the console's [정면 맞추기]; local only (the page and console are on this PC)
        if request.remote not in trusted:
            return web.json_response({"ok": False, "text": "local only"}, status=403)
        ok, text = shared.front.set()
        log.info("front %s: %s", "set" if ok else "refused", text)
        return web.json_response({"ok": ok, "text": text, **shared.front.status()})

    async def view_get(_request):
        return web.json_response({"view": shared.view})

    async def view_post(request):
        # switch the headset view without a restart; local only, like /front
        if request.remote not in trusted:
            return web.json_response({"ok": False, "text": "local only"}, status=403)
        try:
            view = str((await request.json()).get("view"))
        except ValueError:
            view = ""
        if view not in VIEWS:
            return web.json_response({"ok": False, "text": f"view must be one of {VIEWS}"}, status=400)
        shared.view = view
        log.info("headset view: %s", view)
        return web.json_response({"ok": True, "view": view})

    app.router.add_get("/", index)
    app.router.add_get("/view", view_get)
    app.router.add_post("/view", view_post)
    app.router.add_get("/front", front_get)
    app.router.add_post("/front", front_post)
    app.router.add_get("/ws", websocket)
    app.router.add_static("/static", WEB_DIR)
    return app


async def _push(ws: web.WebSocketResponse, shared: Shared, video_fps: float) -> None:
    """Latest camera frame (binary) and head status (text) to one page."""
    sent_seq = 0
    next_status = 0.0
    period = 1.0 / max(video_fps, 1.0)
    while not ws.closed:
        with shared.lock:
            jpeg, seq = shared.jpeg, shared.jpeg_seq
        if jpeg is not None and seq != sent_seq and shared.view != "passthrough":
            await ws.send_bytes(jpeg)  # passthrough: no video over the headset Wi-Fi at all
            sent_seq = seq
        now = time.monotonic()
        if now >= next_status:
            next_status = now + STATUS_PERIOD_S
            head = shared.head
            age = None if head is None else now - head.get("received_at", 0.0)
            await ws.send_str(json.dumps({"type": "status", "head": head, "head_age_s": age,
                                          "camera_on": shared.camera_on, "view": shared.view,
                                          "front": shared.front.status()}))
        await asyncio.sleep(period)


async def serve(args: argparse.Namespace) -> None:
    shared = Shared(view=args.view)
    stop = threading.Event()
    frames = FrameServer(shared)

    def want_camera() -> bool:
        if args.camera_on == "always" or frames.clients > 0:
            return True
        head = shared.head
        return head is not None and time.monotonic() - float(head.get("received_at", 0.0)) < HEAD_FRESH_S

    if args.test_pattern:
        threading.Thread(target=test_pattern_thread, daemon=True, name="quest-view-pattern",
                         args=(args.width, args.height, args.fps, args.jpeg_quality, shared, stop, want_camera)
                         ).start()
    elif (camera := resolve_camera(args.camera)) >= 0:
        threading.Thread(target=camera_thread, daemon=True, name="quest-view-camera",
                         args=(camera, args.width, args.height, args.fps, args.jpeg_quality, shared, stop,
                               want_camera)).start()
    poses = PoseBroadcast()
    loop = asyncio.get_running_loop()
    hosts = bind_hosts(args.bind)
    tcp = None
    if not args.no_pose_server:
        try:
            tcp = await asyncio.start_server(poses.handle, hosts, args.tcp_port)
        except OSError as exc:
            raise SystemExit(f"TCP 127.0.0.1:{args.tcp_port} is taken ({exc}); remove the HandUMI forward: "
                             f"adb forward --remove tcp:{args.tcp_port}") from exc
        for host in hosts:
            await loop.create_datagram_endpoint(SyncResponder, local_addr=(host, args.sync_port))
    frame_tcp = await asyncio.start_server(frames.handle, hosts, args.frame_port)
    for host in hosts:
        await loop.create_datagram_endpoint(lambda: HeadStatus(shared), local_addr=(host, args.head_status_port))
    runner = web.AppRunner(build_app(shared, poses, video_fps=args.fps, allow=tuple(args.allow)), shutdown_timeout=1.0)
    await runner.setup()
    for host in hosts:
        await web.TCPSite(runner, host, args.port).start()
    log.info("page http://localhost:%d (Quest: scripts/quest_usb.sh view); poses -> TCP 127.0.0.1:%s; "
             "head status <- UDP %d; frames -> TCP 127.0.0.1:%d", args.port,
             "off" if tcp is None else args.tcp_port, args.head_status_port, args.frame_port)
    started = time.monotonic()
    try:
        while True:
            await asyncio.sleep(5.0)
            now = time.monotonic()
            age = now - shared.last_pose_at if shared.last_pose_at else None
            log.info("poses in %d (last %s ago), tracking clients %d, camera frames %d, frame readers %d",
                     shared.frames_in, f"{age:.1f} s" if age is not None else "never",
                     len(poses.writers), shared.jpeg_seq, frames.clients)
            if tcp is not None and (age if age is not None else now - started) > NO_POSE_WARN_S:
                log.warning("no headset poses for %.0f s: VR not started, or a USB re-plug dropped the adb "
                            "reverse; run scripts/quest_usb.sh view (or vr) again",
                            age if age is not None else now - started)
    finally:
        stop.set()
        if tcp is not None:
            tcp.close()
        frame_tcp.close()
        await runner.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8787, help="page and websocket (adb reverse)")
    p.add_argument("--tcp-port", type=int, default=65432, help="HandUMI pose stream for the providers")
    p.add_argument("--sync-port", type=int, default=42000)
    p.add_argument("--head-status-port", type=int, default=HEAD_STATUS_PORT)
    p.add_argument("--camera", default="auto",
                   help="V4L2 index of the head camera, -1 = none, auto = the RealSense colour node (default)")
    p.add_argument("--width", type=int, default=848,
                   help="848x480 keeps the D435i colour sensor's full width (70 deg); 640x480 crops it to 55.7 deg")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--jpeg-quality", type=int, default=70)
    p.add_argument("--frame-port", type=int, default=FRAME_PORT, help="raw frames for the recorder")
    p.add_argument("--test-pattern", action="store_true", help="moving pattern instead of the camera (fake)")
    p.add_argument("--camera-on", choices=("demand", "always"), default="demand",
                   help="demand: only while the neck runs or a recorder reads (default)")
    p.add_argument("--view", choices=VIEWS, default="passthrough",
                   help="headset view while the camera runs: the room (default, 10.12), the head camera, "
                        "or the room with the head camera as a small window (pip)")
    p.add_argument("--no-pose-server", action="store_true",
                   help="no TCP 65432 / sync (the mock sender serves poses; fake recording with video)")
    p.add_argument("--bind", default="127.0.0.1",
                   help="also serve on this address (bumsu 11.18: the console and the arms run on another PC)")
    p.add_argument("--allow", action="append", default=[],
                   help="address that may POST /front and /view besides this PC (the console PC)")
    return p.parse_args(argv)


def bind_hosts(bind: str) -> list[str]:
    """127.0.0.1 always (the headset page comes over adb reverse), plus the LAN address if given."""
    if bind in ("0.0.0.0", "::"):  # every address already includes 127.0.0.1
        return [bind]
    return ["127.0.0.1"] + ([bind] if bind not in ("", "127.0.0.1", "localhost") else [])


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S")
    from motion_acq.cpu import keep_off_rt

    log.info(keep_off_rt())
    try:
        asyncio.run(serve(parse_args(argv)))
    except KeyboardInterrupt:
        log.info("quest-view stopped")


if __name__ == "__main__":
    main()
