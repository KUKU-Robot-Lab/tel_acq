#!/usr/bin/env python3
"""bumsu 11.17: one terminal command for the usual "Quest / glove dropped" fixes, next to a running console.

    fix            # what is connected now (Quest adb, gloves, SenseCom, console jobs)
    fix quest      # adb back (reconnect / restart server), then the console's Quest [연결] + [시작]
    fix glove      # stuck SenseCom killed, gloves re-linked, then the console's glove [연결] (up + driver)

It presses the same console buttons over the console's local API (127.0.0.1:8790), and adds the
steps the buttons do not do: an adb restart, and a SenseCom restart when it runs but holds no glove
(11.17 17:55: four [연결] presses waited on such a SenseCom). After a glove fix SenseCom restarted:
press [보정] for each hand in the console before following again.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8790/api"
NOVA2 = ["bash", str(ROOT / "scripts" / "nova2.sh")]
QUEST = ["bash", str(ROOT / "scripts" / "quest_usb.sh")]
ADB = shutil.which("adb") or str(Path.home() / "opt/platform-tools/adb")  # as quest_usb.sh


def sh(argv: list[str], timeout: float = 120) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        return 1, str(exc)
    return p.returncode, (p.stdout + p.stderr).strip()


def api(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(f"{API}/{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"X-Macq-Console": "1", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except OSError as exc:
        sys.exit(f"콘솔이 안 떠 있다 ({API}): 콘솔을 먼저 켠다 ({exc})")


def press(action: str, job: str, timeout_s: float) -> tuple[bool, str]:
    """The console button `action`, waited on until its job `job` ends."""
    t0 = time.time()
    reply = api("action", {"name": action})
    if not reply.get("ok"):
        return False, str(reply.get("error"))
    while time.time() - t0 < timeout_s:
        state = api("state").get("jobs", {}).get(job, {})
        if state.get("at", 0) >= t0 and state.get("state") in ("ok", "failed"):
            return state["state"] == "ok", state.get("text", "")
        time.sleep(1)
    return False, f"{timeout_s:.0f} 초 안에 안 끝났다"


def adb_devices() -> list[tuple[str, str]]:
    _, out = sh([ADB, "devices"], 15)
    return [tuple(line.split()[:2]) for line in out.splitlines()[1:] if len(line.split()) >= 2]


def fix_quest() -> int:
    if not any(s == "device" for _, s in adb_devices()):
        print("adb 에 Quest 가 안 보인다: adb 다시 연결")
        sh([ADB, "reconnect", "offline"], 15)
        time.sleep(2)
        if not any(s == "device" for _, s in adb_devices()):
            sh([ADB, "kill-server"], 15)
            sh([ADB, "start-server"], 30)
            time.sleep(3)
    devices = adb_devices()
    if any(s == "unauthorized" for _, s in devices):
        print("헤드셋 안에서 'USB 디버깅 허용'을 누르고 다시 fix quest")
        return 1
    if not any(s == "device" for _, s in devices):
        print("Quest 가 안 잡힌다: 헤드셋 켜짐·USB 선(다른 포트도)을 확인하고 다시 fix quest")
        return 1
    print("adb OK. 콘솔 [연결] ...")
    ok, text = press("quest:connect", "quest", 60)
    print(("  " if ok else "  실패: ") + text)
    if not ok:
        return 1
    print("콘솔 [시작] (헤드셋을 쓰거나 깨워 둔다) ...")
    ok, text = press("quest:start", "quest", 60)
    print(("  " if ok else "  실패: ") + text)
    return 0 if ok else 1


def gloves_linked() -> tuple[bool, bool]:
    """(SenseCom running, every glove BLE-connected) from nova2.sh status."""
    _, out = sh(NOVA2 + ["status"], 30)
    sides = [line for line in out.splitlines() if line.startswith(("right ", "left "))]
    return "SenseCom: running" in out, bool(sides) and all("connected yes" in line for line in sides)


def fix_glove() -> int:
    running = api("state").get("running", [])
    if any(str(k).startswith("hand_") for k in running):
        print("로봇 손이 장갑을 따라가는 중이다. SenseCom 이 다시 뜨면 보정이 틀어진 값으로 손이 움직일 수 있다.")
        if input("계속할까? [y/N] ").strip().lower() != "y":
            return 1
    sensecom, linked = gloves_linked()
    if sensecom and not linked:
        print("SenseCom 은 떠 있는데 장갑을 못 잡고 있다: SenseCom·드라이버 내리고 블루투스 끊기")
        print("  " + sh(NOVA2 + ["down"], 60)[1].replace("\n", "\n  "))
        sh(NOVA2 + ["disconnect", "both"], 30)
    for attempt in (1, 2):
        print("콘솔 장갑 [연결] (SenseCom + 드라이버, 최대 2 분) ...")
        ok, text = press("glove:connect", "glove", 150)
        print(("  " if ok else "  실패: ") + text)
        if ok:
            print("SenseCom 을 새로 띄웠으면 콘솔에서 양손 [보정] 을 다시 한다.")
            return 0
        if attempt == 1:
            print("블루투스로 직접 연결해 본다 (장갑 전원·LED 확인)")
            print("  " + sh(NOVA2 + ["connect", "both"], 90)[1].replace("\n", "\n  "))
    print("그래도 안 되면: 장갑 전원을 껐다 켜고, 다른 PC 에서 SenseCom 이 켜져 있지 않은지 본 뒤 다시 fix glove")
    return 1


def status() -> int:
    print("== Quest\n" + sh(QUEST + ["status"], 30)[1])
    print("== 장갑\n" + sh(NOVA2 + ["status"], 30)[1])
    try:
        jobs = api("state").get("jobs", {})
    except SystemExit:
        print("== 콘솔: 안 떠 있다")
        return 0
    for name in ("quest", "glove"):
        if name in jobs:
            print(f"== 콘솔 {name}: {jobs[name].get('state')} {jobs[name].get('text', '')}")
    return 0


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "status"
    fns = {"status": status, "quest": fix_quest, "glove": fix_glove}
    if what not in fns:
        sys.exit("fix [status|quest|glove]")
    sys.exit(fns[what]())
