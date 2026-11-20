"""11.20 배선 잠금: 목 U2D2 는 영상 PC(4090), 콘솔·로봇·녹화기는 5090. s2r 와 같은 배선이다.

이 배선은 bumsu 가 정했다 (s2r 호환). "목이 안 된다"고 U2D2 를 5090 에 옮기거나 macq 가 목을
5090 에서 직접 띄우게 고치지 않는다. 안 되면 아래 점검이 알려 주는 원인을 고친다:
  - s2r 목 노드(head_joint_publisher)가 4090 에서 U2D2 를 잡고 있음 -> s2r 콘솔에서 목 노드를 끈다
  - 5090 과 4090 사본의 코드가 다름 -> 5090 에서 커밋 후 4090 에서 git pull
바꿔야 하면 bumsu 와 먼저 정하고 LOCK 과 tests/test_layout.py 를 같이 고친다.

    .venv/bin/python -m motion_acq.console.layout          # 종료 코드 = 문제 수 (preflight 가 부른다)
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

from motion_acq.console import units

LOCK = {
    "station": "arm4090",
    "vision_host": "192.168.0.40",   # 4090: Quest, cameras, neck U2D2
    "console_host": "192.168.0.50",  # 5090: console, arms, hands, recorder
    "u2d2": "FT763P8T",
}
ROOT = Path(__file__).resolve().parents[3]
GUARDED = ("src", "configs", "scripts", "pyproject.toml")


def code_problems(station: units.Station) -> list[str]:
    """Config and launch code against LOCK. No IO beyond reading the station file."""
    out: list[str] = []
    vision = station.vision or {}
    if str(vision.get("host")) != LOCK["vision_host"]:
        out.append(f"station vision.host 가 {vision.get('host')!r} (잠금: {LOCK['vision_host']})")
    if str(vision.get("console_host")) != LOCK["console_host"]:
        out.append(f"station vision.console_host 가 {vision.get('console_host')!r} (잠금: {LOCK['console_host']})")
    port = str((station.rig.get("head") or {}).get("port", ""))
    if LOCK["u2d2"] not in port:
        out.append(f"station head.port 가 {port!r} (잠금: U2D2 {LOCK['u2d2']})")
    try:
        argv = units.head(station, "real").argv
    except Exception as exc:  # noqa: BLE001 - any failure here is a layout problem to show
        return out + [f"units.head(real) 실패: {exc}"]
    if not argv or argv[0] != "ssh" or not any(a.endswith("@" + LOCK["vision_host"]) for a in argv):
        out.append("units.head(real) 가 4090 에서 ssh 로 목을 띄우지 않는다 (5090 직접 실행으로 바뀜)")
    remote = argv[-1] if argv else ""
    for port_ in (units.CONSOLE_HEAD_PORT, station.sidecars.get("head")):
        want = f"--udp-target {LOCK['console_host']}:{port_}"
        if port_ and want not in remote:
            out.append(f"원격 목 명령에 '{want}' 없음 (콘솔·녹화기가 목 상태를 못 받는다)")
    return out


def _run(cmd: str, ssh: str | None = None, timeout: float = 8.0) -> tuple[int, str]:
    argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", ssh, cmd] if ssh else ["bash", "-c", cmd]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    return p.returncode, (p.stdout + p.stderr).strip()


def machine_problems(station: units.Station) -> list[str]:
    """Both PCs: same code, no local edits, U2D2 only on 4090, head SDK installed on 4090."""
    vision = station.vision or {}
    ssh, root = vision.get("ssh"), vision.get("root", "~/bumsu/motion_acq_vision")
    out: list[str] = []
    rc, here = _run(f"cd {shlex.quote(str(ROOT))} && git rev-parse --short HEAD")
    rc2, there = _run(f'cd {root} && git rev-parse --short HEAD', ssh)
    if rc2:
        return [f"4090 에 ssh 안 됨 또는 사본 없음 ({there[:80]})"]
    if rc or here != there:
        out.append(f"코드 버전이 다르다: 5090 {here} / 4090 {there} -> 5090 에서 커밋 후 4090 에서 git pull")
    paths = " ".join(GUARDED)
    for where, cmd, host in (("5090", f"cd {shlex.quote(str(ROOT))} && git status --porcelain -- {paths}", None),
                             ("4090", f"cd {root} && git status --porcelain -- {paths}", ssh)):
        _, dirty = _run(cmd, host)
        if dirty:
            files = ", ".join(line.split(maxsplit=1)[-1] for line in dirty.splitlines()[:4])
            out.append(f"{where} 에 커밋 안 된 코드 수정: {files} -> 누가 고쳤는지 확인 (git diff)")
    by_id = f"ls /dev/serial/by-id/ 2>/dev/null | grep {LOCK['u2d2']}"
    if _run(by_id)[0] == 0:
        out.append("U2D2 가 5090 에 꽂혀 있다 -> 4090 으로 다시 꽂는다 (s2r·macq 둘 다 4090 에서 쓴다)")
    if _run(by_id, ssh)[0] != 0:
        out.append("U2D2 가 4090 에 없다 -> 4090 USB 에 꽂고 목 모터 전원 확인")
    rc, _ = _run(f"cd {root} && env -u PYTHONPATH .venv/bin/python -c 'import dynamixel_sdk'", ssh)
    if rc:
        out.append("4090 macq 환경에 dynamixel_sdk 없음 -> 4090 에서: cd "
                   f"{root} && ~/.local/bin/uv pip install --python .venv/bin/python 'dynamixel-sdk>=3.7'")
    return out


def main() -> int:
    station = units.Station.load(LOCK["station"])
    problems = code_problems(station) + machine_problems(station)
    for p in problems:
        print(p)
    return len(problems)


if __name__ == "__main__":
    sys.exit(main())
