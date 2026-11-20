"""범수lebot검진도구: check recorded LeRobot v3 datasets before training
(macq 범수lebot검진도구, short alias macq check-data).

Each dataset folder (one teleop-record session) gets a verdict:
  FAIL - training would break or learn from broken frames: schema differs from the others,
         a camera video is missing or its frame count/size differs from the data, the time
         axis has gaps, NaN/inf, or arm state rows filled with zeros.
  WARN - trainable, but look: a camera frozen for a while, unhealthy camera frames, tracking
         lost, a hand not following (hold/fault/missing) after start-up, the glove angles
         never recorded, large arm steps.
  EMPTY - no saved episode (stopped instead of saved).
Task check (--task pour, default): bottle in the right hand, cup in the left. FAIL when a hand never
grasps, the two are never held together (no pour), the cup is grasped before the bottle, the bottle
goes back after the cup, or a hand still holds at the end. WARN on re-grasps, a near-empty grasp,
or arms still moving at the end. Grasps are read from the hand command (closed >= 1 s) and the
finger joint force, so a test squeeze at the start is ignored.
Exit code 1 when any FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TOOL_NAME = "범수lebot검진도구"
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "outputs"
CAMERA_FREEZE_WARN_FRAMES = 5  # same camera frame repeated this many ticks in a row (~170 ms at 30 fps)
ARM_STEP_WARN_DEG = 10.0  # one-frame arm joint jump
STARTUP_S = 0.5  # hands start in homing; status is not judged in this window
HAND_STATUS = {-1: "missing", 0: "idle/disabled", 1: "running", 2: "hold", 3: "fault", 4: "homing"}
# pour task (bumsu 11.17, tuned on the 11.16 recordings: open ~-16..13, holding 65..400)
GRASP_CMD = 0.2  # mean finger command (rad, index..pinky) above this = hand commanded closed
GRASP_MIN_S = 1.0  # shorter closes are test squeezes or fumbles
HOLD_FORCE = 40.0  # median finger joint force over a grasp below this = closed on nothing
POUR_MIN_S = 3.0  # both objects held together at least this long
END_STILL_RAD_S = 0.5  # arm joint speed in the last second
POUR_ROLES = {"right": "병", "left": "컵"}
REQUIRED = ("timestamp", "frame_index", "episode_index", "observation.state", "action")


@dataclass
class Report:
    name: str
    frames: int = 0
    fps: int = 30
    fails: list[str] = field(default_factory=list)
    warns: list[str] = field(default_factory=list)
    timeline: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.frames == 0 and not self.fails:
            return "EMPTY"
        return "FAIL" if self.fails else "WARN" if self.warns else "OK"


def _col(table, key: str) -> np.ndarray:
    return np.stack(table[key].to_numpy()).astype(np.float64).reshape(len(table), -1)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    parts = np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)
    return [(int(p[0]), len(p)) for p in parts]


def _schema(info: dict) -> dict:
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in info["features"].items()}


def _video_frames(path: Path, decode: bool) -> tuple[int, int, int]:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        n = stream.frames if not decode else 0
        if n == 0:  # some containers leave the header count empty; count by decoding
            n = sum(1 for _ in container.decode(stream))
        return n, stream.width, stream.height


def check_videos(rep: Report, root: Path, info: dict, n: int, decode: bool) -> list[str]:
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    for key in cams:
        h, w, _ = info["features"][key]["shape"]
        files = sorted((root / "videos" / key).glob("chunk-*/file-*.mp4"))
        if not files:
            rep.fails.append(f"{key}: 영상 파일 없음")
            continue
        total, sizes = 0, set()
        for f in files:
            k, fw, fh = _video_frames(f, decode)
            total += k
            sizes.add((fw, fh))
        if total != n:
            rep.fails.append(f"{key}: 영상 {total} 프레임 ≠ 데이터 {n} 줄")
        if sizes != {(w, h)}:
            rep.fails.append(f"{key}: 영상 크기 {sorted(sizes)} ≠ 메타 {w}x{h}")
    return [k.removeprefix("observation.images.") for k in cams]


def check_cameras(rep: Report, t, cams: list[str]) -> None:
    for cam in cams:
        seq_key = f"observation.camera.{cam}.sequence"
        if seq_key not in t or f"observation.camera.{cam}.healthy" not in t:
            rep.warns.append(f"{cam}: 카메라 sequence/healthy 열 없음 (멈춤 검사 못 함)")
            continue
        ds = np.diff(_col(t, seq_key).ravel())
        frozen = [r for r in _runs(ds == 0) if r[1] + 1 >= CAMERA_FREEZE_WARN_FRAMES]
        if frozen:
            s, k = max(frozen, key=lambda r: r[1])
            rep.warns.append(f"{cam}: 화면 멈춤 {len(frozen)}회, 최장 {(k + 1) / rep.fps:.2f}s @{s / rep.fps:.1f}s")
        if np.any(ds < 0):
            rep.warns.append(f"{cam}: 카메라 순서 역행 {int(np.sum(ds < 0))}회")
        bad = int(np.sum(_col(t, f"observation.camera.{cam}.healthy").ravel() == 0))
        if bad:
            rep.warns.append(f"{cam}: healthy=0 {bad} 프레임")


def _episodes(t) -> list[np.ndarray]:
    """Row indices of each episode; timestamp and frame_index restart at 0 per episode."""
    ep = _col(t, "episode_index").ravel()
    return [np.flatnonzero(ep == e) for e in np.unique(ep)]


def check_time(rep: Report, t) -> None:
    for rows in _episodes(t):
        ts = _col(t, "timestamp").ravel()[rows]
        fi = _col(t, "frame_index").ravel()[rows]
        gaps = int(np.sum(np.abs(np.diff(ts) - 1 / rep.fps) > 1e-3))
        if gaps:
            rep.fails.append(f"timestamp 끊김 {gaps}곳")
        if fi[0] != 0 or np.any(np.diff(fi) != 1):
            rep.fails.append("frame_index 가 0부터 1씩 이어지지 않음")
    bad = [k for k in t.columns if t[k].dtype == object and not np.all(np.isfinite(_col(t, k)))]
    bad += [k for k in t.columns if t[k].dtype.kind == "f" and not np.all(np.isfinite(t[k]))]
    if bad:
        rep.fails.append(f"NaN/inf: {', '.join(bad)}")


def check_arm(rep: Report, t) -> None:
    s = _col(t, "observation.state")
    zero = int(np.sum(np.all(s == 0, axis=1)))
    if zero:
        rep.fails.append(f"팔 상태 0 채움 {zero} 줄")
    step = max(np.rad2deg(np.abs(np.diff(s[rows], axis=0)).max(initial=0)) for rows in _episodes(t))
    if step > ARM_STEP_WARN_DEG:
        rep.warns.append(f"팔 관절 한 프레임 튐 {step:.1f}°")


def check_tracking(rep: Report, t, names: list[str] | None) -> None:
    if "observation.valid" not in t:
        rep.warns.append("observation.valid 열 없음 (추적 검사 못 함)")
        return
    v = _col(t, "observation.valid")
    for i in np.flatnonzero(np.any(v == 0, axis=0)):
        label = names[i] if names and i < len(names) else f"valid[{i}]"
        rep.warns.append(f"추적 {label}=0 {int(np.sum(v[:, i] == 0))} 프레임")


def check_hands(rep: Report, t) -> None:
    start = int(STARTUP_S * rep.fps)
    for side in ("right", "left"):
        key = f"observation.hand.{side}.status"
        if key not in t:
            rep.warns.append(f"{side} 손 status 열 없음 (손 검사 못 함)")
            continue
        st = _col(t, key).ravel().astype(int)
        after = st[start:]  # anything but running after start-up homing
        for code in sorted(set(after.tolist()) - {1}):
            runs = _runs(after == code)
            k = sum(r[1] for r in runs)
            s0 = runs[0][0] + start
            label = HAND_STATUS.get(code, f"status {code}")
            rep.warns.append(f"{side} 손 {label} {k / rep.fps:.1f}s (처음 @{s0 / rep.fps:.1f}s)")
        glove = f"observation.glove.{side}.angles"
        if glove in t and np.all(_col(t, glove) == 0):
            rep.warns.append(f"{side} 글러브 각도 전부 0 (기록 안 됨)")


def _grasps(t, rows: np.ndarray, side: str, fps: int) -> list[tuple[int, int, float]]:
    """(start, end, median finger force) of each commanded close lasting GRASP_MIN_S."""
    cmd = _col(t, f"action.hand.{side}")[rows, 2:].mean(axis=1)
    force = _col(t, f"observation.hand.{side}.joint_force")[rows, 2:].mean(axis=1)
    return [(s, s + k, float(np.median(force[s:s + k]))) for s, k in _runs(cmd > GRASP_CMD)
            if k >= GRASP_MIN_S * fps]


def check_task(rep: Report, t) -> None:
    """Pour task: right grasps the bottle, left the cup, pour while both held,
    bottle back first, then the cup, both hands empty at the end."""
    keys = [k for s in POUR_ROLES for k in (f"action.hand.{s}", f"observation.hand.{s}.joint_force")]
    if any(k not in t for k in keys):
        rep.warns.append("손 명령/힘 열 없음 (과제 검사 못 함)")
        return
    fps = rep.fps
    for e, rows in enumerate(_episodes(t)):
        tag = f"ep{e} " if len(_episodes(t)) > 1 else ""
        n = len(rows)
        g = {side: _grasps(t, rows, side, fps) for side in POUR_ROLES}
        for side, obj in POUR_ROLES.items():
            if not g[side]:
                rep.fails.append(f"{tag}{obj}({side})를 1초 이상 쥔 적 없음")
                continue
            if len(g[side]) > 1:
                rep.warns.append(f"{tag}{obj} {len(g[side])}번 잡음 (다시 잡기): "
                                 + ", ".join(f"{s / fps:.1f}~{en / fps:.1f}s" for s, en, _ in g[side]))
            for s, en, f in g[side]:
                rep.timeline.append(f"{tag}{obj} 잡음 {s / fps:.1f}s → 놓음 {en / fps:.1f}s (손가락 힘 {f:.0f})"
                                    + ("" if en < n else " · 끝까지 안 놓음"))
                if f < HOLD_FORCE:
                    rep.warns.append(f"{tag}{obj} {s / fps:.1f}s 잡기에 힘이 거의 없음 ({f:.0f}): 빈손으로 쥐었나?")
            if g[side][-1][1] >= n:
                rep.fails.append(f"{tag}끝날 때 {obj}을 아직 쥐고 있음 (홀더에 안 넣고 저장)")
        if not (g["right"] and g["left"]):
            continue
        bottle, cup = max(g["right"], key=lambda r: r[1] - r[0]), max(g["left"], key=lambda r: r[1] - r[0])
        both = min(bottle[1], cup[1]) - max(bottle[0], cup[0])
        rep.timeline.append(f"{tag}병·컵 같이 든 시간 {max(both, 0) / fps:.1f}s")
        if both < POUR_MIN_S * fps:
            rep.fails.append(f"{tag}병과 컵을 같이 든 시간 {max(both, 0) / fps:.1f}s < {POUR_MIN_S:.0f}s (붓기 없음)")
        if cup[0] < bottle[0]:
            rep.fails.append(f"{tag}컵을 병보다 먼저 잡음")
        if bottle[1] > cup[1]:
            rep.fails.append(f"{tag}병을 컵보다 늦게 놓음 (순서: 병 → 컵)")
        s = _col(t, "observation.state")[rows]
        speed = np.abs(np.diff(s[-fps:], axis=0)).max(initial=0) * fps
        if speed > END_STILL_RAD_S:
            rep.warns.append(f"{tag}마지막 1초에 팔이 아직 움직임 ({speed:.2f} rad/s): 멈춘 뒤 저장")


def check_dataset(root: Path, decode: bool = False, task: str | None = "pour") -> tuple[Report, dict | None]:
    rep = Report(root.name)
    info = json.loads((root / "meta" / "info.json").read_text())
    rep.fps = int(info.get("fps", 30))
    if info["total_episodes"] == 0:
        return rep, None
    tables = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not tables:
        rep.fails.append("data parquet 없음")
        return rep, _schema(info)
    t = pa.concat_tables([pq.read_table(p) for p in tables]).to_pandas()
    rep.frames = len(t)
    missing = [k for k in REQUIRED if k not in t]
    if missing:
        rep.fails.append(f"필수 열 없음: {', '.join(missing)}")
        return rep, _schema(info)
    if rep.frames != info["total_frames"]:
        rep.fails.append(f"데이터 {rep.frames} 줄 ≠ 메타 total_frames {info['total_frames']}")
    cams = check_videos(rep, root, info, rep.frames, decode)
    check_time(rep, t)
    check_cameras(rep, t, cams)
    check_arm(rep, t)
    names = info["features"].get("observation.valid", {}).get("names")
    check_tracking(rep, t, names if isinstance(names, list) else None)
    check_hands(rep, t)
    if task == "pour":
        check_task(rep, t)
    return rep, _schema(info)


def check_loader(rep: Report, root: Path) -> None:
    """Open with LeRobotDataset and decode the first, middle and last frame, as training would."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    try:
        ds = LeRobotDataset(f"local/{root.name}", root=root)
        for i in (0, len(ds) // 2, len(ds) - 1):
            ds[i]
    except Exception as exc:  # report whatever the loader raises
        rep.fails.append(f"LeRobotDataset 로드 실패: {type(exc).__name__}: {exc}")


def find_datasets(paths: list[Path], date: str | None) -> list[Path]:
    """Dataset folders: a path given directly, or the recording folders inside a parent.
    A recording folder without meta/info.json is kept so it shows up as a failure."""
    found = []
    for p in paths:
        if not p.is_dir():
            raise SystemExit(f"폴더가 없습니다: {p}")
        if (p / "meta" / "info.json").is_file():
            found.append(p)
        else:
            found += sorted(d for d in p.iterdir() if d.is_dir() and ((d / "meta").exists() or (d / "logs").exists())
                            and (date is None or date in d.name))
    return found


def summarize(reports: list[Report]) -> str:
    saved = [r for r in reports if r.frames]
    secs = [r.frames / r.fps for r in saved]
    count = Counter(r.verdict for r in reports)
    lines = [f"\n폴더 {len(reports)}개: " + ", ".join(f"{k} {count[k]}" for k in ("OK", "WARN", "FAIL", "EMPTY") if count[k])]
    if secs:
        lines.append(f"저장된 에피소드 {len(saved)}개, 합계 {sum(secs) / 60:.1f}분, 길이 평균 {np.mean(secs):.1f}s"
                     f" (최소 {min(secs):.1f}s, 최대 {max(secs):.1f}s)")
        usable = [r for r in saved if r.verdict != "FAIL"]
        lines.append(f"학습에 넣을 수 있는 것(OK·WARN) {len(usable)}개, {sum(r.frames for r in usable) / usable[0].fps / 60:.1f}분"
                     if usable else "학습에 넣을 수 있는 것 없음")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """The macq router ignores return values, so the exit code goes through SystemExit."""
    sys.exit(run(argv))


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"macq {TOOL_NAME}", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, default=[DEFAULT_ROOT],
                        help="dataset folder(s) or a parent of them (default: outputs/)")
    parser.add_argument("--date", default=time.strftime("%Y%m%d"),
                        help="only folders whose name contains this (default: today); 'all' for every folder")
    parser.add_argument("--deep", action="store_true",
                        help="decode every video frame and open each dataset with LeRobotDataset (slow);"
                             " without it video frame counts come from the file headers")
    parser.add_argument("--last", action="store_true",
                        help="only the newest recording folder with a saved episode (check right after saving)")
    parser.add_argument("--task", choices=("pour", "none"), default="pour",
                        help="task check: pour = bottle (right) and cup (left), pour, bottle then cup into"
                             " the holder (default); none = data checks only")
    args = parser.parse_args(argv)

    roots = find_datasets(args.paths, None if args.date == "all" or args.last else args.date)
    if args.last:
        saved = [r for r in roots if (r / "data").is_dir() and any((r / "data").rglob("*.parquet"))]
        roots = saved[-1:]
    if not roots:
        print(f"검사할 데이터셋이 없습니다: {', '.join(map(str, args.paths))} (--date {args.date})")
        return 1
    print(f"[{TOOL_NAME}] 폴더 {len(roots)}개 검사\n")
    reports, schemas = [], {}
    for root in roots:
        try:
            rep, schema = check_dataset(root, decode=args.deep, task=None if args.task == "none" else args.task)
        except Exception as exc:  # a broken folder is a FAIL, not a crash of the whole check
            rep, schema = Report(root.name, fails=[f"읽기 실패: {type(exc).__name__}: {exc}"]), None
        if args.deep and rep.frames and not rep.fails:
            check_loader(rep, root)
        reports.append(rep)
        if schema is not None:
            schemas[root.name] = schema
    if schemas:  # merging for training needs one schema; the most common one is the reference
        ref = Counter(json.dumps(s, sort_keys=True) for s in schemas.values()).most_common(1)[0][0]
        for rep in reports:
            s = schemas.get(rep.name)
            if s is not None and json.dumps(s, sort_keys=True) != ref:
                diff = sorted(set(s) ^ set(json.loads(ref))) or ["shape/dtype"]
                rep.fails.append(f"데이터 형식이 다른 폴더와 다름: {', '.join(diff)}")

    for rep in reports:
        length = f"{rep.frames:6d} 프레임 {rep.frames / rep.fps:6.1f}s" if rep.frames else " " * 19
        print(f"{rep.verdict:5s}  {rep.name}  {length}")
        for msg in rep.timeline:
            print(f"         · {msg}")
        for msg in rep.fails:
            print(f"         ✗ {msg}")
        for msg in rep.warns:
            print(f"         ! {msg}")
    print(summarize(reports))
    return 1 if any(r.verdict == "FAIL" for r in reports) else 0


if __name__ == "__main__":
    main()
