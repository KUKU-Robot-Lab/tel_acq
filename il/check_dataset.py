"""녹화 데이터가 schema.yaml 계약을 지키는지 검사한다 (학습 전 필수).

목적: 학습이 실패했을 때 "방법론 실패"인지 "데이터/파이프라인 버그"인지 가르기 위해
버그 쪽 원인을 먼저 지운다.

검사 항목
  [schema]   키 존재, 차원, 관절 이름·순서, fps
  [timing]   에피소드 길이, 타임스탬프 단조 증가, 프레임 드랍
  [values]   NaN/Inf, 그룹별 범위(팔 rad / 손 단위 판정), 안 움직이는 채널
  [tracking] action[t] 이 state[t+k] 로 따라가는지 (관절별 최적 지연 k 와 상관)
             → 상관이 낮은 관절 = 순서 뒤바뀜, 단위 불일치, 장갑 원신호 저장 등의 의심
  [pilots]   파일럿별 에피소드 수·길이 분포, pilots.json 누락

사용
  python check_dataset.py --root /data/lerobot/shaker_lock_real
  python check_dataset.py --root ... --schema schema.yaml --json report.json
종료 코드: FAIL 이 하나라도 있으면 1.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from lerobot_io import load_dataset, load_schema, schema_names

HERE = Path(__file__).resolve().parent


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []

    def add(self, level: str, section: str, msg: str):
        self.rows.append((level, section, msg))

    def ok(self, s, m):
        self.add("OK", s, m)

    def warn(self, s, m):
        self.add("WARN", s, m)

    def fail(self, s, m):
        self.add("FAIL", s, m)

    @property
    def n_fail(self):
        return sum(r[0] == "FAIL" for r in self.rows)

    def print(self):
        for lv, s, m in self.rows:
            print(f"[{lv:4}] {s:9} {m}")
        n_w = sum(r[0] == "WARN" for r in self.rows)
        print(f"\n요약: FAIL {self.n_fail} · WARN {n_w} · OK {len(self.rows) - self.n_fail - n_w}")


def best_lag_corr(a: np.ndarray, s: np.ndarray, max_lag: int) -> tuple[int, float]:
    """a, s: (T,) 1차원. s[t+k] ~ a[t] 인 k 와 그때의 피어슨 상관."""
    best = (0, -2.0)
    for k in range(0, max_lag + 1):
        x, y = a[: len(a) - k], s[k:]
        if len(x) < 10 or x.std() < 1e-9 or y.std() < 1e-9:
            continue
        c = float(np.corrcoef(x, y)[0, 1])
        if c > best[1]:
            best = (k, c)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="LeRobot 데이터셋 루트 (meta/info.json 있는 곳)")
    ap.add_argument("--schema", default=str(HERE / "schema.yaml"))
    ap.add_argument("--json", default=None, help="결과를 JSON 으로도 저장")
    args = ap.parse_args()

    sc = load_schema(args.schema)
    ds = load_dataset(args.root)
    ck = sc["checks"]
    R = Report()

    # ---------------- schema ----------------
    exp_fps = sc["dataset"].get("fps")
    if isinstance(exp_fps, (int, float)) and abs(ds.fps - exp_fps) > 1e-6:
        R.fail("schema", f"fps {ds.fps} ≠ schema {exp_fps}")
    else:
        R.ok("schema", f"fps {ds.fps}")
    R.ok("schema", f"codebase_version={ds.info.get('codebase_version')} robot_type={ds.info.get('robot_type')}")

    vec_keys = {}
    for which in ("action", "state"):
        key = sc["vectors"][which]["key"]
        names = schema_names(sc, which)
        vec_keys[which] = key
        feat = ds.features.get(key)
        if feat is None:
            R.fail("schema", f"키 없음: {key}  (있는 키: {sorted(ds.features)})")
            continue
        shape = feat.get("shape")
        if shape and shape[0] != len(names):
            R.fail("schema", f"{key} 차원 {shape[0]} ≠ schema {len(names)}")
        got = ds.feature_names(key)
        if got is None:
            R.warn("schema", f"{key} info.json 에 names 없음 — 순서를 데이터로 확인 불가")
        elif list(got) != names:
            diff = [(i, g, n) for i, (g, n) in enumerate(zip(got, names)) if g != n]
            R.fail("schema", f"{key} 이름/순서 불일치 {len(diff)}곳, 첫 3개 (idx, 데이터, schema): {diff[:3]}")
            R.add("INFO", "schema", f"{key} 실제 names = {list(got)}")
        else:
            R.ok("schema", f"{key} names {len(names)}개 일치")

    for cam in sc.get("cameras") or []:
        f = ds.features.get(cam["key"])
        if f is None:
            R.warn("schema", f"카메라 키 없음: {cam['key']} (schema 자리표시일 수 있음)")
        else:
            R.ok("schema", f"카메라 {cam['key']} shape={f.get('shape')} dtype={f.get('dtype')}")
    extra_cams = [k for k, f in ds.features.items() if f.get("dtype") in ("video", "image")
                  and k not in {c["key"] for c in sc.get("cameras") or []}]
    if extra_cams:
        R.add("INFO", "schema", f"schema 에 없는 카메라: {extra_cams}")

    if not ds.episodes:
        R.fail("schema", "에피소드 0개")
        R.print()
        sys.exit(1)

    # ---------------- timing ----------------
    dt0 = 1.0 / ds.fps
    lens = {}
    for e in ds.episodes.values():
        T = e.length
        dur = T * dt0
        lens[e.index] = dur
        if dur < ck["min_episode_len_s"] or dur > ck["max_episode_len_s"]:
            R.warn("timing", f"ep{e.index}: 길이 {dur:.1f}s 범위 밖")
        dt = np.diff(e.timestamp)
        if (dt <= 0).any():
            R.fail("timing", f"ep{e.index}: timestamp 비단조 {(dt <= 0).sum()}곳")
        drops = np.abs(dt - dt0) > ck["dt_tolerance"] * dt0
        lost = np.clip(np.round(dt / dt0) - 1, 0, None).sum()  # 큰 간격 하나도 여러 프레임 손실
        big = dt > ck.get("max_gap_frames", 3) * dt0
        if drops.mean() > ck["max_frame_drop_frac"] or big.any():
            R.warn("timing", f"ep{e.index}: 프레임 간격 이상 {drops.sum()}곳 ({drops.mean()*100:.1f}%), "
                             f"추정 손실 {int(lost)}프레임, max dt {dt.max()*1000:.0f}ms")
    L = np.array(list(lens.values()))
    R.ok("timing", f"{len(L)} 에피소드, 길이 {L.min():.1f}~{L.max():.1f}s (중앙 {np.median(L):.1f}s)")

    # ---------------- values ----------------
    a_names = schema_names(sc, "action")
    groups = sc.get("groups", {})
    a_key, s_key = vec_keys["action"], vec_keys["state"]
    all_a = np.concatenate([e.vectors[a_key] for e in ds.episodes.values() if a_key in e.vectors]) \
        if any(a_key in e.vectors for e in ds.episodes.values()) else None
    if all_a is not None:
        if not np.isfinite(all_a).all():
            R.fail("values", f"action 에 NaN/Inf {(~np.isfinite(all_a)).sum()}개")
        for gname, g in groups.items():
            idx = [i for i, n in enumerate(a_names) if re.search(g["match"], n) and i < all_a.shape[1]]
            if not idx:
                continue
            lo, hi = all_a[:, idx].min(), all_a[:, idx].max()
            if "range" in g:
                r = g["range"]
                lvl = R.ok if (lo >= r[0] and hi <= r[1]) else R.fail
                lvl("values", f"{gname} action 범위 [{lo:.3f}, {hi:.3f}] (허용 {r})")
            else:
                fits = [u for u, r in g["range_candidates"].items() if lo >= r[0] and hi <= r[1]]
                if len(fits) > 1:  # 여러 범위에 다 들어가면 가장 좁은 범위가 실제 단위일 가능성이 높음
                    w = {u: g["range_candidates"][u][1] - g["range_candidates"][u][0] for u in fits}
                    best = min(w, key=w.get)
                    if hi - lo > 0.2 * w[best]:  # 그 좁은 범위를 충분히 쓰고 있으면 확정
                        fits = [best]
                msg = f"{gname} action 범위 [{lo:.3f}, {hi:.3f}] → 단위 후보 {fits or '없음'}"
                (R.ok if len(fits) == 1 else R.warn)("values", msg)
        for e in ds.episodes.values():
            if a_key not in e.vectors:
                continue
            dead = [a_names[i] for i in range(min(len(a_names), e.vectors[a_key].shape[1]))
                    if e.vectors[a_key][:, i].std() < ck["static_joint_std"]]
            if dead:
                R.warn("values", f"ep{e.index}: 안 움직인 action 채널 {len(dead)}개 {dead[:4]}{'…' if len(dead) > 4 else ''}")

    # ---------------- tracking ----------------
    per_joint = defaultdict(list)
    for e in ds.episodes.values():
        if a_key not in e.vectors or s_key not in e.vectors:
            continue
        A, S = e.vectors[a_key], e.vectors[s_key]
        if A.shape[1] != S.shape[1]:
            R.warn("tracking", "action/state 차원이 달라 추종 검사 생략")
            break
        for j in range(A.shape[1]):
            k, c = best_lag_corr(A[:, j], S[:, j], ck["max_lag_frames"])
            if c > -2:
                per_joint[j].append((k, c))
    bad = []
    for j, kc in sorted(per_joint.items()):
        ks, cs = np.array([x[0] for x in kc]), np.array([x[1] for x in kc])
        name = a_names[j] if j < len(a_names) else f"dim{j}"
        line = f"{name:28} lag 중앙 {np.median(ks):4.1f}f  corr 중앙 {np.median(cs):.3f} 최소 {cs.min():.3f}"
        if np.median(cs) < ck["min_track_corr"]:
            bad.append(name)
            R.fail("tracking", line)
        else:
            R.add("INFO", "tracking", line)
    if per_joint and not bad:
        R.ok("tracking", "모든 관절 action→state 추종 정상")
    elif bad:
        R.add("INFO", "tracking", "추종 낮음 → 관절 순서·단위·부호, 혹은 action 에 장갑 원신호를 저장했는지 확인")

    # ---------------- pilots ----------------
    by_pilot = defaultdict(list)
    for e in ds.episodes.values():
        by_pilot[e.pilot or "UNKNOWN"].append(e)
    if "UNKNOWN" in by_pilot:
        R.warn("pilots", f"pilots.json 에 없는 에피소드 {len(by_pilot['UNKNOWN'])}개 "
                         f"{[e.index for e in by_pilot['UNKNOWN']][:10]}")
    for p, es in sorted(by_pilot.items()):
        d = np.array([lens[e.index] for e in es])
        succ = [e.meta.get("success") for e in es if "success" in e.meta]
        s_txt = f", 성공 {sum(bool(x) for x in succ)}/{len(succ)}" if succ else ""
        R.add("INFO", "pilots", f"{p:12} {len(es):3}개, 길이 중앙 {np.median(d):.1f}s{s_txt}")
    tasks = {e.task for e in ds.episodes.values()}
    R.add("INFO", "pilots", f"task 문자열: {sorted(t for t in tasks if t)}")

    R.print()
    if args.json:
        Path(args.json).write_text(json.dumps(
            [{"level": a, "section": b, "msg": c} for a, b, c in R.rows], ensure_ascii=False, indent=1),
            encoding="utf-8")
    sys.exit(1 if R.n_fail else 0)


if __name__ == "__main__":
    main()
