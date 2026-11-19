"""motion_acq 데이터셋 → ACT/DP 학습용 데이터셋 변환 (원본은 건드리지 않고 복사본을 만든다).

왜 필요한가
  motion_acq(teleop-record)는 팔·손·목을 다른 키에 저장한다.
    action / observation.state            : 팔 14 (openarm_{left,right}_joint1..7.pos, rad)
    action.hand.<side> / observation.hand.<side>.state : 손 6 (<l|r>_hj_thumb_1..pinky_1, rad)
    action.head / observation.head.state   : 목 2 (pan, tilt, rad)
  LeRobot ACT/DP 는 'action' 과 'observation.state' 만 쓴다. 그대로 학습하면 **손을 학습하지 않는다**.
  이 스크립트가 손(+선택적으로 목)을 이어 붙여 action/observation.state 를 26(또는 28)차원으로 만든다.

결과 순서: 팔 L1..7, 팔 R1..7, 손 L 6, 손 R 6, [목 pan, tilt]
영상(videos/)은 그대로 복사한다. info.json features 와 meta/stats.json 의 두 키를 다시 계산한다.

사용
  python merge_policy_features.py --src ~/.cache/huggingface/lerobot/<repo> --dst ~/rl_ws/data/cup_pour_merged
  python merge_policy_features.py --src ... --dst ... --head      # 목도 정책이 움직이게 할 때
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

SIDES = ("left", "right")


def parts(head: bool):
    """(새 키, [원본 키들]) 목록."""
    act = ["action"] + [f"action.hand.{s}" for s in SIDES] + (["action.head"] if head else [])
    obs = ["observation.state"] + [f"observation.hand.{s}.state" for s in SIDES] + (["observation.head.state"] if head else [])
    return {"action": act, "observation.state": obs}


def stats_of(x: np.ndarray) -> dict:
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "count": [int(len(x))],
            **{f"q{q:02d}": np.percentile(x, q, axis=0).tolist() for q in (1, 10, 50, 90, 99)}}


def stack(col: pd.Series) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float32) for v in col.to_numpy()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--head", action="store_true", help="목 pan/tilt 도 action/state 에 포함")
    ap.add_argument("--force", action="store_true", help="dst 가 있으면 지우고 다시 만든다")
    ap.add_argument("--pilot", default="", help="이 녹화 폴더의 파일럿 이름 → meta/pilots.json 자동 생성")
    ap.add_argument("--failed", default="", help="실패로 표시할 에피소드 번호, 쉼표 구분 (예: 3,5). 나머지는 성공")
    args = ap.parse_args()
    if args.pilot and not args.pilot.replace("_", "").replace("-", "").isalnum():
        raise SystemExit("--pilot 은 영문·숫자·-·_ 만 (예: youngseok)")
    failed = {int(x) for x in args.failed.replace(" ", "").split(",") if x}

    src, dst = Path(args.src).expanduser(), Path(args.dst).expanduser()
    if dst.exists():
        if not args.force:
            raise SystemExit(f"{dst} 가 이미 있음 (--force 로 덮어쓰기)")
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    info_p = dst / "meta" / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    feats = info["features"]
    plan = parts(args.head)
    for new, srcs in plan.items():
        missing = [k for k in srcs if k not in feats]
        if missing:
            raise SystemExit(f"원본에 키 없음: {missing}\n있는 키: {sorted(feats)}\n"
                             "(손 사이드카 없이 녹화했거나 --no-sidecars 였는지 확인)")

    names = {new: sum((list(feats[k].get("names") or [f"{k}[{i}]" for i in range(feats[k]["shape"][0])])
                       for k in srcs), []) for new, srcs in plan.items()}

    files = sorted((dst / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"{dst/'data'} 에 parquet 없음")
    status_keys = [f"observation.hand.{s}.status" for s in SIDES] + (["observation.head.status"] if args.head else [])
    all_vals = {k: [] for k in plan}
    per_ep = {k: {} for k in plan}
    bad_status = 0
    total = 0
    for f in files:
        df = pd.read_parquet(f)
        for new, srcs in plan.items():
            x = np.concatenate([stack(df[k]) for k in srcs], axis=1)
            df[new] = list(x)
            all_vals[new].append(x)
            for ep, idx in df.groupby("episode_index").indices.items():
                per_ep[new].setdefault(int(ep), []).append(x[idx])
        for sk in status_keys:
            if sk in df.columns:
                s = stack(df[sk]).reshape(-1)
                bad_status += int((s != 1).sum())
        total += len(df)
        df.to_parquet(f, index=False)

    for new in plan:
        d = all_vals[new][0].shape[1] if all_vals[new] else 0
        feats[new] = {"dtype": "float32", "shape": [d], "names": names[new]}
    info["features"] = feats
    info_p.write_text(json.dumps(info, indent=4, ensure_ascii=False), encoding="utf-8")

    st_p = dst / "meta" / "stats.json"
    stats = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {}
    for new in plan:
        stats[new] = stats_of(np.concatenate(all_vals[new]))
    st_p.write_text(json.dumps(stats, indent=4), encoding="utf-8")

    # v3.0: meta/episodes/*.parquet 의 에피소드별 stats 컬럼도 맞춘다
    for ep_f in sorted((dst / "meta" / "episodes").rglob("*.parquet")) if (dst / "meta" / "episodes").exists() else []:
        em = pd.read_parquet(ep_f)
        for new in plan:
            drop = [c for c in em.columns if c.startswith(f"stats/{new}/")]
            em = em.drop(columns=drop)
            rows = [stats_of(np.concatenate(per_ep[new][int(e)])) if int(e) in per_ep[new] else None
                    for e in em["episode_index"]]
            for stat in ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"):
                em[f"stats/{new}/{stat}"] = [np.asarray(r[stat]) if r else None for r in rows]
        em.to_parquet(ep_f, index=False)

    eps = sorted(next(iter(per_ep.values())).keys()) if per_ep else []
    pil_p = dst / "meta" / "pilots.json"
    if args.pilot:
        unknown = failed - set(eps)
        if unknown:
            shutil.rmtree(dst)  # 반쯤 만든 복사본을 남기지 않는다 (같은 --dst 로 바로 재실행 가능)
            raise SystemExit(f"--failed 에 없는 에피소드 번호: {sorted(unknown)} (있는 번호: {eps})")
        side = {str(e): {"pilot": args.pilot, "success": e not in failed, "note": ""} for e in eps}
        pil_p.write_text(json.dumps(side, indent=1, ensure_ascii=False), encoding="utf-8")
        pil_msg = f"pilots.json 생성: {args.pilot} {len(eps)}개 (실패 {sorted(failed) or '없음'})"
    elif pil_p.exists():
        pil_msg = "pilots.json: 원본에 있던 것 유지"
    else:
        pil_msg = "pilots.json 없음 ← --pilot <이름> 으로 다시 실행 권장"

    print(f"완료 → {dst}")
    print(f"  {pil_msg}")
    for new in plan:
        print(f"  {new}: {len(names[new])}차원  {names[new][0]} … {names[new][-1]}")
    print(f"  프레임 {total}개, 손/목 상태가 running(1)이 아닌 값 {bad_status}개"
          + ("  ← 0 이 아니면 해당 구간 손 값이 0 으로 채워졌을 수 있음 (check_dataset 확인)" if bad_status else ""))


if __name__ == "__main__":
    main()
