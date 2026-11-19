"""에피소드 단위 학습/평가 분할을 만든다.

사수 지시 기본값: 10개 사용 → 7 학습 / 3 평가. 분할 방식은 확정 전이라 전부 인자로 둔다.
- 프레임 단위로 섞지 않는다 (같은 시연의 앞뒤 프레임이 학습·평가에 갈리면 평가가 부풀려진다).
- --stratify pilot: 파일럿별로 비율을 맞춰 뽑는다 (학습·평가 양쪽에 세 사람이 섞이게).
- --holdout-pilot: 특정 파일럿 전체를 평가로 뺀다 (조작자 일반화 실험용).
- --holdout N: train/val 과 별도로 마지막까지 안 보는 에피소드 N개.

사용
  python make_splits.py --root DS --use 10 --val 3 --seed 0
  python make_splits.py --root DS --use 50 --val-frac 0.3 --holdout 1 --stratify pilot
출력: splits/<이름>.json  + 학습 CLI 에 붙일 --dataset.episodes 문자열 출력
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from lerobot_io import load_dataset

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--use", type=int, default=10, help="전체 중 사용할 에피소드 수 (0=전부)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--val", type=int, default=None, help="평가 에피소드 개수 (기본 3)")
    g.add_argument("--val-frac", type=float, default=None)
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--stratify", choices=["none", "pilot"], default="pilot")
    ap.add_argument("--holdout-pilot", default=None)
    ap.add_argument("--only-success", action="store_true", help="pilots.json success=false 제외")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    ds = load_dataset(args.root)
    eps = list(ds.episodes.values())
    if args.only_success:
        eps = [e for e in eps if e.meta.get("success", True)]
    rng = random.Random(args.seed)

    hold_pilot = []
    if args.holdout_pilot:
        hold_pilot = [e.index for e in eps if e.pilot == args.holdout_pilot]
        eps = [e for e in eps if e.pilot != args.holdout_pilot]
        if not hold_pilot:
            raise SystemExit(f"파일럿 {args.holdout_pilot} 의 에피소드 없음")

    groups = defaultdict(list)
    for e in eps:
        groups[(e.pilot or "UNKNOWN") if args.stratify == "pilot" else "all"].append(e.index)
    for v in groups.values():
        rng.shuffle(v)

    # 라운드로빈으로 그룹을 섞어 한 줄로 → 앞에서부터 use 개를 쓰면 그룹 비율이 유지됨
    order, keys = [], sorted(groups)
    while any(groups[k] for k in keys):
        for k in keys:
            if groups[k]:
                order.append(groups[k].pop())
    n_use = len(order) if args.use in (0, None) else min(args.use, len(order))
    if args.use and args.use > len(order):
        print(f"[WARN] 요청 {args.use}개 > 사용 가능 {len(order)}개 → {len(order)}개 사용")
    order = order[:n_use]

    holdout = order[: args.holdout]
    rest = order[args.holdout:]
    if args.val is not None:
        n_val = args.val
    elif args.val_frac is not None:
        n_val = max(1, round(len(rest) * args.val_frac))
    else:
        n_val = 3
    # rest 도 라운드로빈 순서라 앞쪽 n_val 개가 그룹 균형을 가진다
    val, train = sorted(rest[:n_val]), sorted(rest[n_val:])
    if not train:
        raise SystemExit("train 이 비었다")

    pilot_of = {e.index: e.pilot for e in ds.episodes.values()}
    out = {
        "dataset_root": str(Path(args.root).resolve()),
        "seed": args.seed,
        "args": vars(args),
        "train": train,
        "val": val,
        "holdout": sorted(holdout + hold_pilot),
        "pilot_of": {str(i): pilot_of[i] for i in train + val + holdout + hold_pilot},
    }
    name = args.name or f"use{n_use}_val{len(val)}_ho{len(out['holdout'])}_seed{args.seed}"
    path = HERE / "splits" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def cnt(ids):
        c = defaultdict(int)
        for i in ids:
            c[pilot_of[i] or "UNKNOWN"] += 1
        return dict(c)

    print(f"저장: {path}")
    for k in ("train", "val", "holdout"):
        print(f"  {k:8} {len(out[k]):3}개 {cnt(out[k])}  {out[k]}")
    print(f"\n--dataset.episodes='{json.dumps(train)}'")


if __name__ == "__main__":
    main()
