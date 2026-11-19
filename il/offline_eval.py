"""학습된 ACT / Diffusion 정책을 녹화 에피소드로 오프라인 평가한다 (로봇·시뮬 불필요).

두 가지 수치를 낸다.
  1) action 재현 오차: 녹화된 관측을 순서대로 넣고 policy.select_action 결과를 녹화 action 과 비교.
     배포 때와 같은 방식(액션 청크 큐 포함)이라 "정책이 시연을 얼마나 따라 하나"를 본다.
     - raw MSE (그룹별: 팔 rad² / 손 단위²), 정규화 MSE (차원별 녹화 action 표준편차로 나눔)
     - 에피소드별 값 + 프레임별 예측/정답 CSV (그래프용)
  2) (--val-loss) 학습 loss 와 같은 정의의 검증 loss.

과적합 검사: OVERFIT=1 로 1개 에피소드에 학습한 뒤 --set train --limit 1 로 같은 에피소드를 평가.
  정규화 MSE 가 0 근처로 안 내려가면 모델이 아니라 파이프라인(키·정규화·관절 순서) 문제다.

사용
  python offline_eval.py --ckpt outputs/<run>/checkpoints/last/pretrained_model \
                         --split splits/use10_val3_ho0_seed0.json --set val [--val-loss]

LeRobot 0.1~0.4 의 모듈 경로 차이를 흡수하도록 import 를 분기했다. server 에서 처음 돌릴 때 확인할 것.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def _imp(*paths):
    """여러 후보 경로 중 처음 import 되는 것을 돌려준다. 'mod:attr' 형식."""
    err = None
    for p in paths:
        mod, attr = p.split(":")
        try:
            return getattr(importlib.import_module(mod), attr)
        except (ImportError, AttributeError) as e:
            err = e
    raise ImportError(f"{paths}: {err}")


LeRobotDataset = _imp("lerobot.datasets.lerobot_dataset:LeRobotDataset",
                      "lerobot.common.datasets.lerobot_dataset:LeRobotDataset")
get_policy_class = _imp("lerobot.policies.factory:get_policy_class",
                        "lerobot.common.policies.factory:get_policy_class")
try:
    make_pre_post_processors = _imp("lerobot.policies.factory:make_pre_post_processors")
except ImportError:
    make_pre_post_processors = None  # < 0.4: 정규화가 정책 내부에 있음


def load_policy(ckpt: Path, device: str):
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    cls = get_policy_class(cfg["type"])
    policy = cls.from_pretrained(str(ckpt))
    policy.to(device).eval()
    pre = post = None
    if make_pre_post_processors is not None:
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ckpt))
    return policy, pre, post, cfg["type"]


def to_batch(item: dict, device: str, pre):
    obs = {k: v for k, v in item.items() if k.startswith("observation.") and torch.is_tensor(v)}
    if pre is not None:
        return pre(obs)
    return {k: v.unsqueeze(0).to(device) for k, v in obs.items()}


def action_out(a, post):
    if post is not None:
        a = post(a)
    return a.squeeze(0).float().cpu().numpy()


def group_of(name: str) -> str:
    if name.startswith("openarm_left"):
        return "arm_L"
    if name.startswith("openarm_right"):
        return "arm_R"
    if name.startswith("l_hj_") or "left_hand" in name or "rh56f1_left" in name:
        return "hand_L"
    if name.startswith("r_hj_") or "right_hand" in name or "rh56f1_right" in name:
        return "hand_R"
    return "other"


def rollout_eval(ds, policy, pre, post, device, names, out_csv: Path):
    preds, gts, eps = [], [], []
    cur = None
    with torch.no_grad():
        for i in range(len(ds)):
            item = ds[i]
            ep = int(item["episode_index"])
            if ep != cur:
                policy.reset()
                cur = ep
            a = action_out(policy.select_action(to_batch(item, device, pre)), post)
            preds.append(a)
            gts.append(item["action"].float().numpy())
            eps.append(ep)
    P, G, E = np.stack(preds), np.stack(gts), np.array(eps)

    std = G.std(0) + 1e-6
    res = {"n_frames": int(len(G)), "episodes": sorted(set(E.tolist()))}
    res["mse_norm"] = float((((P - G) / std) ** 2).mean())
    res["mse_raw_by_group"] = {}
    groups = defaultdict(list)
    for j, n in enumerate(names[: G.shape[1]]):
        groups[group_of(n)].append(j)
    for g, idx in groups.items():
        res["mse_raw_by_group"][g] = float(((P[:, idx] - G[:, idx]) ** 2).mean())
    res["mse_norm_by_joint"] = {names[j] if j < len(names) else f"dim{j}":
                                float((((P[:, j] - G[:, j]) / std[j]) ** 2).mean()) for j in range(G.shape[1])}
    res["mse_norm_by_episode"] = {int(e): float((((P[E == e] - G[E == e]) / std) ** 2).mean())
                                  for e in sorted(set(E.tolist()))}

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = [n if j < len(names) else f"dim{j}" for j, n in enumerate((names + [""] * G.shape[1])[: G.shape[1]])]
        w.writerow(["episode", "frame"] + [f"pred_{c}" for c in cols] + [f"gt_{c}" for c in cols])
        frame = 0
        for k in range(len(G)):
            frame = 0 if k == 0 or E[k] != E[k - 1] else frame + 1
            w.writerow([E[k], frame] + P[k].tolist() + G[k].tolist())
    return res


def val_loss(root, repo_id, episodes, policy, pre, device, batch_size=8, tolerance_s=1e-4):
    meta_cls = _imp("lerobot.datasets.lerobot_dataset:LeRobotDatasetMetadata",
                    "lerobot.common.datasets.lerobot_dataset:LeRobotDatasetMetadata")
    resolve = _imp("lerobot.datasets.factory:resolve_delta_timestamps",
                   "lerobot.common.datasets.factory:resolve_delta_timestamps")
    meta = meta_cls(repo_id, root=root)
    dts = resolve(policy.config, meta)
    ds = LeRobotDataset(repo_id, root=root, episodes=episodes, delta_timestamps=dts, tolerance_s=tolerance_s)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    # ACT only builds its VAE latent (mu/log_sigma) in training mode; in eval mode the KL term
    # hits None. Use training mode for the loss but switch dropout off so it stays deterministic.
    policy.train()
    for m in policy.modules():
        if isinstance(m, torch.nn.Dropout):
            m.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for batch in dl:
            batch = {k: v for k, v in batch.items() if torch.is_tensor(v) or k == "task"}
            if pre is not None:
                batch = pre(batch)
            else:
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            out = policy.forward(batch)
            loss = out[0] if isinstance(out, tuple) else out["loss"]
            bs = next(v for v in batch.values() if torch.is_tensor(v)).shape[0]
            tot += float(loss) * bs
            n += bs
    policy.eval()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help=".../checkpoints/<step>/pretrained_model")
    ap.add_argument("--split", required=True)
    ap.add_argument("--set", default="val", choices=["train", "val", "holdout"])
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N개 에피소드만 (과적합 검사: 1)")
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--val-loss", action="store_true")
    ap.add_argument("--loss-only", action="store_true", help="rollout 생략, 같은 이름 json 에 loss 만 더함")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    # merged videos drift ~1e-4 s from the parquet timestamps (11.03); 0.01 s is still < 1/3 frame at 30 fps
    ap.add_argument("--tolerance-s", type=float, default=0.01)
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    eps = split[args.set][: args.limit or None]
    if not eps:
        raise SystemExit(f"{args.set} 에피소드가 비었다")
    root = split["dataset_root"]
    repo_id = args.repo_id or f"local/{Path(root).name}"

    policy, pre, post, ptype = load_policy(ckpt, args.device)
    ds = LeRobotDataset(repo_id, root=root, episodes=eps, tolerance_s=args.tolerance_s)
    names = ds.meta.features["action"].get("names") or []
    if isinstance(names, dict):
        names = sum(names.values(), [])

    m = re.search(r"checkpoints/([^/]+)/", ckpt.as_posix())
    tag = f"{args.set}_{m.group(1) if m else 'ckpt'}"
    out_dir = Path(args.out) if args.out else ckpt.parent.parent.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {"policy": ptype, "set": args.set, "ckpt": str(ckpt), "split": args.split}
    out_json = out_dir / f"{tag}.json"
    if args.loss_only:
        res = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else res
    else:
        res.update(rollout_eval(ds, policy, pre, post, args.device, list(names), out_dir / f"{tag}_actions.csv"))
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.val_loss or args.loss_only:
        res["val_loss"] = val_loss(root, repo_id, eps, policy, pre, args.device, tolerance_s=args.tolerance_s)
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if "mse_norm" not in res:
        print(f"[{ptype}] {args.set} {len(eps)}ep  loss={res['val_loss']:.4f}  저장: {out_json}")
        return
    print(f"[{ptype}] {args.set} {len(eps)}ep {res['n_frames']}f  mse_norm={res['mse_norm']:.4f}"
          + (f"  val_loss={res['val_loss']:.4f}" if "val_loss" in res else ""))
    for g, v in res["mse_raw_by_group"].items():
        print(f"  {g:7} raw MSE {v:.5g}")
    print("  에피소드별 mse_norm:", {k: round(v, 4) for k, v in res["mse_norm_by_episode"].items()})
    print(f"저장: {out_dir / (tag + '.json')}")


if __name__ == "__main__":
    main()
