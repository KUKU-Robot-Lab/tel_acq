#!/usr/bin/env python3
"""Open-loop BC check: policy vs demo replay per episode, from act_tilt_sim_eval --trace runs with attached cups.

Cup geometry is recomputed from the traced palm poses with ONE T_in json for every run, so differences come from the
arm paths only. Per episode and run: source tilt (peak, time of peak, time above 90 deg), source mouth relative to the
receiver mouth while the source is past 90 deg (horizontal and vertical, mean and max), palm path RMS vs the demo.

    ~/rl_ws/IsaacLab3/.venv/bin/python il/sim/bc_compare.py --tin calib/tin_bank_mean.json --out bc/report \\
        demo=bc/demo p14_010000=bc/p14_010000 ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tin_fit import good_env, mouths  # noqa: E402

FPS = 30


def load(run_dirs: list, ep: int):
    """First trace of episode ep in any of the run's dirs (a run split across hosts = several dirs)."""
    f = next((g for rd in run_dirs for g in Path(rd).glob(f"*_ep{ep}_seed*_trace.npz")), None)
    return np.load(f) if f else None


def metrics(d, tin: dict) -> dict:
    n0, e = int(d["n_pre"]), good_env(d)
    ms, mr, a_s, _ = (v[n0:, e] for v in mouths(d, tin["T_in_r"], tin["T_in_l"]))
    tilt = np.degrees(np.arccos(np.clip(a_s[:, 2], -1, 1)))
    over = tilt > 90
    dm = (ms - mr)[over] * 1e3
    h = np.linalg.norm(dm[:, :2], axis=-1) if len(dm) else np.array([np.nan])
    v = dm[:, 2] if len(dm) else np.array([np.nan])
    return {"tilt": tilt, "palm": np.concatenate([d["palm_r"][n0:, e], d["palm_l"][n0:, e]], -1),
            "peak_deg": float(tilt.max()), "t_peak_s": float(tilt.argmax() / FPS), "t_over90_s": float(over.sum() / FPS),
            "h_mean_mm": float(h.mean()), "h_max_mm": float(h.max()), "v_mean_mm": float(v.mean()), "v_min_mm": float(v.min())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=run_dir[,run_dir2] (first = the demo replay)")
    ap.add_argument("--tin", required=True)
    ap.add_argument("--episodes", default="8,28,33,5,25")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tin = {k: np.array(v) for k, v in json.loads(Path(a.tin).read_text()).items() if k.startswith("T_in")}
    runs = [(r.split("=")[0], r.split("=")[1].split(",")) for r in a.runs]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in (int(x) for x in a.episodes.split(",")):
        fig, ax = plt.subplots(figsize=(8, 3.5))
        demo = None
        for name, rd in runs:
            d = load(rd, ep)
            if d is None:
                continue
            m = metrics(d, tin)
            demo = demo or m
            n = min(len(m["palm"]), len(demo["palm"]))
            m["palm_rms_mm"] = float(np.sqrt(((m["palm"][:n] - demo["palm"][:n]) ** 2).sum(-1).mean()) * 1e3)
            ax.plot(np.arange(len(m["tilt"])) / FPS, m["tilt"], label=name, lw=2 if name == runs[0][0] else 1.2)
            rows.append({"episode": ep, "run": name, **{k: round(v, 1) for k, v in m.items() if isinstance(v, float)}})
        ax.axhline(90, color="gray", lw=0.8, ls="--")
        ax.set(xlabel="time from policy start [s]", ylabel="source tilt from vertical [deg]", title=f"episode {ep}: source cup tilt")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"tilt_ep{ep}.png", dpi=110)
        plt.close(fig)
    keys = ["episode", "run", "peak_deg", "t_peak_s", "t_over90_s", "h_mean_mm", "h_max_mm", "v_mean_mm", "v_min_mm", "palm_rms_mm"]
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows]
    (out / "bc_table.md").write_text(f"T_in: {a.tin} (same for every run)\n\n" + "\n".join(lines) + "\n")
    (out / "bc_table.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
