import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from experiment_utils import SYSTEM_LABELS, infer_scene_from_path, read_csv, write_csv


def mean(vals):
    vals = [float(v) for v in vals if v not in [None, ""] and np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_csv", required=True)
    p.add_argument("--metadata_csv", default="")
    p.add_argument("--official-system", default="official")
    p.add_argument("--ours-system", default="lambda01")
    p.add_argument("--metric", default="sisdr", choices=["sisdr", "pesq", "stoi"])
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--out_fig", default="")
    args = p.parse_args()

    rows = read_csv(args.eval_csv)
    for r in rows:
        if not r.get("noise_scene"):
            r["noise_scene"] = infer_scene_from_path(r.get("noise_path") or r.get("noisy_path") or "")

    counts = Counter(r["noise_scene"] for r in rows if r.get("system") == args.official_system)
    scenes = sorted([s for s, n in counts.items() if n >= args.min_count])
    out = []
    for scene in scenes:
        off = mean([r[args.metric] for r in rows if r.get("system") == args.official_system and r.get("noise_scene") == scene])
        ours = mean([r[args.metric] for r in rows if r.get("system") == args.ours_system and r.get("noise_scene") == scene])
        out.append(
            {
                "Noise scene": scene,
                "N": counts[scene],
                f"{SYSTEM_LABELS.get(args.official_system, args.official_system)} {args.metric.upper()}": off,
                f"{SYSTEM_LABELS.get(args.ours_system, args.ours_system)} {args.metric.upper()}": ours,
                "Gain": (ours - off) if off is not None and ours is not None else None,
            }
        )

    write_csv(args.out_csv, out)
    if args.out_fig and out:
        labels = [r["Noise scene"] for r in out]
        gains = [0.0 if r["Gain"] in [None, ""] else float(r["Gain"]) for r in out]
        plt.figure(figsize=(7.2, 3.8), dpi=160)
        plt.bar(labels, gains, color="#10b981")
        plt.axhline(0, color="black", linewidth=0.8)
        plt.ylabel(f"{args.metric.upper()} gain over Official")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(args.out_fig)
    print(f"Wrote: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

