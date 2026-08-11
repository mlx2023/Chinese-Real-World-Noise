import argparse
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from experiment_utils import SYSTEM_LABELS, read_csv, write_csv


BINS: List[Tuple[str, float, float, bool]] = [
    ("-5-0 dB", -5.0, 0.0, False),
    ("0-5 dB", 0.0, 5.0, False),
    ("5-10 dB", 5.0, 10.0, False),
    ("10-15 dB", 10.0, 15.0, True),
]


def bin_name(snr: float) -> str:
    for label, lo, hi, closed_hi in BINS:
        if snr >= lo and (snr < hi or (closed_hi and snr <= hi)):
            return label
    return "out_of_range"


def mean(vals):
    vals = [float(v) for v in vals if v not in [None, ""] and np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_csv", required=True)
    p.add_argument("--metadata_csv", default="")
    p.add_argument("--official-system", default="official")
    p.add_argument("--ours-system", default="lambda01")
    p.add_argument("--out_csv", required=True)
    p.add_argument("--out_fig", default="")
    args = p.parse_args()

    rows = read_csv(args.eval_csv)
    for r in rows:
        r["snr_bin"] = bin_name(float(r.get("snr", "nan")))

    out = []
    for label, _, _, _ in BINS:
        off = mean([r["sisdr"] for r in rows if r.get("system") == args.official_system and r.get("snr_bin") == label])
        ours = mean([r["sisdr"] for r in rows if r.get("system") == args.ours_system and r.get("snr_bin") == label])
        out.append(
            {
                "SNR bin": label,
                f"{SYSTEM_LABELS.get(args.official_system, args.official_system)} SI-SDR": off,
                f"{SYSTEM_LABELS.get(args.ours_system, args.ours_system)} SI-SDR": ours,
                "Gain": (ours - off) if off is not None and ours is not None else None,
            }
        )

    write_csv(args.out_csv, out)
    if args.out_fig:
        xs = [r["SNR bin"] for r in out]
        ys = [0.0 if r["Gain"] in [None, ""] else float(r["Gain"]) for r in out]
        plt.figure(figsize=(6.4, 3.6), dpi=160)
        plt.bar(xs, ys, color="#3b82f6")
        plt.axhline(0, color="black", linewidth=0.8)
        plt.ylabel("SI-SDR gain over Official (dB)")
        plt.xlabel("Input SNR bin")
        plt.tight_layout()
        plt.savefig(args.out_fig)
    print(f"Wrote: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

