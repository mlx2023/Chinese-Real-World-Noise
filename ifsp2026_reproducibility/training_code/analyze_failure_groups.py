import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from experiment_utils import make_group, read_csv, write_csv


def _f(x):
    try:
        return float(x)
    except Exception:
        return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--metadata_csv", required=True)
    p.add_argument("--per_utt_csv", required=True)
    p.add_argument("--official-system", default="official")
    p.add_argument("--random-ft-system", default="random_ft")
    p.add_argument("--metric", default="sisdr", choices=["sisdr", "pesq", "stoi"])
    p.add_argument("--bottom_ratio", type=float, default=0.2)
    p.add_argument("--min_group_utts", type=int, default=10)
    p.add_argument("--out_json", default="failure_groups.json")
    p.add_argument("--out_csv", default=os.path.join("output", "failure_group_report.csv"))
    args = p.parse_args()

    meta_rows = read_csv(args.metadata_csv)
    meta = {}
    for r in tqdm(meta_rows, desc="load_metadata", unit="utt", dynamic_ncols=True):
        utt_id = str(r.get("utt_id", ""))
        group = r.get("group") or make_group(r.get("noise_scene"), r.get("snr"))
        meta[utt_id] = {**r, "group": group}

    eval_rows = read_csv(args.per_utt_csv)
    by_group = defaultdict(lambda: defaultdict(list))
    for r in tqdm(eval_rows, desc="aggregate_validation", unit="row", dynamic_ncols=True):
        utt_id = str(r.get("utt_id", ""))
        if utt_id not in meta:
            continue
        system = str(r.get("system", ""))
        if system not in {args.official_system, args.random_ft_system}:
            continue
        val = _f(r.get(args.metric))
        if val is None or not np.isfinite(val):
            continue
        by_group[meta[utt_id]["group"]][system].append(val)

    report: List[Dict[str, object]] = []
    for group, d in tqdm(list(by_group.items()), desc="score_groups", unit="group", dynamic_ncols=True):
        off = d.get(args.official_system, [])
        rnd = d.get(args.random_ft_system, [])
        n = min(len(off), len(rnd))
        if n < args.min_group_utts:
            continue
        official_mean = float(np.mean(off))
        random_mean = float(np.mean(rnd))
        gain = random_mean - official_mean
        report.append(
            {
                "group": group,
                "n_official": len(off),
                "n_random_ft": len(rnd),
                f"{args.official_system}_{args.metric}": official_mean,
                f"{args.random_ft_system}_{args.metric}": random_mean,
                "gain": gain,
            }
        )

    report.sort(key=lambda r: float(r["gain"]))
    k = max(1, int(np.ceil(len(report) * float(args.bottom_ratio)))) if report else 0
    failure_groups = [str(r["group"]) for r in report[:k]]
    failure_set = set(failure_groups)
    for r in tqdm(report, desc="mark_failure_groups", unit="group", dynamic_ncols=True):
        r["is_failure_group"] = str(r["group"]) in failure_set

    payload = {
        "failure_groups": failure_groups,
        "selection_metric": f"{args.metric}_gain",
        "source_split": "validation",
        "bottom_ratio": args.bottom_ratio,
        "min_group_utts": args.min_group_utts,
        "official_system": args.official_system,
        "random_ft_system": args.random_ft_system,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_csv(args.out_csv, report)
    print(f"Selected {len(failure_groups)} failure groups: {failure_groups}")
    print(f"Wrote: {args.out_json}")
    print(f"Wrote: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
