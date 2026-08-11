import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np
from tqdm import tqdm


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def to_float(value: str):
    try:
        v = float(value)
    except Exception:
        return None
    return v if np.isfinite(v) else None


def collect_values(per_utt_csv: str, system: str, metric: str) -> List[float]:
    values = []
    for row in read_csv(per_utt_csv):
        if str(row.get("system", "")) != system:
            continue
        val = to_float(row.get(metric, ""))
        if val is not None:
            values.append(val)
    return values


def collect_failures(per_utt_csv: str, system: str, metric: str, threshold: float):
    rows = read_csv(per_utt_csv)
    selected = []
    by_group_total = Counter()
    by_group_fail = Counter()
    by_group_values = defaultdict(list)

    for row in tqdm(rows, desc=f"scan_{os.path.basename(per_utt_csv)}", unit="row", dynamic_ncols=True):
        if str(row.get("system", "")) != system:
            continue
        val = to_float(row.get(metric, ""))
        if val is None:
            continue
        group = str(row.get("group", "") or "unknown")
        by_group_total[group] += 1
        by_group_values[group].append(val)
        if val < threshold:
            by_group_fail[group] += 1
            selected.append(
                {
                    "utt_id": str(row.get("utt_id", "")),
                    "group": group,
                    "snr": row.get("snr", ""),
                    metric: val,
                    "clean_path": row.get("clean_path", ""),
                    "noisy_path": row.get("noisy_path", ""),
                }
            )

    group_rows = []
    for group in sorted(by_group_total):
        total = int(by_group_total[group])
        fail = int(by_group_fail[group])
        vals = by_group_values[group]
        group_rows.append(
            {
                "group": group,
                "n_total": total,
                "n_failure": fail,
                "failure_rate": fail / total if total else 0.0,
                f"mean_{metric}": float(np.mean(vals)) if vals else "",
                f"median_{metric}": float(np.median(vals)) if vals else "",
            }
        )
    return selected, group_rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--val-per-utt-csv", required=True)
    p.add_argument("--train-per-utt-csv", required=True)
    p.add_argument("--system", default="random_ft")
    p.add_argument("--metric", default="sisdr", choices=["sisdr", "stoi", "pesq"])
    p.add_argument(
        "--bottom-ratio",
        type=float,
        default=0.2,
        help="Use this lower-tail validation quantile as the threshold when --threshold is not set.",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional fixed metric threshold. If omitted, it is calibrated from validation by --bottom-ratio.",
    )
    p.add_argument("--out-json", default="failure_targets_bottom20_sisdr.json")
    p.add_argument("--out-val-failures-csv", default=os.path.join("output", "val_bottom20_sisdr_failures.csv"))
    p.add_argument("--out-train-failures-csv", default=os.path.join("output", "train_bottom20_sisdr_failures.csv"))
    p.add_argument("--out-group-report-csv", default=os.path.join("output", "enhanced_failure_group_report.csv"))
    args = p.parse_args()

    threshold_source = "fixed"
    threshold = args.threshold
    if threshold is None:
        vals = collect_values(args.val_per_utt_csv, args.system, args.metric)
        if not vals:
            raise ValueError(f"No {args.metric} values found for system={args.system} in {args.val_per_utt_csv}")
        br = max(0.0, min(1.0, float(args.bottom_ratio)))
        threshold = float(np.quantile(np.asarray(vals, dtype=np.float64), br))
        threshold_source = f"validation_bottom_{br:g}"

    val_failures, val_group_rows = collect_failures(args.val_per_utt_csv, args.system, args.metric, threshold)
    train_failures, train_group_rows = collect_failures(args.train_per_utt_csv, args.system, args.metric, threshold)

    write_csv(args.out_val_failures_csv, val_failures)
    write_csv(args.out_train_failures_csv, train_failures)

    report_rows = []
    for split, rows in [("validation", val_group_rows), ("train", train_group_rows)]:
        for row in rows:
            report_rows.append({"split": split, **row})
    write_csv(args.out_group_report_csv, report_rows)

    payload = {
        "selection_type": "validation_quantile_enhanced_metric" if args.threshold is None else "enhanced_metric_threshold",
        "system": args.system,
        "metric": args.metric,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "bottom_ratio": args.bottom_ratio if args.threshold is None else None,
        "failure_rule": f"{args.system}.{args.metric} < {threshold}",
        "source_split_for_rule": "validation",
        "training_targets": "train utterances satisfying the same enhanced metric threshold",
        "failure_groups": [],
        "failure_utt_ids": [str(r["utt_id"]) for r in train_failures],
        "validation": {
            "num_failure": len(val_failures),
            "group_report": val_group_rows,
        },
        "train": {
            "num_failure": len(train_failures),
            "group_report": train_group_rows,
        },
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Threshold: {threshold} ({threshold_source})")
    print(f"Validation failures: {len(val_failures)}")
    print(f"Training failure targets: {len(train_failures)}")
    print(f"Wrote: {args.out_json}")
    print(f"Wrote: {args.out_val_failures_csv}")
    print(f"Wrote: {args.out_train_failures_csv}")
    print(f"Wrote: {args.out_group_report_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
