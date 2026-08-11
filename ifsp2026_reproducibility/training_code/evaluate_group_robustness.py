import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

from experiment_utils import SYSTEM_LABELS, make_group, read_csv, write_csv


UP_METRICS = {"sisdr", "pesq", "stoi"}
DOWN_METRICS = {"cer", "wer"}


def _f(x) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _mean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def _metric_label(metric: str) -> str:
    return metric.upper() if metric != "sisdr" else "SI-SDR"


def _better_suffix(metric: str) -> str:
    return "down" if metric in DOWN_METRICS else "up"


def _gain(target: Optional[float], baseline: Optional[float], metric: str) -> Optional[float]:
    if target is None or baseline is None:
        return None
    # Positive gain should always mean better than baseline.
    if metric in DOWN_METRICS:
        return baseline - target
    return target - baseline


def _load_metadata(path: str) -> Dict[str, Dict[str, str]]:
    rows = read_csv(path)
    meta = {}
    for r in tqdm(rows, desc="load_metadata", unit="utt", dynamic_ncols=True):
        group = r.get("group") or make_group(r.get("noise_scene"), r.get("snr"))
        meta[str(r.get("utt_id", ""))] = {**r, "group": group}
    return meta


def _collect_values(rows: List[Dict[str, str]], meta: Dict[str, Dict[str, str]], systems: List[str], metrics: List[str]):
    vals = defaultdict(lambda: defaultdict(list))
    group_vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    low_vals = defaultdict(lambda: defaultdict(list))
    for r in tqdm(rows, desc="aggregate_results", unit="row", dynamic_ncols=True):
        system = str(r.get("system", ""))
        if system not in systems:
            continue
        utt_id = str(r.get("utt_id", ""))
        if utt_id not in meta:
            continue
        mrow = meta[utt_id]
        group = str(mrow.get("group", ""))
        is_low = False
        try:
            is_low = float(mrow.get("snr", 999.0)) < 0.0
        except Exception:
            is_low = False
        for metric in metrics:
            val = _f(r.get(metric))
            if val is None:
                continue
            vals[system][metric].append(val)
            group_vals[system][group][metric].append(val)
            if is_low:
                low_vals[system][metric].append(val)
    return vals, group_vals, low_vals


def _failure_values_from_groups(group_vals, failure_groups, systems, metrics):
    out = defaultdict(lambda: defaultdict(list))
    for system in systems:
        for group in failure_groups:
            for metric in metrics:
                out[system][metric].extend(group_vals[system][group][metric])
    return out


def _failure_values_from_rows(rows: List[Dict[str, str]], meta: Dict[str, Dict[str, str]], systems: List[str], metrics: List[str], failure_utt_ids: set):
    out = defaultdict(lambda: defaultdict(list))
    for r in tqdm(rows, desc="aggregate_failure_targets", unit="row", dynamic_ncols=True):
        system = str(r.get("system", ""))
        if system not in systems:
            continue
        utt_id = str(r.get("utt_id", ""))
        if utt_id not in failure_utt_ids or utt_id not in meta:
            continue
        for metric in metrics:
            val = _f(r.get(metric))
            if val is not None:
                out[system][metric].append(val)
    return out


def _group_means(group_vals, system: str, metric: str) -> Dict[str, float]:
    out = {}
    for group, md in group_vals[system].items():
        v = _mean(md[metric])
        if v is not None:
            out[group] = v
    return out


def _worst_group(group_vals, system: str, metric: str):
    means = _group_means(group_vals, system, metric)
    if not means:
        return None, None, None
    if metric in DOWN_METRICS:
        group = max(means, key=means.get)
    else:
        group = min(means, key=means.get)
    return group, means[group], float(np.std(list(means.values())))


def _write_overall(vals, systems, metrics, out_dir: str, baseline_system: str, target_system: str):
    rows = []
    for s in tqdm(systems, desc="overall_table", unit="system", dynamic_ncols=True):
        row = {"System": SYSTEM_LABELS.get(s, s)}
        for metric in metrics:
            row[f"Overall {_metric_label(metric)} {_better_suffix(metric)}"] = _mean(vals[s][metric])
        rows.append(row)
    write_csv(os.path.join(out_dir, "table_overall_metrics.csv"), rows)

    gain_row = {"Comparison": f"{SYSTEM_LABELS.get(target_system, target_system)} - {SYSTEM_LABELS.get(baseline_system, baseline_system)}"}
    for metric in metrics:
        gain_row[f"Overall {_metric_label(metric)} gain"] = _gain(_mean(vals[target_system][metric]), _mean(vals[baseline_system][metric]), metric)
    write_csv(os.path.join(out_dir, "table_overall_gain_vs_random_ft.csv"), [gain_row])


def _write_failure(failure_vals, systems, metrics, out_dir: str, baseline_system: str, target_system: str):
    rows = []
    for s in tqdm(systems, desc="failure_group_table", unit="system", dynamic_ncols=True):
        row = {"System": SYSTEM_LABELS.get(s, s)}
        for metric in metrics:
            row[f"Failure-group {_metric_label(metric)} {_better_suffix(metric)}"] = _mean(failure_vals[s][metric])
        rows.append(row)
    write_csv(os.path.join(out_dir, "table_failure_group_metrics.csv"), rows)

    gain_row = {"Comparison": f"{SYSTEM_LABELS.get(target_system, target_system)} - {SYSTEM_LABELS.get(baseline_system, baseline_system)}"}
    for metric in metrics:
        gain_row[f"Failure-group {_metric_label(metric)} gain"] = _gain(_mean(failure_vals[target_system][metric]), _mean(failure_vals[baseline_system][metric]), metric)
    write_csv(os.path.join(out_dir, "table_failure_group_gain_vs_random_ft.csv"), [gain_row])


def _write_low_snr(low_vals, systems, metrics, out_dir: str, baseline_system: str, target_system: str):
    rows = []
    for s in tqdm(systems, desc="low_snr_table", unit="system", dynamic_ncols=True):
        row = {"System": SYSTEM_LABELS.get(s, s)}
        for metric in metrics:
            row[f"Low-SNR {_metric_label(metric)} {_better_suffix(metric)}"] = _mean(low_vals[s][metric])
        rows.append(row)
    write_csv(os.path.join(out_dir, "table_low_snr_metrics.csv"), rows)

    gain_row = {"Comparison": f"{SYSTEM_LABELS.get(target_system, target_system)} - {SYSTEM_LABELS.get(baseline_system, baseline_system)}"}
    for metric in metrics:
        gain_row[f"Low-SNR {_metric_label(metric)} gain"] = _gain(_mean(low_vals[target_system][metric]), _mean(low_vals[baseline_system][metric]), metric)
    write_csv(os.path.join(out_dir, "table_low_snr_gain_vs_random_ft.csv"), [gain_row])


def _write_worst(group_vals, vals, systems, metrics, out_dir: str, baseline_system: str, target_system: str):
    rows = []
    for s in tqdm(systems, desc="worst_group_table", unit="system", dynamic_ncols=True):
        row = {"System": SYSTEM_LABELS.get(s, s)}
        for metric in metrics:
            group, worst, std = _worst_group(group_vals, s, metric)
            row[f"Mean {_metric_label(metric)} {_better_suffix(metric)}"] = _mean(vals[s][metric])
            row[f"Worst-group name ({metric})"] = group
            row[f"Worst-group {_metric_label(metric)} {_better_suffix(metric)}"] = worst
            row[f"Std across groups ({metric}) down"] = std
        rows.append(row)
    write_csv(os.path.join(out_dir, "table_worst_group_metrics.csv"), rows)

    gain_row = {"Comparison": f"{SYSTEM_LABELS.get(target_system, target_system)} - {SYSTEM_LABELS.get(baseline_system, baseline_system)}"}
    for metric in metrics:
        _, base_worst, base_std = _worst_group(group_vals, baseline_system, metric)
        _, target_worst, target_std = _worst_group(group_vals, target_system, metric)
        gain_row[f"Worst-group {_metric_label(metric)} gain"] = _gain(target_worst, base_worst, metric)
        gain_row[f"Std across groups ({metric}) reduction"] = (base_std - target_std) if base_std is not None and target_std is not None else None
    write_csv(os.path.join(out_dir, "table_worst_group_gain_vs_random_ft.csv"), [gain_row])


def _write_group_detail(group_vals, systems, metrics, failure_groups, out_dir: str):
    groups = sorted(set(g for d in group_vals.values() for g in d.keys()))
    detail = []
    for g in tqdm(groups, desc="group_detail_table", unit="group", dynamic_ncols=True):
        row = {"group": g, "is_failure_group": g in failure_groups}
        for s in systems:
            for metric in metrics:
                row[f"{s}_{metric}"] = _mean(group_vals[s][g][metric])
        detail.append(row)
    write_csv(os.path.join(out_dir, "table_scene_snr_group_metrics.csv"), detail)


def _write_key_gain_summary(vals, failure_vals, low_vals, group_vals, metrics, out_dir: str, baseline_system: str, target_system: str):
    rows = []
    for metric in metrics:
        _, base_worst, base_std = _worst_group(group_vals, baseline_system, metric)
        _, target_worst, target_std = _worst_group(group_vals, target_system, metric)
        rows.append(
            {
                "Metric": _metric_label(metric),
                "Overall gain": _gain(_mean(vals[target_system][metric]), _mean(vals[baseline_system][metric]), metric),
                "Failure-group gain": _gain(_mean(failure_vals[target_system][metric]), _mean(failure_vals[baseline_system][metric]), metric),
                "Worst-group gain": _gain(target_worst, base_worst, metric),
                "Low-SNR gain": _gain(_mean(low_vals[target_system][metric]), _mean(low_vals[baseline_system][metric]), metric),
                "Std reduction": (base_std - target_std) if base_std is not None and target_std is not None else None,
                "Positive gain means": "lower is better" if metric in DOWN_METRICS else "higher is better",
            }
        )
    write_csv(os.path.join(out_dir, "table_failure_aware_gain_summary.csv"), rows)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--metadata_csv", required=True)
    p.add_argument("--per_utt_csv", required=True)
    p.add_argument("--failure_groups", required=True, help="failure_targets_*.json or failure_groups.json")
    p.add_argument("--systems", default="official,random_ft,failure_aware_ft")
    p.add_argument("--metrics", default="sisdr,pesq,stoi")
    p.add_argument("--asr_csv", default="", help="Optional pseudo-ASR per-utterance CSV containing cer/wer")
    p.add_argument("--asr_metrics", default="cer,wer")
    p.add_argument("--baseline-system", default="random_ft")
    p.add_argument("--target-system", default="failure_aware_ft")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    systems = [x.strip() for x in args.systems.split(",") if x.strip()]
    metrics = [x.strip() for x in args.metrics.split(",") if x.strip()]
    failure_payload = json.load(open(args.failure_groups, "r", encoding="utf-8"))
    failure_groups = set(failure_payload.get("failure_groups", []))
    failure_utt_ids = set(str(x) for x in failure_payload.get("failure_utt_ids", []))
    meta = _load_metadata(args.metadata_csv)

    eval_rows = read_csv(args.per_utt_csv)
    vals, group_vals, low_vals = _collect_values(eval_rows, meta, systems, metrics)
    if failure_utt_ids:
        failure_vals = _failure_values_from_rows(eval_rows, meta, systems, metrics, failure_utt_ids)
    else:
        failure_vals = _failure_values_from_groups(group_vals, failure_groups, systems, metrics)

    _write_overall(vals, systems, metrics, args.out_dir, args.baseline_system, args.target_system)
    _write_failure(failure_vals, systems, metrics, args.out_dir, args.baseline_system, args.target_system)
    _write_worst(group_vals, vals, systems, metrics, args.out_dir, args.baseline_system, args.target_system)
    _write_low_snr(low_vals, systems, metrics, args.out_dir, args.baseline_system, args.target_system)
    _write_group_detail(group_vals, systems, metrics, failure_groups, args.out_dir)
    _write_key_gain_summary(vals, failure_vals, low_vals, group_vals, metrics, args.out_dir, args.baseline_system, args.target_system)

    if args.asr_csv:
        asr_metrics = [x.strip() for x in args.asr_metrics.split(",") if x.strip()]
        asr_vals, asr_group_vals, asr_low_vals = _collect_values(read_csv(args.asr_csv), meta, systems, asr_metrics)
        if failure_utt_ids:
            asr_failure_vals = _failure_values_from_rows(read_csv(args.asr_csv), meta, systems, asr_metrics, failure_utt_ids)
        else:
            asr_failure_vals = _failure_values_from_groups(asr_group_vals, failure_groups, systems, asr_metrics)
        asr_dir = os.path.join(args.out_dir, "asr")
        os.makedirs(asr_dir, exist_ok=True)
        _write_overall(asr_vals, systems, asr_metrics, asr_dir, args.baseline_system, args.target_system)
        _write_failure(asr_failure_vals, systems, asr_metrics, asr_dir, args.baseline_system, args.target_system)
        _write_worst(asr_group_vals, asr_vals, systems, asr_metrics, asr_dir, args.baseline_system, args.target_system)
        _write_low_snr(asr_low_vals, systems, asr_metrics, asr_dir, args.baseline_system, args.target_system)
        _write_key_gain_summary(asr_vals, asr_failure_vals, asr_low_vals, asr_group_vals, asr_metrics, asr_dir, args.baseline_system, args.target_system)

    print(f"Wrote robustness tables to: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
