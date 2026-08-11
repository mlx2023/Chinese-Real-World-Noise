import argparse
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from experiment_utils import read_csv, write_csv


def paired_values(rows: List[Dict[str, str]], baseline: str, target: str, metric: str) -> Tuple[np.ndarray, np.ndarray]:
    by_id = defaultdict(dict)
    for r in rows:
        if r.get("system") in {baseline, target} and r.get(metric) not in [None, ""]:
            by_id[r["utt_id"]][r["system"]] = float(r[metric])
    a, b = [], []
    for _, d in by_id.items():
        if baseline in d and target in d:
            a.append(d[baseline])
            b.append(d[target])
    return np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)


def pvalue_paired_t(diff: np.ndarray) -> float:
    try:
        from scipy.stats import ttest_1samp

        return float(ttest_1samp(diff, popmean=0.0, nan_policy="omit").pvalue)
    except Exception:
        if diff.size < 2:
            return float("nan")
        se = diff.std(ddof=1) / np.sqrt(diff.size)
        if se <= 0:
            return 0.0 if abs(diff.mean()) > 0 else 1.0
        z = abs(diff.mean() / se)
        return float(2.0 * (1.0 - 0.5 * (1.0 + np.math.erf(z / np.sqrt(2.0)))))


def bootstrap_ci(diff: np.ndarray, n_bootstrap: int, seed: int) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diff.size
    if n == 0:
        return float("nan"), float("nan")
    means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        means[i] = diff[idx].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_csv", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--baseline-system", default="official")
    p.add_argument("--target-system", default="lambda01")
    p.add_argument("--metrics", default="sisdr,pesq,stoi")
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    rows = read_csv(args.eval_csv)
    out = []
    for metric in [m.strip() for m in args.metrics.split(",") if m.strip()]:
        base, target = paired_values(rows, args.baseline_system, args.target_system, metric)
        diff = target - base
        diff = diff[np.isfinite(diff)]
        lo, hi = bootstrap_ci(diff, args.n_bootstrap, args.seed)
        out.append(
            {
                "Metric": metric,
                "Baseline": args.baseline_system,
                "Target": args.target_system,
                "N paired": int(diff.size),
                "Gain": float(diff.mean()) if diff.size else None,
                "95% CI low": lo,
                "95% CI high": hi,
                "p-value": pvalue_paired_t(diff) if diff.size else None,
            }
        )
    write_csv(args.out_csv, out)
    print(f"Wrote: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

