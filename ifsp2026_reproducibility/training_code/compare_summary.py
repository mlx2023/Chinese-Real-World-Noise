import argparse
import os
from typing import Any, Dict, List, Optional

import numpy as np

from experiment_utils import SYSTEM_LABELS, ensure_dir, read_csv, write_csv


def mean(rows: List[Dict[str, str]], system: str, col: str) -> Optional[float]:
    vals = []
    for r in rows:
        if r.get("system") == system and r.get(col) not in [None, ""]:
            try:
                vals.append(float(r[col]))
            except Exception:
                pass
    return float(np.mean(vals)) if vals else None


def write_test_only(eval_rows: List[Dict[str, str]], out_dir: str) -> None:
    systems = ["noisy", "official", "lambda0", "lambda01", "lambda02"]
    out = []
    for s in systems:
        out.append(
            {
                "System": SYSTEM_LABELS.get(s, s),
                "SI-SDR ↑": mean(eval_rows, s, "sisdr"),
                "STOI ↑": mean(eval_rows, s, "stoi"),
                "PESQ ↑": mean(eval_rows, s, "pesq"),
            }
        )
    write_csv(os.path.join(out_dir, "table_test_only_metrics.csv"), out)


def write_spk(spk_rows: List[Dict[str, str]], out_dir: str) -> None:
    if not spk_rows:
        return
    systems = ["noisy", "official", "lambda0", "lambda01", "lambda02"]
    out = []
    for s in systems:
        out.append({"System": SYSTEM_LABELS.get(s, s), "Speaker cosine ↑": mean(spk_rows, s, "speaker_cosine")})
    write_csv(os.path.join(out_dir, "table_spk_similarity.csv"), out)


def write_asr(asr_rows: List[Dict[str, str]], out_dir: str) -> None:
    if not asr_rows:
        return
    systems = ["noisy", "official", "lambda0", "lambda01", "lambda02"]
    out = []
    for s in systems:
        out.append({"System": SYSTEM_LABELS.get(s, s), "CER ↓": mean(asr_rows, s, "cer"), "WER ↓": mean(asr_rows, s, "wer")})
    write_csv(os.path.join(out_dir, "table_pseudo_asr_test.csv"), out)


def write_tradeoff(eval_rows: List[Dict[str, str]], spk_rows: List[Dict[str, str]], asr_rows: List[Dict[str, str]], out_dir: str) -> None:
    mapping = [("0", "lambda0"), ("0.1", "lambda01"), ("0.2", "lambda02")]
    out = []
    for lam, s in mapping:
        out.append(
            {
                "lambda_spk": lam,
                "SI-SDR ↑": mean(eval_rows, s, "sisdr"),
                "PESQ ↑": mean(eval_rows, s, "pesq"),
                "STOI ↑": mean(eval_rows, s, "stoi"),
                "CER ↓": mean(asr_rows, s, "cer") if asr_rows else None,
                "WER ↓": mean(asr_rows, s, "wer") if asr_rows else None,
                "Speaker cosine ↑": mean(spk_rows, s, "speaker_cosine") if spk_rows else None,
            }
        )
    write_csv(os.path.join(out_dir, "table_lambda_tradeoff.csv"), out)


def write_unseen(matched_rows: List[Dict[str, str]], unseen_rows: List[Dict[str, str]], out_dir: str) -> None:
    if not unseen_rows:
        return
    systems = ["official", "lambda0", "lambda01"]
    out = []
    for s in systems:
        out.append(
            {
                "System": SYSTEM_LABELS.get(s, s),
                "Matched Test SI-SDR ↑": mean(matched_rows, s, "sisdr"),
                "Unseen Noise SI-SDR ↑": mean(unseen_rows, s, "sisdr"),
                "Matched PESQ ↑": mean(matched_rows, s, "pesq"),
                "Unseen Noise PESQ ↑": mean(unseen_rows, s, "pesq"),
            }
        )
    write_csv(os.path.join(out_dir, "table_unseen_noise.csv"), out)


def load_optional(path: str) -> List[Dict[str, str]]:
    return read_csv(path) if path and os.path.exists(path) else []


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_test", required=True)
    p.add_argument("--eval_unseen", default="")
    p.add_argument("--spk", default="")
    p.add_argument("--asr", default="")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    ensure_dir(args.out_dir)
    eval_test = read_csv(args.eval_test)
    eval_unseen = load_optional(args.eval_unseen)
    spk = load_optional(args.spk)
    asr = load_optional(args.asr)

    write_test_only(eval_test, args.out_dir)
    write_spk(spk, args.out_dir)
    write_asr(asr, args.out_dir)
    write_tradeoff(eval_test, spk, asr, args.out_dir)
    write_unseen(eval_test, eval_unseen, args.out_dir)
    print(f"Wrote paper tables under: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

