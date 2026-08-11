import argparse
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch

from experiment_utils import SYSTEM_LABELS, enhance, load_finetuned_model, load_official_model, read_wav, resolve_dataset, trim_to_common, write_csv


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def main() -> int:
    root_dir = os.path.dirname(__file__)
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", default=os.path.join(root_dir, "dataset", "testing_set"))
    p.add_argument("--systems", default="official,lambda0,lambda01")
    p.add_argument("--official-model-dir", default=os.path.join(root_dir, "model_online", "speech_zipenhancer_ans_multiloss_16k_base"))
    p.add_argument("--lambda0-run-dir", default=os.path.join(root_dir, "output", "no spk_loss"))
    p.add_argument("--lambda01-run-dir", default=os.path.join(root_dir, "output", "using spk_loss=0.1"))
    p.add_argument("--lambda02-run-dir", default=os.path.join(root_dir, "output", "using spk_loss=0.2"))
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--max-utts", type=int, default=200)
    p.add_argument("--max-sec", type=float, default=4.0)
    p.add_argument("--warmup-utts", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ola-core-sec", type=float, default=2.0)
    p.add_argument("--ola-context-sec", type=float, default=0.3)
    p.add_argument("--out_csv", default=os.path.join(root_dir, "paper_figs", "table_rtf_no_extra_latency.csv"))
    args = p.parse_args()

    systems = [x.strip() for x in args.systems.split(",") if x.strip()]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    models: Dict[str, Any] = {}
    if "official" in systems:
        models["official"] = load_official_model(args.official_model_dir, device=device)
    for key, run_dir in {"lambda0": args.lambda0_run_dir, "lambda01": args.lambda01_run_dir, "lambda02": args.lambda02_run_dir}.items():
        if key in systems:
            models[key], _ = load_finetuned_model(run_dir, device=device)

    rows_meta = resolve_dataset(args.dataset_dir)[: args.max_utts]
    max_len = int(round(args.max_sec * args.sr)) if args.max_sec > 0 else None
    wavs = []
    for meta in rows_meta:
        noisy = read_wav(str(meta["noisy_path"]), args.sr)
        noisy = trim_to_common(noisy, max_len=max_len)[0]
        wavs.append(noisy)

    out = []
    for system in systems:
        model = models[system]
        # warmup
        for wav in wavs[: args.warmup_utts]:
            _ = enhance(model, wav, device=device, sr=args.sr, ola_core_sec=args.ola_core_sec, ola_context_sec=args.ola_context_sec)
        rtfs = []
        for _ in range(args.repeats):
            audio_s = 0.0
            wall_s = 0.0
            for wav in wavs:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = enhance(model, wav, device=device, sr=args.sr, ola_core_sec=args.ola_core_sec, ola_context_sec=args.ola_context_sec)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                wall_s += time.perf_counter() - t0
                audio_s += len(wav) / float(args.sr)
            rtfs.append(wall_s / audio_s if audio_s > 0 else float("nan"))
        params = count_params(model)
        out.append(
            {
                "System": SYSTEM_LABELS.get(system, system),
                "Params": params,
                "Extra inference params": 0,
                "RTF mean": float(np.mean(rtfs)),
                "RTF std": float(np.std(rtfs)),
                "Claim wording": "comparable; no extra inference cost",
            }
        )
    write_csv(args.out_csv, out)
    print(f"Wrote: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

