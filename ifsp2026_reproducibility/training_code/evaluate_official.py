import argparse
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm

from experiment_utils import (
    SYSTEM_LABELS,
    compute_metrics,
    enhance,
    load_finetuned_model,
    load_official_model,
    read_wav,
    resolve_dataset,
    save_json,
    summarize_long_metrics,
    trim_to_common,
    write_csv,
)


def _parse_systems(text: str) -> List[str]:
    systems = [x.strip() for x in str(text).split(",") if x.strip()]
    allowed = {
        "noisy",
        "official",
        "lambda0",
        "lambda01",
        "lambda02",
        "random_ft",
        "continue_ft",
        "failure_aware_ft",
        "bottom10",
        "bottom20",
        "bottom30",
    }
    bad = [x for x in systems if x not in allowed]
    if bad:
        raise ValueError(f"Unknown systems: {bad}; allowed={sorted(allowed)}")
    return systems


def _default_run_dirs(root_dir: str) -> Dict[str, str]:
    return {
        "lambda0": os.path.join(root_dir, "output", "no spk_loss"),
        "lambda01": os.path.join(root_dir, "output", "using spk_loss=0.1"),
        "lambda02": os.path.join(root_dir, "output", "using spk_loss=0.2"),
        "random_ft": os.path.join(root_dir, "output", "no spk_loss"),
        "continue_ft": os.path.join(root_dir, "output", "continue_ft_uniform"),
        "failure_aware_ft": os.path.join(root_dir, "output", "failure_aware_ft"),
        "bottom10": os.path.join(root_dir, "output", "failure_aware_bottom10_sisdr"),
        "bottom20": os.path.join(root_dir, "output", "failure_aware_bottom20_sisdr"),
        "bottom30": os.path.join(root_dir, "output", "failure_aware_bottom30_sisdr"),
    }


def _load_models(args, systems: List[str], device: torch.device) -> Dict[str, Any]:
    root_dir = os.path.dirname(__file__)
    models: Dict[str, Any] = {}
    infos: Dict[str, Any] = {}

    if "official" in systems:
        models["official"] = load_official_model(args.official_model_dir, device=device)
        infos["official"] = {"model_dir": args.official_model_dir}

    defaults = _default_run_dirs(root_dir)
    run_dirs = {
        "lambda0": args.lambda0_run_dir or defaults["lambda0"],
        "lambda01": args.lambda01_run_dir or defaults["lambda01"],
        "lambda02": args.lambda02_run_dir or defaults["lambda02"],
        "random_ft": args.random_ft_run_dir or defaults["random_ft"],
        "continue_ft": args.continue_ft_run_dir or defaults["continue_ft"],
        "failure_aware_ft": args.failure_aware_run_dir or defaults["failure_aware_ft"],
        "bottom10": args.bottom10_run_dir or defaults["bottom10"],
        "bottom20": args.bottom20_run_dir or defaults["bottom20"],
        "bottom30": args.bottom30_run_dir or defaults["bottom30"],
    }
    ckpts = {
        "lambda0": args.lambda0_ckpt,
        "lambda01": args.lambda01_ckpt,
        "lambda02": args.lambda02_ckpt,
        "random_ft": args.random_ft_ckpt,
        "continue_ft": args.continue_ft_ckpt,
        "failure_aware_ft": args.failure_aware_ckpt,
        "bottom10": args.bottom10_ckpt,
        "bottom20": args.bottom20_ckpt,
        "bottom30": args.bottom30_ckpt,
    }
    for key in ["lambda0", "lambda01", "lambda02", "random_ft", "continue_ft", "failure_aware_ft", "bottom10", "bottom20", "bottom30"]:
        if key not in systems:
            continue
        model, info = load_finetuned_model(
            run_dir=run_dirs[key],
            device=device,
            ckpt=ckpts[key],
            model_backbone=args.model_backbone,
            zipenhancer_like_config=args.zipenhancer_like_config,
            official_ckpt=args.official_ckpt,
        )
        models[key] = model
        infos[key] = {"run_dir": run_dirs[key], **info}

    models["_info"] = infos
    return models


@torch.no_grad()
def evaluate(args) -> Dict[str, Any]:
    systems = _parse_systems(args.systems)
    if args.split in {"both"}:
        raise ValueError("Use one split at a time.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    rows_meta = resolve_dataset(args.dataset_dir)
    if args.max_utts > 0:
        rows_meta = rows_meta[: args.max_utts]

    models = _load_models(args, systems, device)
    max_len = int(round(args.max_sec * args.sr)) if args.max_sec > 0 else None

    per_rows: List[Dict[str, Any]] = []
    pbar = tqdm(rows_meta, desc=f"eval_{args.split}", leave=True)
    for meta in pbar:
        utt_id = str(meta.get("utt_id", ""))
        clean = read_wav(str(meta["clean_path"]), args.sr)
        noisy = read_wav(str(meta["noisy_path"]), args.sr)
        clean, noisy = trim_to_common(clean, noisy, max_len=max_len)

        for system in systems:
            if system == "noisy":
                est = noisy
            else:
                est = enhance(
                    models[system],
                    noisy,
                    device=device,
                    sr=args.sr,
                    use_ola=args.use_ola,
                    ola_core_sec=args.ola_core_sec,
                    ola_context_sec=args.ola_context_sec,
                    use_model_phase=args.use_model_phase,
                )
                clean_eval, est = trim_to_common(clean, est)
            if system == "noisy":
                clean_eval = clean

            m = compute_metrics(clean_eval, est, args.sr, compute_stoi=args.eval_stoi, compute_pesq=args.eval_pesq)
            per_rows.append(
                {
                    "split": args.split,
                    "utt_id": utt_id,
                    "system": system,
                    "system_label": SYSTEM_LABELS.get(system, system),
                    "sisdr": m.get("sisdr"),
                    "stoi": m.get("stoi"),
                    "pesq": m.get("pesq"),
                    "snr": meta.get("snr", ""),
                    "target_level": meta.get("target_level", ""),
                    "noise_scene": meta.get("noise_scene", ""),
                    "noise_source": meta.get("noise_source", ""),
                    "group": meta.get("group", ""),
                    "seen_status": meta.get("seen_status", ""),
                    "clean_path": meta.get("clean_path", ""),
                    "noisy_path": meta.get("noisy_path", ""),
                    "noise_path": meta.get("noise_path", ""),
                }
            )
        if len(per_rows) % max(1, len(systems) * 25) == 0:
            pbar.set_postfix({"utt": utt_id})

    summary = summarize_long_metrics(per_rows)
    payload = {
        "meta": {
            "split": args.split,
            "dataset_dir": os.path.abspath(args.dataset_dir),
            "systems": systems,
            "sr": args.sr,
            "max_sec": args.max_sec,
            "use_ola": args.use_ola,
            "ola_core_sec": args.ola_core_sec,
            "ola_context_sec": args.ola_context_sec,
            "device": str(device),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_info": models.get("_info", {}),
        },
        "summary": summary,
    }

    if args.out_json:
        save_json(args.out_json, payload)
    if args.out_csv:
        write_csv(args.out_csv, per_rows)
    if args.save_per_utterance and args.per_utterance_csv:
        write_csv(args.per_utterance_csv, per_rows)
    return payload


def main() -> int:
    root_dir = os.path.dirname(__file__)
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=["train", "training", "validation", "val", "test", "unseen_noise_test"])
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--systems", default="noisy,official,lambda0,lambda01,lambda02")
    p.add_argument("--official-model-dir", default=os.path.join(root_dir, "model_online", "speech_zipenhancer_ans_multiloss_16k_base"))
    p.add_argument("--lambda0-run-dir", default="")
    p.add_argument("--lambda01-run-dir", default="")
    p.add_argument("--lambda02-run-dir", default="")
    p.add_argument("--random-ft-run-dir", default="")
    p.add_argument("--continue-ft-run-dir", default="")
    p.add_argument("--failure-aware-run-dir", default="")
    p.add_argument("--bottom10-run-dir", default="")
    p.add_argument("--bottom20-run-dir", default="")
    p.add_argument("--bottom30-run-dir", default="")
    p.add_argument("--lambda0-ckpt", default="")
    p.add_argument("--lambda01-ckpt", default="")
    p.add_argument("--lambda02-ckpt", default="")
    p.add_argument("--random-ft-ckpt", default="")
    p.add_argument("--continue-ft-ckpt", default="")
    p.add_argument("--failure-aware-ckpt", default="")
    p.add_argument("--bottom10-ckpt", default="")
    p.add_argument("--bottom20-ckpt", default="")
    p.add_argument("--bottom30-ckpt", default="")
    p.add_argument("--model-backbone", default="official_zipenhancer")
    p.add_argument("--zipenhancer-like-config", default="")
    p.add_argument("--official-ckpt", default="")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--max-utts", type=int, default=0)
    p.add_argument("--max-sec", type=float, default=4.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-use-ola", dest="use_ola", action="store_false")
    p.add_argument("--ola-core-sec", type=float, default=2.0)
    p.add_argument("--ola-context-sec", type=float, default=0.3)
    p.add_argument("--use-model-phase", dest="use_model_phase", action="store_true")
    p.add_argument("--no-use-model-phase", dest="use_model_phase", action="store_false")
    p.add_argument("--no-eval-stoi", dest="eval_stoi", action="store_false")
    p.add_argument("--no-eval-pesq", dest="eval_pesq", action="store_false")
    p.add_argument("--save_per_utterance", action="store_true")
    p.add_argument("--out_json", default=os.path.join(root_dir, "output", "eval_test_only.json"))
    p.add_argument("--out_csv", default=os.path.join(root_dir, "output", "eval_test_only.csv"))
    p.add_argument("--per_utterance_csv", default="")
    p.set_defaults(use_ola=True, eval_stoi=True, eval_pesq=True, use_model_phase=True)
    args = p.parse_args()
    if not args.per_utterance_csv:
        args.per_utterance_csv = args.out_csv

    payload = evaluate(args)
    for system, stats in payload["summary"].items():
        print(
            f"{SYSTEM_LABELS.get(system, system)}: "
            f"SI-SDR={stats['sisdr']['mean']}, STOI={stats['stoi']['mean']}, PESQ={stats['pesq']['mean']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
