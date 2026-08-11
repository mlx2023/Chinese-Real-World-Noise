import argparse
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm

from experiment_utils import (
    SYSTEM_LABELS,
    enhance,
    load_finetuned_model,
    load_official_model,
    read_wav,
    resolve_dataset,
    save_json,
    trim_to_common,
    write_csv,
)


def norm_cer(text: str) -> List[str]:
    return list("".join(str(text or "").strip().lower().split()))


def norm_wer(text: str) -> List[str]:
    t = " ".join(str(text or "").strip().lower().split())
    return t.split() if t else []


def edit_distance(a: List[str], b: List[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


@dataclass
class ErrorAgg:
    n_ref: int = 0
    n_err: int = 0

    def add(self, ref: List[str], hyp: List[str]) -> None:
        self.n_ref += len(ref)
        self.n_err += edit_distance(ref, hyp)

    @property
    def rate(self):
        return None if self.n_ref <= 0 else float(self.n_err) / float(self.n_ref)


class ASR:
    def __init__(self, backend: str, model_name: str, device: str, compute_type: str, language: str):
        self.backend = backend
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.model = None

    def init(self):
        if self.model is not None:
            return
        if self.backend == "faster_whisper":
            from faster_whisper import WhisperModel

            self.model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
        elif self.backend == "openai_whisper":
            import whisper

            self.model = whisper.load_model(self.model_name, device=self.device)
        else:
            raise ValueError(self.backend)

    def transcribe(self, wav: np.ndarray) -> str:
        self.init()
        wav = np.asarray(wav, dtype=np.float32)
        if self.backend == "faster_whisper":
            segs, _ = self.model.transcribe(wav, language=self.language or None, vad_filter=True, beam_size=1)
            return "".join(getattr(s, "text", "") for s in segs).strip()
        result = self.model.transcribe(wav, language=self.language or None, fp16=(self.device != "cpu"))
        return str(result.get("text", "")).strip()


def parse_systems(text: str) -> List[str]:
    systems = [x.strip() for x in str(text).split(",") if x.strip()]
    allowed = {"noisy", "official", "lambda0", "lambda01", "lambda02", "random_ft", "failure_aware_ft"}
    bad = [x for x in systems if x not in allowed]
    if bad:
        raise ValueError(f"Unknown systems: {bad}")
    return systems


def main() -> int:
    root_dir = os.path.dirname(__file__)
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["test"], default="test")
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--num_samples", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--systems", default="noisy,official,lambda0,lambda01")
    p.add_argument("--official-model-dir", default=os.path.join(root_dir, "model_online", "speech_zipenhancer_ans_multiloss_16k_base"))
    p.add_argument("--lambda0-run-dir", default=os.path.join(root_dir, "output", "no spk_loss"))
    p.add_argument("--lambda01-run-dir", default=os.path.join(root_dir, "output", "using spk_loss=0.1"))
    p.add_argument("--lambda02-run-dir", default=os.path.join(root_dir, "output", "using spk_loss=0.2"))
    p.add_argument("--random-ft-run-dir", default=os.path.join(root_dir, "output", "no spk_loss"))
    p.add_argument("--failure-aware-run-dir", default=os.path.join(root_dir, "output", "failure_aware_ft"))
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--max-sec", type=float, default=4.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ola-core-sec", type=float, default=2.0)
    p.add_argument("--ola-context-sec", type=float, default=0.3)
    p.add_argument("--asr-backend", choices=["faster_whisper", "openai_whisper"], default="faster_whisper")
    p.add_argument("--asr-model", default="small")
    p.add_argument("--asr-device", default="cuda")
    p.add_argument("--asr-compute-type", default="float16")
    p.add_argument("--asr-language", default="zh")
    p.add_argument("--model-backbone", default="official_zipenhancer")
    p.add_argument("--zipenhancer-like-config", default="")
    p.add_argument("--official-ckpt", default="")
    p.add_argument("--out_json", default=os.path.join(root_dir, "output", "pseudo_asr_test400.json"))
    p.add_argument("--out_csv", default=os.path.join(root_dir, "output", "pseudo_asr_test400.csv"))
    args = p.parse_args()

    systems = parse_systems(args.systems)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    models: Dict[str, Any] = {}
    if "official" in systems:
        models["official"] = load_official_model(args.official_model_dir, device=device)
    for key, run_dir in {
        "lambda0": args.lambda0_run_dir,
        "lambda01": args.lambda01_run_dir,
        "lambda02": args.lambda02_run_dir,
        "random_ft": args.random_ft_run_dir,
        "failure_aware_ft": args.failure_aware_run_dir,
    }.items():
        if key in systems:
            models[key], _ = load_finetuned_model(
                run_dir=run_dir,
                device=device,
                model_backbone=args.model_backbone,
                zipenhancer_like_config=args.zipenhancer_like_config,
                official_ckpt=args.official_ckpt,
            )

    rows = resolve_dataset(args.dataset_dir)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.num_samples > 0:
        rows = rows[: args.num_samples]

    asr = ASR(args.asr_backend, args.asr_model, args.asr_device, args.asr_compute_type, args.asr_language)
    max_len = int(round(args.max_sec * args.sr)) if args.max_sec > 0 else None

    cer = {s: ErrorAgg() for s in systems}
    wer = {s: ErrorAgg() for s in systems}
    per_rows: List[Dict[str, Any]] = []
    for meta in tqdm(rows, desc="pseudo_asr_test"):
        clean = read_wav(str(meta["clean_path"]), args.sr)
        noisy = read_wav(str(meta["noisy_path"]), args.sr)
        clean, noisy = trim_to_common(clean, noisy, max_len=max_len)
        ref_text = asr.transcribe(clean)
        ref_cer = norm_cer(ref_text)
        ref_wer = norm_wer(ref_text)

        for system in systems:
            if system == "noisy":
                wav = noisy
            else:
                wav = enhance(models[system], noisy, device=device, sr=args.sr, ola_core_sec=args.ola_core_sec, ola_context_sec=args.ola_context_sec)
                _, wav = trim_to_common(clean, wav)
            hyp_text = asr.transcribe(wav)
            hcer = norm_cer(hyp_text)
            hwer = norm_wer(hyp_text)
            cer_err = edit_distance(ref_cer, hcer)
            wer_err = edit_distance(ref_wer, hwer)
            cer[system].add(ref_cer, hcer)
            wer[system].add(ref_wer, hwer)
            per_rows.append(
                {
                    "split": args.split,
                    "utt_id": meta.get("utt_id", ""),
                    "system": system,
                    "system_label": SYSTEM_LABELS.get(system, system),
                    "cer": None if len(ref_cer) == 0 else cer_err / len(ref_cer),
                    "wer": None if len(ref_wer) == 0 else wer_err / len(ref_wer),
                    "snr": meta.get("snr", ""),
                    "noise_scene": meta.get("noise_scene", ""),
                    "group": meta.get("group", ""),
                    "ref_text": ref_text,
                    "hyp_text": hyp_text,
                }
            )

    summary = {
        s: {
            "label": SYSTEM_LABELS.get(s, s),
            "cer": cer[s].rate,
            "wer": wer[s].rate,
            "cer_n_ref": cer[s].n_ref,
            "cer_n_err": cer[s].n_err,
            "wer_n_ref": wer[s].n_ref,
            "wer_n_err": wer[s].n_err,
        }
        for s in systems
    }
    write_csv(args.out_csv, per_rows)
    save_json(args.out_json, {"meta": vars(args), "summary": summary})
    print(f"Wrote: {args.out_csv}")
    print(f"Wrote: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
