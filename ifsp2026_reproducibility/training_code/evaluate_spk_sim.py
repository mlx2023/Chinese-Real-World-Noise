import argparse
import os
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
    summarize,
    trim_to_common,
    write_csv,
)


def cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


class SpeakerEmbedder:
    def __init__(self, backend: str, device: torch.device, source: str, savedir: str, sr: int):
        self.backend = backend
        self.device = device
        self.source = source
        self.savedir = savedir
        self.sr = sr
        self.model = None
        if backend == "ecapa_tdnn":
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except Exception:
                from speechbrain.pretrained import EncoderClassifier
            self.model = EncoderClassifier.from_hparams(
                source=source,
                savedir=savedir,
                run_opts={"device": str(device)},
            )

    def embed(self, wav: np.ndarray) -> np.ndarray:
        wav = np.asarray(wav, dtype=np.float32)
        if self.backend == "ecapa_tdnn":
            with torch.no_grad():
                x = torch.from_numpy(wav).float().unsqueeze(0).to(self.device)
                emb = self.model.encode_batch(x).squeeze().detach().cpu().numpy()
            return emb.astype(np.float32)
        return internal_logmag_embed(wav, sr=self.sr)


def internal_logmag_embed(wav: np.ndarray, sr: int, n_fft: int = 400, hop: int = 100, win: int = 400) -> np.ndarray:
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32))
    denom = torch.sum(x**2).clamp_min(1e-12)
    x = x * torch.sqrt(torch.tensor(float(x.numel())) / denom)
    window = torch.hann_window(win)
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=win, window=window, center=True, return_complex=True)
    logmag = torch.log1p(torch.abs(spec))
    energy = torch.mean(logmag, dim=0)
    mask = energy > torch.quantile(energy, 0.2)
    pooled = torch.mean(logmag[:, mask], dim=1) if torch.any(mask) else torch.mean(logmag, dim=1)
    emb = pooled - torch.mean(pooled)
    emb = emb / (torch.linalg.norm(emb) + 1e-8)
    return emb.numpy().astype(np.float32)


def parse_systems(text: str) -> List[str]:
    systems = [x.strip() for x in str(text).split(",") if x.strip()]
    allowed = {"noisy", "official", "lambda0", "lambda01", "lambda02"}
    bad = [x for x in systems if x not in allowed]
    if bad:
        raise ValueError(f"Unknown systems: {bad}")
    return systems


def default_run_dirs(root_dir: str) -> Dict[str, str]:
    return {
        "lambda0": os.path.join(root_dir, "output", "no spk_loss"),
        "lambda01": os.path.join(root_dir, "output", "using spk_loss=0.1"),
        "lambda02": os.path.join(root_dir, "output", "using spk_loss=0.2"),
    }


def main() -> int:
    root_dir = os.path.dirname(__file__)
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--systems", default="noisy,official,lambda0,lambda01,lambda02")
    p.add_argument("--model", choices=["ecapa_tdnn", "internal_logmag"], default="ecapa_tdnn")
    p.add_argument("--ecapa-source", default="speechbrain/spkrec-ecapa-voxceleb")
    p.add_argument("--ecapa-savedir", default=os.path.join(root_dir, "model_online", "speechbrain_spkrec_ecapa_voxceleb"))
    p.add_argument("--official-model-dir", default=os.path.join(root_dir, "model_online", "speech_zipenhancer_ans_multiloss_16k_base"))
    p.add_argument("--lambda0-run-dir", default="")
    p.add_argument("--lambda01-run-dir", default="")
    p.add_argument("--lambda02-run-dir", default="")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--max-sec", type=float, default=4.0)
    p.add_argument("--max-utts", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ola-core-sec", type=float, default=2.0)
    p.add_argument("--ola-context-sec", type=float, default=0.3)
    p.add_argument("--model-backbone", default="auto")
    p.add_argument("--zipenhancer-like-config", default="")
    p.add_argument("--official-ckpt", default="")
    p.add_argument("--out_json", default=os.path.join(root_dir, "output", "spk_similarity_test.json"))
    p.add_argument("--out_csv", default=os.path.join(root_dir, "output", "spk_similarity_test.csv"))
    args = p.parse_args()

    systems = parse_systems(args.systems)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    embed_backend = args.model
    try:
        embedder = SpeakerEmbedder(embed_backend, device=device, source=args.ecapa_source, savedir=args.ecapa_savedir, sr=args.sr)
    except Exception as e:
        print(f"[WARN] ECAPA initialization failed: {e}")
        print("[WARN] Falling back to internal_logmag. For the paper, rerun with a local ECAPA model.")
        embed_backend = "internal_logmag"
        embedder = SpeakerEmbedder(embed_backend, device=torch.device("cpu"), source="", savedir="", sr=args.sr)

    models: Dict[str, Any] = {}
    if "official" in systems:
        models["official"] = load_official_model(args.official_model_dir, device=device)
    defaults = default_run_dirs(root_dir)
    for key, run_dir in {
        "lambda0": args.lambda0_run_dir or defaults["lambda0"],
        "lambda01": args.lambda01_run_dir or defaults["lambda01"],
        "lambda02": args.lambda02_run_dir or defaults["lambda02"],
    }.items():
        if key in systems:
            models[key], _ = load_finetuned_model(
                run_dir=run_dir,
                device=device,
                model_backbone=args.model_backbone,
                zipenhancer_like_config=args.zipenhancer_like_config,
                official_ckpt=args.official_ckpt,
            )

    rows_meta = resolve_dataset(args.dataset_dir)
    if args.max_utts > 0:
        rows_meta = rows_meta[: args.max_utts]
    max_len = int(round(args.max_sec * args.sr)) if args.max_sec > 0 else None

    per_rows: List[Dict[str, Any]] = []
    for meta in tqdm(rows_meta, desc=f"spk_sim_{args.split}"):
        clean = read_wav(str(meta["clean_path"]), args.sr)
        noisy = read_wav(str(meta["noisy_path"]), args.sr)
        clean, noisy = trim_to_common(clean, noisy, max_len=max_len)
        clean_emb = embedder.embed(clean)

        for system in systems:
            if system == "noisy":
                est = noisy
            else:
                est = enhance(models[system], noisy, device=device, sr=args.sr, ola_core_sec=args.ola_core_sec, ola_context_sec=args.ola_context_sec)
                clean_eval, est = trim_to_common(clean, est)
                clean_emb_use = embedder.embed(clean_eval)
            if system == "noisy":
                clean_emb_use = clean_emb
            sim = cos(clean_emb_use, embedder.embed(est))
            per_rows.append(
                {
                    "split": args.split,
                    "utt_id": meta.get("utt_id", ""),
                    "system": system,
                    "system_label": SYSTEM_LABELS.get(system, system),
                    "speaker_cosine": sim,
                    "embedding_backend": embed_backend,
                    "snr": meta.get("snr", ""),
                    "noise_scene": meta.get("noise_scene", ""),
                }
            )

    summary = {}
    for system in systems:
        vals = [float(r["speaker_cosine"]) for r in per_rows if r["system"] == system]
        summary[system] = {"label": SYSTEM_LABELS.get(system, system), "speaker_cosine": summarize(vals)}

    write_csv(args.out_csv, per_rows)
    save_json(args.out_json, {"meta": vars(args), "embedding_backend": embed_backend, "summary": summary})
    print(f"Wrote: {args.out_csv}")
    print(f"Wrote: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

