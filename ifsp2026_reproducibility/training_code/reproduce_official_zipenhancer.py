import argparse
import json
import os
from types import SimpleNamespace
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch


def _audio_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    x = np.nan_to_num(x)
    try:
        from modelscope.utils.audio.audio_utils import audio_norm  # type: ignore

        x = audio_norm(x).astype(np.float32, copy=False)
    except Exception:
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > 0:
            x = x / peak
    x = np.clip(x, -1.0, 1.0)
    return x


def _looks_like_state_dict(d) -> bool:
    if not isinstance(d, dict) or not d:
        return False
    if not all(isinstance(k, str) for k in d.keys()):
        return False
    return any(hasattr(v, "shape") for v in d.values())


def _find_state_dict(obj):
    if _looks_like_state_dict(obj):
        return obj
    if isinstance(obj, dict):
        for key in [
            "state_dict",
            "model",
            "model_state_dict",
            "net",
            "network",
            "module",
            "generator",
            "weights",
        ]:
            v = obj.get(key, None)
            if _looks_like_state_dict(v):
                return v
        for v in obj.values():
            found = _find_state_dict(v)
            if found is not None:
                return found
    return None


def _load_model(model_dir: str, device: torch.device):
    cfg_path = os.path.join(model_dir, "configuration.json")
    ckpt_path = os.path.join(model_dir, "pytorch_model.bin")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"configuration.json not found: {cfg_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"pytorch_model.bin not found: {ckpt_path}")

    conf = json.load(open(cfg_path, "r", encoding="utf-8"))
    h = SimpleNamespace(**conf.get("model", {}))
    if hasattr(h, "former_conf") and not isinstance(h.former_conf, dict):
        raise TypeError("Expected former_conf to be a dict")

    from modelscope.models.audio.ans.zipenhancer import ZipEnhancer

    model = ZipEnhancer(h).to(device)

    obj = torch.load(ckpt_path, map_location="cpu")
    state_dict = _find_state_dict(obj)
    if state_dict is None:
        raise TypeError(f"Unrecognized checkpoint structure: {type(obj)}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={len(missing)} unexpected={len(unexpected)}")

    model.eval()
    return model


def _infer_one(
    model,
    wav: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    # Follow the official ONNX example logic in README:
    # 1) audio_norm
    # 2) norm_factor = sqrt(T / sum(x^2))
    # 3) noisy_audio = x * norm_factor
    # 4) mag_pha_stft(noisy_audio, compress_factor=0.3)
    # 5) model(noisy_amp, noisy_pha) -> amp_g, pha_g
    # 6) mag_pha_istft(amp_g, pha_g, compress_factor=0.3)
    # 7) wav = wav / norm_factor
    from modelscope.models.audio.ans.zipenhancer import mag_pha_istft, mag_pha_stft

    wav = _audio_norm(wav)
    noisy_wav = torch.from_numpy(wav.reshape(1, -1)).to(device)

    denom = torch.sum(noisy_wav**2.0)
    denom = torch.clamp(denom, min=1e-12)
    norm_factor = torch.sqrt(noisy_wav.shape[1] / denom)
    noisy_audio = noisy_wav * norm_factor

    noisy_amp, noisy_pha, _ = mag_pha_stft(
        noisy_audio,
        400,
        100,
        400,
        compress_factor=0.3,
        center=True,
    )

    with torch.no_grad():
        out = model(noisy_amp, noisy_pha)

    if not isinstance(out, (tuple, list)) or len(out) < 2:
        raise RuntimeError(f"Unexpected model output type={type(out)}")

    amp_g, pha_g = out[0], out[1]

    enh_wav = mag_pha_istft(
        amp_g,
        pha_g,
        400,
        100,
        400,
        compress_factor=0.3,
        center=True,
    )

    enh_wav = enh_wav / norm_factor
    enh = enh_wav[0].detach().cpu().numpy().astype(np.float32, copy=False)
    enh = np.nan_to_num(enh)
    enh = np.clip(enh, -1.0, 1.0)
    return enh


def _collect_inputs(model_dir: str, input_wav: Optional[str]) -> List[Tuple[str, str]]:
    if input_wav:
        if not os.path.exists(input_wav):
            raise FileNotFoundError(f"input wav not found: {input_wav}")
        return [(os.path.splitext(os.path.basename(input_wav))[0], input_wav)]

    ex_dir = os.path.join(model_dir, "examples")
    if not os.path.isdir(ex_dir):
        raise FileNotFoundError(f"examples dir not found: {ex_dir}")

    wavs = [
        os.path.join(ex_dir, f)
        for f in sorted(os.listdir(ex_dir))
        if f.lower().endswith(".wav")
    ]
    if not wavs:
        raise FileNotFoundError(f"No wavs found under: {ex_dir}")

    out = []
    for p in wavs:
        out.append((os.path.splitext(os.path.basename(p))[0], p))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__),
            "model_online",
            "speech_zipenhancer_ans_multiloss_16k_base",
        ),
    )
    parser.add_argument("--input-wav", type=str, default=None, help="Optional single wav to enhance")
    parser.add_argument("--output-dir", type=str, default=os.path.join(os.path.dirname(__file__), "output", "official_reproduce"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or (not torch.cuda.is_available()) else "cuda")
    os.makedirs(args.output_dir, exist_ok=True)

    model = _load_model(args.model_dir, device=device)

    inputs = _collect_inputs(args.model_dir, args.input_wav)
    for name, wav_path in inputs:
        wav, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if sr != 16000:
            raise ValueError(f"Expected 16kHz wav, got sr={sr} for {wav_path}")

        enh = _infer_one(model, wav, device=device)

        out_path = os.path.join(args.output_dir, f"{name}_enhanced.wav")
        sf.write(out_path, (enh * 32768.0).astype(np.int16), 16000)
        print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
