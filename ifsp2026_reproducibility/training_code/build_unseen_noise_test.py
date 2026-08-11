import argparse
import os
import random
import shutil
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

from experiment_utils import ensure_dir, list_wavs, read_wav, write_csv


def rms(x: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float32))) + eps))


def fit_noise(noise: np.ndarray, length: int, rng: random.Random) -> np.ndarray:
    if noise.shape[0] >= length:
        start = rng.randint(0, noise.shape[0] - length) if noise.shape[0] > length else 0
        return noise[start : start + length]
    reps = int(np.ceil(length / max(1, noise.shape[0])))
    return np.tile(noise, reps)[:length]


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float, target_level_dbfs: float) -> Tuple[np.ndarray, np.ndarray]:
    clean_rms = rms(clean)
    noise_rms = rms(noise)
    desired_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (desired_noise_rms / max(noise_rms, 1e-8))
    noisy = clean + scaled_noise

    target_rms = 10.0 ** (target_level_dbfs / 20.0)
    gain = target_rms / max(rms(noisy), 1e-8)
    clean_out = clean * gain
    noise_out = scaled_noise * gain
    noisy_out = noisy * gain

    peak = max(float(np.max(np.abs(noisy_out))), 1e-8)
    if peak > 0.99:
        clean_out *= 0.99 / peak
        noise_out *= 0.99 / peak
        noisy_out *= 0.99 / peak
    return noisy_out.astype(np.float32), noise_out.astype(np.float32)


def collect_noise(noise_root: str) -> List[Dict[str, str]]:
    rows = []
    for dirpath, _, filenames in os.walk(noise_root):
        wavs = [f for f in filenames if f.lower().endswith((".wav", ".flac"))]
        if not wavs:
            continue
        scene = os.path.basename(dirpath)
        for name in wavs:
            rows.append({"path": os.path.join(dirpath, name), "scene": scene})
    if not rows:
        raise FileNotFoundError(f"No wav/flac noise files found under {noise_root}")
    return sorted(rows, key=lambda x: x["path"])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--clean_dir", required=True)
    p.add_argument("--unseen_noise_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_samples", type=int, default=400)
    p.add_argument("--snr_lower", type=float, default=-5.0)
    p.add_argument("--snr_upper", type=float, default=15.0)
    p.add_argument("--target_level_lower", type=float, default=-35.0)
    p.add_argument("--target_level_upper", type=float, default=-15.0)
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    rng = random.Random(args.seed)
    clean_files = list_wavs(args.clean_dir)
    noise_files = collect_noise(args.unseen_noise_dir)
    if not clean_files:
        raise FileNotFoundError(f"No clean wavs found under {args.clean_dir}")

    rng.shuffle(clean_files)
    clean_files = [clean_files[i % len(clean_files)] for i in range(args.num_samples)]

    clean_out = os.path.join(args.out_dir, "clean")
    noisy_out = os.path.join(args.out_dir, "noisy")
    noise_out = os.path.join(args.out_dir, "noise")
    ensure_dir(clean_out)
    ensure_dir(noisy_out)
    ensure_dir(noise_out)

    rows = []
    for idx, clean_path in enumerate(clean_files):
        noise_item = noise_files[idx % len(noise_files)]
        noise_path = noise_item["path"]
        scene = noise_item["scene"]
        snr = rng.uniform(args.snr_lower, args.snr_upper)
        target_level = rng.uniform(args.target_level_lower, args.target_level_upper)

        clean = read_wav(clean_path, args.sr)
        noise = read_wav(noise_path, args.sr)
        noise_seg = fit_noise(noise, len(clean), rng)
        noisy, used_noise = mix_at_snr(clean, noise_seg, snr, target_level)

        utt_id = f"unseen_{idx:05d}"
        clean_name = f"clean_fileid_{utt_id}.wav"
        noisy_name = f"noisy_fileid_{utt_id}_snr{snr:.4f}_tl{target_level:.0f}.wav"
        noise_name = f"noise_fileid_{utt_id}_{scene}.wav"
        clean_dst = os.path.join(clean_out, clean_name)
        noisy_dst = os.path.join(noisy_out, noisy_name)
        noise_dst = os.path.join(noise_out, noise_name)

        sf.write(clean_dst, clean.astype(np.float32), args.sr)
        sf.write(noisy_dst, noisy, args.sr)
        sf.write(noise_dst, used_noise, args.sr)

        rows.append(
            {
                "utt_id": utt_id,
                "clean_path": os.path.relpath(clean_dst, args.out_dir),
                "noisy_path": os.path.relpath(noisy_dst, args.out_dir),
                "noise_path": os.path.relpath(noise_dst, args.out_dir),
                "split": "unseen_noise_test",
                "snr": f"{snr:.6f}",
                "target_level": f"{target_level:.6f}",
                "noise_scene": scene,
                "noise_source": os.path.abspath(noise_path),
                "duration": f"{len(clean) / float(args.sr):.6f}",
                "seen_status": "unseen",
            }
        )

    write_csv(os.path.join(args.out_dir, "metadata.csv"), rows)
    print(f"Wrote {len(rows)} unseen-noise samples to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

