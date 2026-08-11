import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import soundfile as sf


@dataclass
class FileStats:
    path: str
    sr: int
    frames: int
    dur_sec: float
    rms: float
    peak: float
    clip_ratio: float
    entropy: Optional[float]
    flatness: Optional[float]
    drop_reason: Optional[str] = None


def _iter_leaf_audio_dirs(roots: List[str]) -> Iterable[str]:
    seen = set()
    for root in roots:
        if not root or not os.path.exists(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            has_wav = any(fn.lower().endswith(".wav") for fn in filenames)
            if not has_wav:
                continue
            ap = os.path.abspath(dirpath)
            if ap in seen:
                continue
            seen.add(ap)
            yield ap


def _stream_wav_stats(path: str, clip_thr: float, block_frames: int = 16000) -> Tuple[int, int, float, float, float]:
    with sf.SoundFile(path, mode="r") as f:
        sr = int(f.samplerate)
        frames = int(len(f))
        if frames <= 0 or sr <= 0:
            return sr, frames, 0.0, 0.0, 0.0

        sumsq = 0.0
        n = 0
        peak = 0.0
        clip_n = 0

        while True:
            x = f.read(frames=block_frames, dtype="float32", always_2d=False)
            if x is None or (hasattr(x, "size") and x.size == 0):
                break
            if isinstance(x, np.ndarray) and x.ndim == 2:
                x = np.mean(x, axis=1)
            x = np.asarray(x, dtype=np.float32)
            if x.size == 0:
                continue
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            ax = np.abs(x)
            peak = float(max(peak, float(np.max(ax))))
            clip_n += int(np.sum(ax >= float(clip_thr)))
            sumsq += float(np.sum(x * x))
            n += int(x.size)

        rms = math.sqrt(sumsq / max(1, n) + 1e-12)
        clip_ratio = float(clip_n) / float(max(1, n))
        dur = float(frames) / float(sr)
        return sr, frames, dur, float(rms), float(peak), float(clip_ratio)


def _spectral_entropy_flatness_quick(
    path: str,
    target_sr: int,
    max_seconds: float,
    n_fft: int,
    hop: int,
) -> Tuple[Optional[float], Optional[float]]:
    try:
        with sf.SoundFile(path, mode="r") as f:
            sr = int(f.samplerate)
            if sr <= 0:
                return None, None
            n_read = int(min(len(f), int(max(0.0, max_seconds) * sr)))
            if n_read <= 0:
                return None, None
            x = f.read(frames=n_read, dtype="float32", always_2d=False)
    except Exception:
        return None, None

    if isinstance(x, np.ndarray) and x.ndim == 2:
        x = np.mean(x, axis=1)
    x = np.asarray(x, dtype=np.float32)
    if x.size < n_fft:
        return None, None

    if int(target_sr) > 0 and int(sr) != int(target_sr):
        return None, None

    w = np.hanning(int(n_fft)).astype(np.float32)
    ent_list: List[float] = []
    flat_list: List[float] = []

    for start in range(0, x.size - n_fft + 1, int(hop)):
        frame = x[start : start + n_fft]
        frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)
        spec = np.abs(np.fft.rfft(frame * w)) + 1e-12
        ps = spec / (np.sum(spec) + 1e-12)
        ent = float(-np.sum(ps * np.log2(ps + 1e-12)))
        ent_list.append(ent)

        gm = float(np.exp(np.mean(np.log(spec + 1e-12))))
        am = float(np.mean(spec) + 1e-12)
        flat_list.append(gm / am)

        if len(ent_list) >= 50:
            break

    if not ent_list:
        return None, None
    return float(np.mean(ent_list)), float(np.mean(flat_list))


def _write_keep_txt(dirpath: str, keep_filenames: List[str]) -> None:
    out_path = os.path.join(dirpath, "KEEP.txt")
    keep_filenames = sorted(set(keep_filenames))
    with open(out_path, "w", encoding="utf-8") as f:
        for fn in keep_filenames:
            f.write(fn)
            f.write("\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--roots",
        type=str,
        default="",
        help="Comma-separated roots. Default: noisy_online + noisy_self under ICASSP_2021_DNS_Challenge/datasets",
    )
    p.add_argument("--require-sr", type=int, default=16000)
    p.add_argument("--min-dur", type=float, default=1.0)

    p.add_argument("--min-rms-abs", type=float, default=0.005)
    p.add_argument("--min-rms-rel-median", type=float, default=0.20)

    p.add_argument("--clip-abs-threshold", type=float, default=0.999)
    p.add_argument("--max-clip-ratio", type=float, default=0.001)
    p.add_argument("--peak-abs-max", type=float, default=1.02)

    p.add_argument("--enable-tone-music-filter", action="store_true")
    p.add_argument("--entropy-min", type=float, default=3.0)
    p.add_argument("--flatness-min", type=float, default=0.05)
    p.add_argument("--spectral-max-seconds", type=float, default=5.0)
    p.add_argument("--n-fft", type=int, default=512)
    p.add_argument("--hop", type=int, default=256)

    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    default_roots = [
        os.path.join(os.path.dirname(__file__), "datasets", "noisy_online"),
        os.path.join(os.path.dirname(__file__), "datasets", "noisy_self"),
    ]

    roots = default_roots
    if args.roots:
        roots = [r.strip() for r in str(args.roots).split(",") if r.strip()]

    total_dirs = 0
    total_files = 0
    total_keep = 0

    for d in _iter_leaf_audio_dirs(roots):
        wavs = [fn for fn in os.listdir(d) if fn.lower().endswith(".wav")]
        if not wavs:
            continue

        total_dirs += 1
        stats: List[FileStats] = []

        for fn in wavs:
            fp = os.path.join(d, fn)
            try:
                sr, frames, dur, rms, peak, clip_ratio = _stream_wav_stats(fp, clip_thr=float(args.clip_abs_threshold))
            except Exception:
                s = FileStats(
                    path=fp,
                    sr=0,
                    frames=0,
                    dur_sec=0.0,
                    rms=0.0,
                    peak=0.0,
                    clip_ratio=0.0,
                    entropy=None,
                    flatness=None,
                    drop_reason="io_error",
                )
                stats.append(s)
                continue

            s = FileStats(
                path=fp,
                sr=int(sr),
                frames=int(frames),
                dur_sec=float(dur),
                rms=float(rms),
                peak=float(peak),
                clip_ratio=float(clip_ratio),
                entropy=None,
                flatness=None,
            )

            if int(args.require_sr) > 0 and int(sr) != int(args.require_sr):
                s.drop_reason = "sr_mismatch"
            elif float(dur) < float(args.min_dur):
                s.drop_reason = "too_short"
            elif (float(peak) > float(args.peak_abs_max)) or (float(clip_ratio) > float(args.max_clip_ratio)):
                s.drop_reason = "clipping"

            stats.append(s)

        rms_valid = [s.rms for s in stats if s.drop_reason is None and np.isfinite(s.rms)]
        median_rms = float(np.median(np.asarray(rms_valid, dtype=np.float32))) if rms_valid else 0.0
        min_rms_eff = max(float(args.min_rms_abs), float(median_rms) * float(args.min_rms_rel_median))

        drop_counts: Dict[str, int] = {}
        keep_names: List[str] = []

        for s in stats:
            total_files += 1

            if s.drop_reason is None:
                if (not np.isfinite(s.rms)) or (s.rms < float(min_rms_eff)):
                    s.drop_reason = "silence"

            if s.drop_reason is None and args.enable_tone_music_filter:
                ent, flat = _spectral_entropy_flatness_quick(
                    s.path,
                    target_sr=int(args.require_sr),
                    max_seconds=float(args.spectral_max_seconds),
                    n_fft=int(args.n_fft),
                    hop=int(args.hop),
                )
                s.entropy = ent
                s.flatness = flat
                if (ent is not None) and (flat is not None):
                    if float(ent) < float(args.entropy_min) and float(flat) < float(args.flatness_min):
                        s.drop_reason = "tone_music_like"

            if s.drop_reason is None:
                keep_names.append(os.path.basename(s.path))
                total_keep += 1
            else:
                drop_counts[s.drop_reason] = int(drop_counts.get(s.drop_reason, 0) + 1)

        if not args.dry_run:
            _write_keep_txt(d, keep_names)

        kept = int(len(keep_names))
        total = int(len(stats))
        dropped = total - kept

        top_reasons = sorted(drop_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        reason_str = ", ".join([f"{k}={v}" for k, v in top_reasons]) if top_reasons else ""

        rel_hint = d
        print(
            f"DIR {rel_hint} total={total} kept={kept} dropped={dropped} median_rms={median_rms:.6f} min_rms_eff={min_rms_eff:.6f} {reason_str}"
        )

    print(f"Done. leaf_dirs={total_dirs} wavs={total_files} kept={total_keep}")


if __name__ == "__main__":
    main()
