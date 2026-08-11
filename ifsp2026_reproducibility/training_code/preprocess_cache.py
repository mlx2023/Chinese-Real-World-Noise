import argparse
import os
import tempfile
import traceback

import multiprocessing as mp

import numpy as np
import soundfile as sf
from tqdm import tqdm

from ans_training.dataset import resolve_pairs
from ans_training.metrics import si_sdr_db, try_pesq, try_stoi


def read_audio_mono_16k(path: str, expected_sr: int = 16000) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = np.mean(wav, axis=1)
    if sr != expected_sr:
        raise ValueError(f"Expected {expected_sr}Hz, got {sr} for {path}")
    wav = np.asarray(wav, dtype=np.float32)
    wav = np.clip(wav, -1.0, 1.0)
    return wav


def _load_metrics(metrics_path: str):
    try:
        import json

        with open(metrics_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and isinstance(obj.get("metrics"), dict):
            return dict(obj.get("metrics"))
    except Exception:
        return {}
    return {}


def _atomic_write_json(path: str, obj):
    import json

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def _read_cached_or_wav(npy_path: str, wav_path: str, expected_sr: int = 16000) -> np.ndarray:
    if npy_path and os.path.exists(npy_path):
        wav = np.load(npy_path)
        if wav.ndim != 1:
            raise ValueError(f"Cached wav must be 1-D float32 array: {npy_path}")
        wav = wav.astype(np.float32, copy=False)
        wav = np.clip(wav, -1.0, 1.0)
        return wav
    return read_audio_mono_16k(wav_path, expected_sr=expected_sr)


def _mp_init_worker():
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    except Exception:
        pass


def _process_one(task):
    (
        fileid,
        clean_path,
        noisy_path,
        c_out,
        n_out,
        sr,
        need_wav,
        need_metrics,
        compute_stoi,
        compute_pesq,
    ) = task
    try:
        clean = None
        noisy = None

        if bool(need_wav):
            clean = read_audio_mono_16k(clean_path, expected_sr=sr)
            noisy = read_audio_mono_16k(noisy_path, expected_sr=sr)
            os.makedirs(os.path.dirname(c_out), exist_ok=True)
            os.makedirs(os.path.dirname(n_out), exist_ok=True)
            if not os.path.exists(c_out):
                np.save(c_out, clean.astype(np.float32, copy=False))
            if not os.path.exists(n_out):
                np.save(n_out, noisy.astype(np.float32, copy=False))

        if bool(need_metrics):
            if clean is None or noisy is None:
                clean = _read_cached_or_wav(c_out, clean_path, expected_sr=sr)
                noisy = _read_cached_or_wav(n_out, noisy_path, expected_sr=sr)
            row = {
                "sisdr_noisy": float(si_sdr_db(clean, noisy)),
                "stoi_noisy": None,
                "pesq_noisy": None,
            }
            if bool(compute_stoi):
                row["stoi_noisy"] = try_stoi(clean, noisy, sr)
            if bool(compute_pesq):
                row["pesq_noisy"] = try_pesq(clean, noisy, sr)
            return str(fileid), row, None

        return str(fileid), None, None
    except Exception:
        return str(fileid), None, traceback.format_exc()


def preprocess_dataset(
    root: str,
    cache_dir: str,
    sr: int = 16000,
    compute_noisy_metrics: bool = False,
    compute_stoi: bool = True,
    compute_pesq: bool = True,
):
    clean_dir = os.path.join(root, "clean")
    noisy_dir = os.path.join(root, "noisy")
    pairs = resolve_pairs(clean_dir, noisy_dir)

    out_clean = os.path.join(cache_dir, "clean")
    out_noisy = os.path.join(cache_dir, "noisy")
    os.makedirs(out_clean, exist_ok=True)
    os.makedirs(out_noisy, exist_ok=True)

    metrics = {}
    metrics_path = os.path.join(cache_dir, "noisy_metrics.json")
    if bool(compute_noisy_metrics) and os.path.exists(metrics_path):
        metrics = _load_metrics(metrics_path)

    tasks = []
    for fileid, clean_path, noisy_path in pairs:
        c_out = os.path.join(out_clean, f"fileid_{fileid}.npy")
        n_out = os.path.join(out_noisy, f"fileid_{fileid}.npy")
        need_wav = (not os.path.exists(c_out)) or (not os.path.exists(n_out))
        need_metrics = bool(compute_noisy_metrics) and (str(fileid) not in metrics)
        if (not need_wav) and (not need_metrics):
            continue
        tasks.append(
            (
                str(fileid),
                clean_path,
                noisy_path,
                c_out,
                n_out,
                int(sr),
                bool(need_wav),
                bool(need_metrics),
                bool(compute_stoi),
                bool(compute_pesq),
            )
        )

    if not tasks:
        return

    flush_every = int(os.environ.get("PREPROCESS_FLUSH_EVERY", "200"))
    num_workers = int(os.environ.get("PREPROCESS_NUM_WORKERS", "0"))
    if num_workers <= 0:
        num_workers = int(mp.cpu_count())

    updated = 0
    bad = 0

    def _flush_metrics():
        if not bool(compute_noisy_metrics):
            return
        out_obj = {
            "root": os.path.abspath(root),
            "sr": int(sr),
            "compute_stoi": bool(compute_stoi),
            "compute_pesq": bool(compute_pesq),
            "metrics": metrics,
        }
        _atomic_write_json(metrics_path, out_obj)

    pbar = tqdm(total=len(tasks), desc="preprocess")
    if num_workers <= 1:
        for t in tasks:
            fid, row, err = _process_one(t)
            if err:
                bad += 1
            if row is not None:
                metrics[fid] = row
                updated += 1
                if (updated % flush_every) == 0:
                    _flush_metrics()
            pbar.update(1)
        pbar.close()
        _flush_metrics()
        return

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=int(num_workers), initializer=_mp_init_worker) as pool:
        for fid, row, err in pool.imap_unordered(_process_one, tasks, chunksize=8):
            if err:
                bad += 1
            if row is not None:
                metrics[fid] = row
                updated += 1
                if (updated % flush_every) == 0:
                    _flush_metrics()
            pbar.update(1)
        pbar.close()
    _flush_metrics()


def preprocess_all_splits(dataset_root: str, cache_root: str, sr: int = 16000, compute_noisy_metrics: bool = False, compute_stoi: bool = True, compute_pesq: bool = True, num_workers: int = 0, flush_every: int = 200):
    for split in ["training_set", "validation_set", "testing_set"]:
        root = os.path.join(dataset_root, split)
        cache_dir = os.path.join(cache_root, split)
        os.environ["PREPROCESS_NUM_WORKERS"] = str(int(num_workers))
        os.environ["PREPROCESS_FLUSH_EVERY"] = str(int(flush_every))
        preprocess_dataset(
            root=root,
            cache_dir=cache_dir,
            sr=sr,
            compute_noisy_metrics=compute_noisy_metrics,
            compute_stoi=compute_stoi,
            compute_pesq=compute_pesq,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=None,
        help="Dataset root containing clean/ and noisy/",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Dataset root containing training_set/ validation_set/ testing_set",
    )
    parser.add_argument(
        "--cache-dir",
        required=True,
        help="Output cache dir. Will create clean/ and noisy/ with fileid_XXX.npy",
    )
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--flush-every", type=int, default=200)
    parser.add_argument("--compute-noisy-metrics", action="store_true")
    parser.add_argument("--no-stoi", dest="compute_stoi", action="store_false")
    parser.add_argument("--no-pesq", dest="compute_pesq", action="store_false")
    parser.set_defaults(compute_stoi=True, compute_pesq=True)
    args = parser.parse_args()

    if args.dataset_root:
        preprocess_all_splits(
            dataset_root=str(args.dataset_root),
            cache_root=str(args.cache_dir),
            sr=int(args.sr),
            compute_noisy_metrics=bool(args.compute_noisy_metrics),
            compute_stoi=bool(args.compute_stoi),
            compute_pesq=bool(args.compute_pesq),
            num_workers=int(args.num_workers),
            flush_every=int(args.flush_every),
        )
        return
    if not args.root:
        raise ValueError("Either --root or --dataset-root must be provided")

    os.environ["PREPROCESS_NUM_WORKERS"] = str(int(args.num_workers))
    os.environ["PREPROCESS_FLUSH_EVERY"] = str(int(args.flush_every))
    preprocess_dataset(
        str(args.root),
        str(args.cache_dir),
        sr=int(args.sr),
        compute_noisy_metrics=bool(args.compute_noisy_metrics),
        compute_stoi=bool(args.compute_stoi),
        compute_pesq=bool(args.compute_pesq),
    )


if __name__ == "__main__":
    main()
