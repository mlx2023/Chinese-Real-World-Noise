import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from datetime import datetime
from math import floor
from typing import Dict, List, Optional, Tuple


_FILEID_RE = re.compile(r"fileid_(\d+)", flags=re.IGNORECASE)
_SNR_RE = re.compile(r"_snr(-?\d+(?:\.\d+)?)", flags=re.IGNORECASE)


def _extract_fileid(name: str) -> str:
    m = _FILEID_RE.search(name)
    if not m:
        raise ValueError(f"Cannot extract fileid from filename: {name}")
    return m.group(1)


def _extract_snr_from_noisy_filename(name: str) -> Optional[float]:
    m = _SNR_RE.search(name)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _index_dir_by_fileid(dir_path: str) -> Dict[str, str]:
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"Dir not found: {dir_path}")
    out: Dict[str, str] = {}
    for fn in sorted(os.listdir(dir_path)):
        if not fn.lower().endswith(".wav"):
            continue
        fid = _extract_fileid(fn)
        if fid in out:
            raise ValueError(f"Duplicate fileid={fid} in {dir_path}: {out[fid]} vs {fn}")
        out[fid] = fn
    return out


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _move_one(src: str, dst: str, dry_run: bool):
    _ensure_dir(os.path.dirname(dst))
    if os.path.exists(dst):
        raise FileExistsError(f"Destination already exists: {dst}")
    if dry_run:
        return
    shutil.move(src, dst)


def _collect_pairs(train_root: str) -> Tuple[Dict[str, str], Dict[str, str], Optional[Dict[str, str]]]:
    clean_dir = os.path.join(train_root, "clean")
    noisy_dir = os.path.join(train_root, "noisy")
    noise_dir = os.path.join(train_root, "noise")

    clean_map = _index_dir_by_fileid(clean_dir)
    noisy_map = _index_dir_by_fileid(noisy_dir)

    clean_ids = set(clean_map.keys())
    noisy_ids = set(noisy_map.keys())
    if clean_ids != noisy_ids:
        only_clean = sorted(list(clean_ids - noisy_ids))
        only_noisy = sorted(list(noisy_ids - clean_ids))
        raise ValueError(
            "Training set clean/noisy mismatch. "
            f"only_in_clean={len(only_clean)} only_in_noisy={len(only_noisy)}"
        )

    noise_map: Optional[Dict[str, str]] = None
    if os.path.isdir(noise_dir):
        noise_map = _index_dir_by_fileid(noise_dir)
        noise_ids = set(noise_map.keys())
        if noise_ids != clean_ids:
            missing = sorted(list(clean_ids - noise_ids))
            extra = sorted(list(noise_ids - clean_ids))
            raise ValueError(
                "Training set has noise/ but fileids mismatch with clean/noisy. "
                f"missing_in_noise={len(missing)} extra_in_noise={len(extra)}"
            )

    return clean_map, noisy_map, noise_map


def _check_empty_wav_dir(dir_path: str, allow_nonempty: bool):
    _ensure_dir(dir_path)
    if allow_nonempty:
        return
    existing = [f for f in os.listdir(dir_path) if f.lower().endswith(".wav")]
    if existing:
        raise RuntimeError(f"Refuse to write into non-empty dir: {dir_path} (wav_count={len(existing)})")


def _stratified_split_by_snr(
    ids: List[str],
    snr_map: Dict[str, Optional[float]],
    n_test: int,
    n_val: int,
    seed: int,
    n_bins: int = 20,
) -> Tuple[List[str], List[str], List[str]]:
    if n_test < 0 or n_val < 0:
        raise ValueError("n_test and n_val must be >= 0")
    if n_test + n_val > len(ids):
        raise ValueError(f"requested test+val={n_test+n_val} exceeds available={len(ids)}")

    rng = random.Random(int(seed))

    with_snr: List[Tuple[str, float]] = []
    no_snr: List[str] = []
    for fid in ids:
        v = snr_map.get(fid)
        if v is None:
            no_snr.append(fid)
        else:
            with_snr.append((fid, float(v)))

    with_snr.sort(key=lambda x: x[1])

    bins: List[List[str]] = [[] for _ in range(max(1, int(n_bins)))]
    if with_snr:
        n = len(with_snr)
        for i, (fid, _snr) in enumerate(with_snr):
            b = int(i * len(bins) / n)
            if b >= len(bins):
                b = len(bins) - 1
            bins[b].append(fid)

    if no_snr:
        bins.append(list(no_snr))

    total = sum(len(b) for b in bins)
    if total != len(ids):
        raise RuntimeError("internal error: stratified bins size mismatch")

    bin_sizes = [len(b) for b in bins]
    ideal_test = [s * (float(n_test) / float(total)) for s in bin_sizes]
    ideal_val = [s * (float(n_val) / float(total)) for s in bin_sizes]

    base_test = [int(floor(x)) for x in ideal_test]
    base_val = [int(floor(x)) for x in ideal_val]

    for i, s in enumerate(bin_sizes):
        if base_test[i] + base_val[i] > s:
            base_val[i] = max(0, s - base_test[i])

    rem_test = int(n_test - sum(base_test))
    rem_val = int(n_val - sum(base_val))

    frac_test = [(ideal_test[i] - base_test[i], i) for i in range(len(bins))]
    frac_val = [(ideal_val[i] - base_val[i], i) for i in range(len(bins))]

    frac_test.sort(key=lambda x: x[0], reverse=True)
    frac_val.sort(key=lambda x: x[0], reverse=True)

    for _frac, i in frac_test:
        if rem_test <= 0:
            break
        if base_test[i] + base_val[i] < bin_sizes[i]:
            base_test[i] += 1
            rem_test -= 1

    for _frac, i in frac_val:
        if rem_val <= 0:
            break
        if base_test[i] + base_val[i] < bin_sizes[i]:
            base_val[i] += 1
            rem_val -= 1

    test_ids: List[str] = []
    val_ids: List[str] = []
    train_ids: List[str] = []

    for i, b in enumerate(bins):
        rng.shuffle(b)
        kt = int(base_test[i])
        kv = int(base_val[i])
        if kt + kv > len(b):
            kv = max(0, len(b) - kt)
        test_ids.extend(b[:kt])
        val_ids.extend(b[kt:kt + kv])
        train_ids.extend(b[kt + kv:])

    if len(test_ids) != int(n_test) or len(val_ids) != int(n_val):
        remaining = list(train_ids)
        rng.shuffle(remaining)
        train_ids = []

        if len(test_ids) > int(n_test):
            extra = test_ids[int(n_test):]
            test_ids = test_ids[: int(n_test)]
            remaining.extend(extra)
        if len(val_ids) > int(n_val):
            extra = val_ids[int(n_val):]
            val_ids = val_ids[: int(n_val)]
            remaining.extend(extra)

        need_test = int(n_test) - len(test_ids)
        need_val = int(n_val) - len(val_ids)

        if need_test > 0:
            test_ids.extend(remaining[:need_test])
            remaining = remaining[need_test:]
        if need_val > 0:
            val_ids.extend(remaining[:need_val])
            remaining = remaining[need_val:]
        train_ids = remaining

    rng.shuffle(test_ids)
    rng.shuffle(val_ids)
    rng.shuffle(train_ids)
    return train_ids, test_ids, val_ids


def _snr_stats(name: str, fids: List[str], snr_map: Dict[str, Optional[float]]):
    vals = [float(snr_map[f]) for f in fids if snr_map.get(f) is not None]
    missing = sum(1 for f in fids if snr_map.get(f) is None)
    if not vals:
        print(f"{name}: count={len(fids)} snr_mean=NA snr_std=NA missing_snr={missing}")
        return
    mean = sum(vals) / float(len(vals))
    var = sum((v - mean) ** 2 for v in vals) / float(max(1, len(vals) - 1))
    std = var ** 0.5
    print(f"{name}: count={len(fids)} snr_mean={mean:.4f} snr_std={std:.4f} missing_snr={missing}")


def _run_verify(script_path: str):
    p = subprocess.run([sys.executable, script_path], cwd=os.path.dirname(script_path))
    if p.returncode != 0:
        raise RuntimeError(f"verify failed: {script_path} (exit={p.returncode})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-root",
        default=r"d:\DNS\DNS_Dataset\training model\dataset\training_set",
    )
    parser.add_argument(
        "--test-root",
        default=r"d:\DNS\DNS_Dataset\training model\dataset\testing_set",
    )
    parser.add_argument(
        "--val-root",
        default=r"d:\DNS\DNS_Dataset\training model\dataset\validation_set",
    )
    parser.add_argument("--num-test", type=int, default=1800)
    parser.add_argument("--num-val", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--snr-bins", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-nonempty", action="store_true")
    args = parser.parse_args()

    seed = int(args.seed) if args.seed is not None else int(datetime.now().timestamp())

    train_root = os.path.abspath(args.train_root)
    test_root = os.path.abspath(args.test_root)
    val_root = os.path.abspath(args.val_root)

    train_clean_dir = os.path.join(train_root, "clean")
    train_noisy_dir = os.path.join(train_root, "noisy")
    train_noise_dir = os.path.join(train_root, "noise")

    test_clean_dir = os.path.join(test_root, "clean")
    test_noisy_dir = os.path.join(test_root, "noisy")
    test_noise_dir = os.path.join(test_root, "noise")

    val_clean_dir = os.path.join(val_root, "clean")
    val_noisy_dir = os.path.join(val_root, "noisy")
    val_noise_dir = os.path.join(val_root, "noise")

    _check_empty_wav_dir(test_clean_dir, allow_nonempty=bool(args.allow_nonempty))
    _check_empty_wav_dir(test_noisy_dir, allow_nonempty=bool(args.allow_nonempty))
    _check_empty_wav_dir(val_clean_dir, allow_nonempty=bool(args.allow_nonempty))
    _check_empty_wav_dir(val_noisy_dir, allow_nonempty=bool(args.allow_nonempty))

    clean_map, noisy_map, noise_map = _collect_pairs(train_root)
    ids = sorted(clean_map.keys(), key=lambda x: int(x))

    snr_map: Dict[str, Optional[float]] = {}
    for fid in ids:
        snr_map[fid] = _extract_snr_from_noisy_filename(noisy_map[fid])

    train_ids, test_ids, val_ids = _stratified_split_by_snr(
        ids=ids,
        snr_map=snr_map,
        n_test=int(args.num_test),
        n_val=int(args.num_val),
        seed=int(seed),
        n_bins=int(args.snr_bins),
    )

    _snr_stats("TRAIN(after)", train_ids, snr_map)
    _snr_stats("TEST", test_ids, snr_map)
    _snr_stats("VAL", val_ids, snr_map)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = {
        "train_root": train_root,
        "test_root": test_root,
        "val_root": val_root,
        "num_test": int(args.num_test),
        "num_val": int(args.num_val),
        "seed": int(seed),
        "snr_bins": int(args.snr_bins),
        "dry_run": bool(args.dry_run),
        "timestamp": stamp,
        "has_noise_dir": bool(noise_map is not None),
        "test_fileids": sorted(test_ids, key=lambda x: int(x)),
        "val_fileids": sorted(val_ids, key=lambda x: int(x)),
    }

    if noise_map is not None:
        _check_empty_wav_dir(test_noise_dir, allow_nonempty=bool(args.allow_nonempty))
        _check_empty_wav_dir(val_noise_dir, allow_nonempty=bool(args.allow_nonempty))

    for fid in test_ids:
        c_fn = clean_map[fid]
        n_fn = noisy_map[fid]
        _move_one(os.path.join(train_clean_dir, c_fn), os.path.join(test_clean_dir, c_fn), dry_run=bool(args.dry_run))
        _move_one(os.path.join(train_noisy_dir, n_fn), os.path.join(test_noisy_dir, n_fn), dry_run=bool(args.dry_run))
        if noise_map is not None:
            z_fn = noise_map[fid]
            _move_one(os.path.join(train_noise_dir, z_fn), os.path.join(test_noise_dir, z_fn), dry_run=bool(args.dry_run))

    for fid in val_ids:
        c_fn = clean_map[fid]
        n_fn = noisy_map[fid]
        _move_one(os.path.join(train_clean_dir, c_fn), os.path.join(val_clean_dir, c_fn), dry_run=bool(args.dry_run))
        _move_one(os.path.join(train_noisy_dir, n_fn), os.path.join(val_noisy_dir, n_fn), dry_run=bool(args.dry_run))
        if noise_map is not None:
            z_fn = noise_map[fid]
            _move_one(os.path.join(train_noise_dir, z_fn), os.path.join(val_noise_dir, z_fn), dry_run=bool(args.dry_run))

    manifest_path = os.path.join(os.path.dirname(__file__), f"split_manifest_{stamp}.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"DONE: seed={seed} dry_run={bool(args.dry_run)}")
    print(f"Manifest: {manifest_path}")

    if not bool(args.dry_run):
        test_verify = os.path.join(os.path.dirname(__file__), "testing_set", "verify_test_set.py")
        train_verify = os.path.join(os.path.dirname(__file__), "training_set", "verify_train_set.py")
        val_verify = os.path.join(os.path.dirname(__file__), "validation_set", "verify_validation_set.py")
        _run_verify(test_verify)
        _run_verify(train_verify)
        _run_verify(val_verify)


if __name__ == "__main__":
    main()
