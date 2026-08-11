import csv
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

import reproduce_official_zipenhancer as official_repro
from ans_training.metrics import si_sdr_db, try_pesq, try_stoi
from train_ans import (
    ZipEnhancerLike,
    _try_build_official_zipenhancer_from_modelscope,
    enhance_wav_overlap_add,
    load_zipenhancer_like_cfg,
)


SYSTEM_LABELS = {
    "noisy": "Noisy",
    "official": "Official ZipEnhancer",
    "lambda0": "Fine-tune only, lambda_spk=0",
    "lambda01": "Ours, lambda_spk=0.1",
    "lambda02": "Ours, lambda_spk=0.2",
    "random_ft": "Random FT",
    "continue_ft": "Continue FT (uniform)",
    "failure_aware_ft": "Failure-aware FT",
    "bottom10": "Failure-aware bottom 10%",
    "bottom20": "Failure-aware bottom 20%",
    "bottom30": "Failure-aware bottom 30%",
}


def ensure_dir(path: str) -> None:
    os.makedirs(os.path.abspath(path), exist_ok=True)


def save_json(path: str, obj: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return obj


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        ensure_dir(parent)
    if fieldnames is None:
        keys = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        fieldnames = keys
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def extract_fileid(name: str) -> str:
    m = re.search(r"fileid_(\d+)", str(name), flags=re.IGNORECASE)
    if m:
        return m.group(1)
    stem = os.path.splitext(os.path.basename(str(name)))[0]
    return stem


def parse_snr(name: str) -> Optional[float]:
    m = re.search(r"_snr(-?\d+(?:\.\d+)?)", str(name), flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def parse_target_level(name: str) -> Optional[float]:
    m = re.search(r"_tl(-?\d+(?:\.\d+)?)", str(name), flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def snr_bin(snr: Any, scheme: str = "coarse") -> str:
    try:
        x = float(snr)
    except Exception:
        return "unknown_snr"
    if scheme == "fine":
        if -5.0 <= x < 0.0:
            return "snr_-5_0"
        if 0.0 <= x < 5.0:
            return "snr_0_5"
        if 5.0 <= x < 10.0:
            return "snr_5_10"
        if 10.0 <= x <= 15.0:
            return "snr_10_15"
        return "snr_out"
    if -5.0 <= x < 0.0:
        return "low_snr"
    if 0.0 <= x < 10.0:
        return "mid_snr"
    if 10.0 <= x <= 15.0:
        return "high_snr"
    return "snr_out"


def make_group(noise_scene: Any, snr: Any, scheme: str = "coarse") -> str:
    scene = str(noise_scene or "other").strip().lower().replace(" ", "_")
    if not scene or scene in {"testing_set", "validation_set", "training_set", "unknown"}:
        scene = "other"
    return f"{scene}_{snr_bin(snr, scheme=scheme)}"


def list_wavs(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, x)
        for x in os.listdir(folder)
        if x.lower().endswith((".wav", ".flac"))
    )


def _id_map(paths: Iterable[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for path in paths:
        fid = extract_fileid(os.path.basename(path))
        if fid in out:
            raise ValueError(f"Duplicate utt_id={fid}: {out[fid]} vs {path}")
        out[fid] = path
    return out


def infer_scene_from_path(path: str) -> str:
    parts = re.split(r"[\\/]+", str(path))
    lower = [p.lower() for p in parts]
    known = [
        "market",
        "restaurant",
        "hospital",
        "hospital_lobby",
        "rail_station",
        "railway_station",
        "railway_station_new",
        "station",
        "street",
        "street_vendor",
        "mall",
        "shopping_mall",
        "campus",
        "cafeteria",
        "subway_station",
    ]
    for k in known:
        if k in lower:
            return k
    for p in reversed(parts[:-1]):
        if p and p.lower() not in {"noise", "noisy", "clean", "dataset", "datasets"}:
            return p
    return "unknown"


def resolve_metadata_path(value: str, dataset_dir: str) -> str:
    val = str(value or "").strip()
    if not val:
        return ""
    if os.path.isabs(val):
        return os.path.abspath(val)

    dataset_base = os.path.abspath(dataset_dir)
    project_base = os.path.dirname(os.path.dirname(dataset_base))
    candidates = [
        os.path.abspath(os.path.join(dataset_base, val)),
        os.path.abspath(os.path.join(project_base, val)),
        os.path.abspath(val),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def resolve_dataset(dataset_dir: str) -> List[Dict[str, Any]]:
    clean_dir = os.path.join(dataset_dir, "clean")
    noisy_dir = os.path.join(dataset_dir, "noisy")
    noise_dir = os.path.join(dataset_dir, "noise")
    metadata_csv = os.path.join(dataset_dir, "metadata.csv")

    if os.path.exists(metadata_csv):
        rows = read_csv(metadata_csv)
        resolved = []
        base = os.path.abspath(dataset_dir)
        for row in rows:
            item = dict(row)
            for key in ["clean_path", "noisy_path", "noise_path"]:
                item[key] = resolve_metadata_path(item.get(key, ""), dataset_dir)
            item.setdefault("utt_id", extract_fileid(item.get("noisy_path") or item.get("clean_path") or ""))
            if not item.get("snr"):
                item["snr"] = parse_snr(item.get("noisy_path", "")) 
            if not item.get("target_level"):
                item["target_level"] = parse_target_level(item.get("noisy_path", ""))
            if not item.get("noise_scene"):
                item["noise_scene"] = infer_scene_from_path(item.get("noise_path") or item.get("noisy_path") or "")
            item["group"] = make_group(item.get("noise_scene"), item.get("snr"))
            resolved.append(item)
        return resolved

    clean_map = _id_map(list_wavs(clean_dir))
    noisy_map = _id_map(list_wavs(noisy_dir))
    noise_map = _id_map(list_wavs(noise_dir)) if os.path.isdir(noise_dir) else {}
    ids = sorted(set(clean_map.keys()) & set(noisy_map.keys()), key=lambda x: int(x) if x.isdigit() else x)
    rows = []
    split = os.path.basename(os.path.abspath(dataset_dir))
    for fid in ids:
        noisy_path = noisy_map[fid]
        noise_path = noise_map.get(fid, "")
        rows.append(
            {
                "utt_id": fid,
                "clean_path": clean_map[fid],
                "noisy_path": noisy_path,
                "noise_path": noise_path,
                "split": split,
                "snr": parse_snr(noisy_path),
                "target_level": parse_target_level(noisy_path),
                "noise_scene": infer_scene_from_path(noise_path or noisy_path),
                "noise_source": "",
                "duration": "",
                "seen_status": "seen" if "unseen" not in split.lower() else "unseen",
                "group": make_group(infer_scene_from_path(noise_path or noisy_path), parse_snr(noisy_path)),
            }
        )
    return rows


def read_wav(path: str, expected_sr: int) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = np.mean(wav, axis=1)
    if int(sr) != int(expected_sr):
        try:
            from scipy.signal import resample_poly
        except Exception as e:
            raise RuntimeError(f"{path} is {sr} Hz, scipy is required to resample to {expected_sr} Hz") from e
        g = math.gcd(int(sr), int(expected_sr))
        wav = resample_poly(wav, int(expected_sr) // g, int(sr) // g).astype(np.float32)
    return np.nan_to_num(np.asarray(wav, dtype=np.float32))


def trim_to_common(*waves: np.ndarray, max_len: Optional[int] = None) -> List[np.ndarray]:
    n = min(int(x.shape[0]) for x in waves)
    if max_len is not None and max_len > 0:
        n = min(n, int(max_len))
    return [np.asarray(x[:n], dtype=np.float32) for x in waves]


def summarize(values: List[float]) -> Dict[str, Any]:
    arr = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None}
    return {"n": int(arr.size), "mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def summarize_long_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for system in sorted({str(r["system"]) for r in rows}):
        sub = [r for r in rows if str(r["system"]) == system]
        out[system] = {
            "label": SYSTEM_LABELS.get(system, system),
            "num_utts": len(sub),
            "sisdr": summarize([_to_float(r.get("sisdr")) for r in sub]),
            "stoi": summarize([_to_float(r.get("stoi")) for r in sub]),
            "pesq": summarize([_to_float(r.get("pesq")) for r in sub]),
        }
    return out


def _to_float(x: Any) -> Optional[float]:
    if x in [None, ""]:
        return None
    try:
        return float(x)
    except Exception:
        return None


def _looks_like_state_dict(d: Any) -> bool:
    return isinstance(d, dict) and bool(d) and all(isinstance(k, str) for k in d.keys()) and any(hasattr(v, "shape") for v in d.values())


def _find_state_dict(obj: Any):
    if _looks_like_state_dict(obj):
        return obj
    if isinstance(obj, dict):
        for key in ["state_dict", "model", "model_state_dict", "net", "network", "module", "generator", "weights"]:
            v = obj.get(key)
            if _looks_like_state_dict(v):
                return v
        for v in obj.values():
            found = _find_state_dict(v)
            if found is not None:
                return found
    return None


def resolve_ckpt(run_dir: str, ckpt: str = "") -> str:
    if ckpt:
        p = ckpt if os.path.isabs(ckpt) else os.path.join(run_dir, ckpt)
        if os.path.exists(p):
            return p
        p2 = os.path.join(run_dir, "checkpoints", ckpt)
        if os.path.exists(p2):
            return p2
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    for name in ["best.pt", "last.pt"]:
        p = os.path.join(run_dir, "checkpoints", name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No best.pt/last.pt under {os.path.join(run_dir, 'checkpoints')}")


def _guess_backbone(sd: Dict[str, Any]) -> str:
    for key in sd.keys():
        k = str(key)
        for pfx in ["module.", "model."]:
            if k.startswith(pfx):
                k = k[len(pfx):]
        if k.startswith("official_model.") or ".official_model." in k:
            return "official_zipenhancer"
    return "zipenhancer_like"


def load_official_model(model_dir: str, device: torch.device):
    try:
        return official_repro._load_model(model_dir=model_dir, device=device)
    except Exception:
        ckpt = os.path.join(model_dir, "pytorch_model.bin")
        model = _try_build_official_zipenhancer_from_modelscope(ckpt_path=ckpt)
        model.to(device)
        model.eval()
        return model


def load_finetuned_model(
    run_dir: str,
    device: torch.device,
    ckpt: str = "",
    model_backbone: str = "auto",
    zipenhancer_like_config: str = "",
    official_ckpt: str = "",
):
    ckpt_path = resolve_ckpt(run_dir, ckpt)
    obj = torch.load(ckpt_path, map_location=device)
    sd = _find_state_dict(obj)
    if sd is None:
        raise TypeError(f"Unrecognized checkpoint structure: {ckpt_path}")

    run_args: Dict[str, Any] = {}
    args_path = os.path.join(run_dir, "args.json")
    if os.path.exists(args_path):
        try:
            run_args = load_json(args_path)
        except Exception:
            run_args = {}

    backbone = str(model_backbone or run_args.get("model_backbone") or "auto").strip()
    if backbone == "auto":
        backbone = _guess_backbone(sd)

    if backbone == "official_zipenhancer":
        official_ckpt = str(official_ckpt or run_args.get("pretrained_ckpt") or "").strip()
        if not official_ckpt:
            official_ckpt = os.path.join(os.path.dirname(__file__), "model_online", "speech_zipenhancer_ans_multiloss_16k_base", "pytorch_model.bin")
        model = _try_build_official_zipenhancer_from_modelscope(ckpt_path=official_ckpt)
        model.to(device)
    else:
        cfg_path = str(zipenhancer_like_config or run_args.get("zipenhancer_like_config") or "").strip()
        if not cfg_path:
            cfg_path = os.path.join(os.path.dirname(__file__), "zipenhancer_like_config.json")
        model = ZipEnhancerLike(load_zipenhancer_like_cfg(cfg_path)).to(device)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if len(missing) > 0 or len(unexpected) > 0:
        raise RuntimeError(
            f"Checkpoint/model mismatch when loading {ckpt_path}: "
            f"backbone={backbone}, missing={len(missing)}, unexpected={len(unexpected)}. "
            "Pass --model-backbone official_zipenhancer or the correct backbone for this checkpoint."
        )
    model.eval()
    return model, {"ckpt_path": ckpt_path, "backbone": backbone, "missing": len(missing), "unexpected": len(unexpected)}


@torch.no_grad()
def enhance(model, noisy: np.ndarray, device: torch.device, sr: int, use_ola: bool = True, ola_core_sec: float = 2.0, ola_context_sec: float = 0.3, use_model_phase: bool = True) -> np.ndarray:
    if use_ola:
        return enhance_wav_overlap_add(
            model=model,
            wav_1d=noisy,
            device=device,
            sr=int(sr),
            core_sec=float(ola_core_sec),
            context_sec=float(ola_context_sec),
            use_model_phase=bool(use_model_phase),
            peak_norm=False,
        ).astype(np.float32, copy=False)
    raise ValueError("Direct inference is intentionally disabled for matched evaluation; use OLA.")


def compute_metrics(clean: np.ndarray, estimate: np.ndarray, sr: int, compute_stoi: bool = True, compute_pesq: bool = True) -> Dict[str, Any]:
    clean, estimate = trim_to_common(clean, estimate)
    row: Dict[str, Any] = {"sisdr": float(si_sdr_db(clean, estimate))}
    row["stoi"] = try_stoi(clean, estimate, sr) if compute_stoi else None
    row["pesq"] = try_pesq(clean, estimate, sr) if compute_pesq else None
    return row
