from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    import soundfile as sf  # type: ignore
except Exception:  # pragma: no cover
    sf = None

try:
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None

# Note: torch-dependent imports are intentionally delayed to runtime so that
# plotting-only commands (e.g., plot_bins) can run in minimal environments.


def _extract_fileid(name: str) -> str:
    m = re.search(r"fileid_(\d+)", name, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot extract fileid from filename: {name}")
    return m.group(1)


def _list_wavs(folder: str) -> List[str]:
    return sorted([f for f in os.listdir(folder) if f.lower().endswith(".wav")])


def _build_id_map(files: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for f in files:
        fid = _extract_fileid(f)
        if fid in out:
            raise ValueError(f"Duplicate fileid={fid}: {out[fid]} vs {f}")
        out[fid] = f
    return out


def _read_wav(path: str, expected_sr: int) -> np.ndarray:
    if sf is None:
        raise ModuleNotFoundError("soundfile is required for reading wav files. Please install 'soundfile'.")
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = np.mean(wav, axis=1)
    if sr != expected_sr:
        raise ValueError(f"Expected {expected_sr}Hz, got {sr} for {path}")
    wav = np.asarray(wav, dtype=np.float32)
    wav = np.nan_to_num(wav)
    wav = np.clip(wav, -1.0, 1.0)
    return wav


def _trim_pairwise(*waves: np.ndarray) -> List[np.ndarray]:
    if not waves:
        return []
    min_len = min(int(w.shape[0]) for w in waves)
    return [w[:min_len] for w in waves]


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


def _load_model_state_dict(ckpt_path: str, device) -> dict:
    obj = torch.load(ckpt_path, map_location=device)
    sd = _find_state_dict(obj)
    if sd is None:
        raise TypeError(f"Unrecognized checkpoint structure: {type(obj)}")
    return sd


def _guess_backbone_from_state_dict(sd: dict) -> str:
    for k in sd.keys():
        if not isinstance(k, str):
            continue
        kk = k
        for pfx in ["module.", "model."]:
            if kk.startswith(pfx):
                kk = kk[len(pfx) :]
        if kk.startswith("official_model.") or kk.startswith("official_model"):
            return "official_zipenhancer"
        if ".official_model." in kk:
            return "official_zipenhancer"
    return "zipenhancer_like"


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_ckpt(run_dir: str, ckpt: str) -> str:
    if ckpt:
        p = ckpt
        if not os.path.isabs(p):
            p = os.path.join(run_dir, p)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    ckpt_dir = os.path.join(run_dir, "checkpoints")
    for p in [os.path.join(ckpt_dir, "best.pt"), os.path.join(ckpt_dir, "last.pt")]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No checkpoints found under: {ckpt_dir}")


def _build_ours_model(
    run_dir: str,
    ckpt_path: str,
    device,
    override_backbone: str,
    override_cfg: str,
    override_official_ckpt: str,
):
    from train_ans import (  # local import (torch-dependent)
        ZipEnhancerLike,
        _try_build_official_zipenhancer_from_modelscope,
        load_zipenhancer_like_cfg,
    )

    run_args: dict = {}
    args_path = os.path.join(run_dir, "args.json")
    if os.path.exists(args_path):
        try:
            run_args = _load_json(args_path)
        except Exception:
            run_args = {}

    sd = _load_model_state_dict(ckpt_path, device=device)
    backbone = str(override_backbone or run_args.get("model_backbone") or "").strip()
    if (not backbone) or (backbone.lower() == "auto"):
        backbone = _guess_backbone_from_state_dict(sd)

    if backbone == "official_zipenhancer":
        official_ckpt = str(override_official_ckpt or run_args.get("pretrained_ckpt") or "").strip()
        if not official_ckpt:
            official_ckpt = os.path.join(
                os.path.dirname(__file__),
                "model_online",
                "speech_zipenhancer_ans_multiloss_16k_base",
                "pytorch_model.bin",
            )
        model = _try_build_official_zipenhancer_from_modelscope(ckpt_path=official_ckpt)
        model.to(device)
    else:
        cfg_path = str(override_cfg or run_args.get("zipenhancer_like_config") or "").strip()
        if not cfg_path:
            cfg_path = os.path.join(os.path.dirname(__file__), "zipenhancer_like_config.json")
        cfg = load_zipenhancer_like_cfg(cfg_path)
        model = ZipEnhancerLike(cfg).to(device)

    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, backbone


@dataclass
class ReportData:
    set_name: str
    overall: Dict[str, Dict[str, float]]
    bins: Dict[str, Dict[str, float]]


def _parse_markdown_table(lines: List[str], start_idx: int) -> Tuple[List[str], List[List[str]], int]:
    header = [c.strip() for c in lines[start_idx].strip().strip("|").split("|")]
    i = start_idx + 2  # skip separator
    rows: List[List[str]] = []
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            break
        if not s.startswith("|"):
            break
        cols = [c.strip() for c in s.strip().strip("|").split("|")]
        rows.append(cols)
        i += 1
    return header, rows, i


def parse_report_md(path: str) -> ReportData:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]

    set_name = ""
    overall: Dict[str, Dict[str, float]] = {}
    bins: Dict[str, Dict[str, float]] = {}

    # find set name
    for ln in lines:
        if ln.startswith("# "):
            set_name = ln[2:].strip()
            break

    # overall table
    for i, ln in enumerate(lines):
        if ln.strip() == "| Metric | Noisy | Enhanced | Improve |":
            header, rows, _ = _parse_markdown_table(lines, i)
            _ = header
            for r in rows:
                metric = r[0]
                overall[metric] = {
                    "Noisy": float(r[1]),
                    "Enhanced": float(r[2]),
                    "Improve": float(r[3]),
                }
            break

    # bins table
    for i, ln in enumerate(lines):
        if ln.strip() == "| Noisy SI-SDR bin | n | mean improve | std | min | p50 | max |":
            header, rows, _ = _parse_markdown_table(lines, i)
            _ = header
            for r in rows:
                bin_name = r[0]
                bins[bin_name] = {
                    "n": 0.0 if r[1] == "-" else float(r[1]),
                    "mean_improve": np.nan if r[2] == "-" else float(r[2]),
                    "std": np.nan if r[3] == "-" else float(r[3]),
                    "min": np.nan if r[4] == "-" else float(r[4]),
                    "p50": np.nan if r[5] == "-" else float(r[5]),
                    "max": np.nan if r[6] == "-" else float(r[6]),
                }
            break

    return ReportData(set_name=set_name, overall=overall, bins=bins)


def export_bins_data(
    out_path: str,
    val_official_report: str,
    val_ours_report: str,
    test_official_report: str,
    test_ours_report: str,
):
    val_off = parse_report_md(val_official_report)
    val_ours = parse_report_md(val_ours_report)
    tst_off = parse_report_md(test_official_report)
    tst_ours = parse_report_md(test_ours_report)

    data = {
        "val": {"official": val_off.bins, "ours": val_ours.bins},
        "test": {"official": tst_off.bins, "ours": tst_ours.bins},
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def plot_bins_figure(json_path: str, out_png: str, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    def _is_valid_bin(stats: dict) -> bool:
        try:
            n = float(stats.get("n", 0.0))
            m = float(stats.get("mean_improve", np.nan))
        except Exception:
            return False
        return (n > 0.0) and np.isfinite(m)

    # Prefer the intended bins; fall back to any valid bins.
    preferred = ["[0, 5)", ">= 5"]
    any_valid: List[str] = []
    try:
        off_val = data["val"]["official"]
        any_valid = [k for k, v in off_val.items() if _is_valid_bin(v)]
    except Exception:
        any_valid = []

    bins = [b for b in preferred if b in (any_valid or preferred)]
    if not bins:
        bins = any_valid

    x = np.arange(len(bins), dtype=np.float32)
    width = 0.32

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True, dpi=220, constrained_layout=True)

    for ax, split in zip(axes, ["val", "test"]):
        off = data[split]["official"]
        ours = data[split]["ours"]

        off_y = [float(off[b]["mean_improve"]) for b in bins]
        ours_y = [float(ours[b]["mean_improve"]) for b in bins]

        b1 = ax.bar(x - width / 2, off_y, width, label="Official", color="#1f77b4", edgecolor="black", linewidth=0.4)
        b2 = ax.bar(x + width / 2, ours_y, width, label="Ours", color="#ff7f0e", edgecolor="black", linewidth=0.4)

        # value labels
        for bb in list(b1) + list(b2):
            v = float(bb.get_height())
            ax.text(
                float(bb.get_x() + bb.get_width() / 2.0),
                v + 0.02 * (max(off_y + ours_y) - min(off_y + ours_y) + 1e-6),
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

        # Tight y-lims to emphasize improvements
        y_all = np.array(off_y + ours_y, dtype=float)
        ymin = float(np.min(y_all))
        ymax = float(np.max(y_all))
        pad = max(0.3, 0.18 * (ymax - ymin))
        ax.set_ylim(ymin - pad, ymax + pad)

        ax.set_xticks(x)
        ax.set_xticklabels(bins)
        ax.set_title(split.upper())
        ax.set_xlabel("Noisy SI-SDR bin")
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel("Mean SI-SDR improvement")
    axes[0].legend(loc="best")
    fig.suptitle(title)

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _stft_db(wav: np.ndarray, sr: int, n_fft: int = 400, hop: int = 100, win: int = 400, eps: float = 1e-8):
    if torch is None:
        raise ModuleNotFoundError("torch is required for spectrogram/STFT. Please install 'torch'.")
    _ = sr
    x = torch.from_numpy(wav.astype(np.float32, copy=False))
    window = torch.hann_window(win, dtype=x.dtype)
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop,
        win_length=win,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = torch.abs(spec).numpy()
    db = 20.0 * np.log10(np.maximum(mag, eps))
    return db


def plot_spectrogram_triplet(
    out_png: str,
    noisy_wav: np.ndarray,
    official_wav: np.ndarray,
    ours_wav: np.ndarray,
    sr: int,
    title: str,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    noisy_db = _stft_db(noisy_wav, sr)
    off_db = _stft_db(official_wav, sr)
    ours_db = _stft_db(ours_wav, sr)

    vmin = np.percentile(noisy_db, 5)
    vmax = np.percentile(noisy_db, 95)

    # Use a dedicated colorbar axis to avoid overlap / clipping artifacts.
    fig = plt.figure(figsize=(10.2, 6.0), dpi=220, constrained_layout=True)
    gs = fig.add_gridspec(nrows=3, ncols=2, width_ratios=[1.0, 0.035])
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    cax = fig.add_subplot(gs[:, 1])

    im = None
    for ax, db, name in zip(axes, [noisy_db, off_db, ours_db], ["Noisy", "Official", "Ours"]):
        im = ax.imshow(
            db,
            aspect="auto",
            origin="lower",
            vmin=vmin,
            vmax=vmax,
            cmap="magma",
            interpolation="nearest",
        )
        ax.set_ylabel(name)
        ax.set_xlim(0, db.shape[1])
        ax.set_ylim(0, db.shape[0])

    axes[-1].set_xlabel("Frames")
    fig.suptitle(title)
    if im is not None:
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("dB")

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def enhance_official(model, wav: np.ndarray, sr: int, device) -> np.ndarray:
    # official_repro expects float32 wav, returns float32 wav
    import reproduce_official_zipenhancer as official_repro  # local import (torch-dependent)
    _ = sr
    out = official_repro._infer_one(model=model, wav=wav, device=device)
    out = np.asarray(out, dtype=np.float32)
    out = np.nan_to_num(out)
    out = np.clip(out, -1.0, 1.0)
    return out


def enhance_ours(model, wav: np.ndarray, sr: int, device, core_sec: float, context_sec: float) -> np.ndarray:
    if torch is None:
        raise ModuleNotFoundError("torch is required for enhancement inference. Please install 'torch'.")
    from train_ans import enhance_wav_overlap_add  # local import (torch-dependent)
    with torch.no_grad():
        y = enhance_wav_overlap_add(
            model=model,
            wav_1d=wav,
            device=device,
            sr=sr,
            core_sec=core_sec,
            context_sec=context_sec,
        )
    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y)
    y = np.clip(y, -1.0, 1.0)
    return y


def export_spectrogram_example(
    out_dir: str,
    fileid: str,
    clean_dir: str,
    noisy_dir: str,
    clean_wav: str,
    noisy_wav: str,
    ours_run_dir: str,
    ours_ckpt: str,
    official_ckpt: str,
    sr: int,
    max_sec: float,
    core_sec: float,
    context_sec: float,
    device_str: str,
    override_backbone: str,
    override_cfg: str,
    override_official_ckpt_for_ours: str,
):
    if torch is None:
        raise ModuleNotFoundError("torch is required for export_spectrogram. Please install 'torch'.")
    from train_ans import _try_build_official_zipenhancer_from_modelscope  # local import (torch-dependent)
    device = torch.device(device_str)

    if clean_wav and noisy_wav:
        clean_path = clean_wav
        noisy_path = noisy_wav
        fileid = _extract_fileid(os.path.basename(clean_path))
    else:
        clean_map = _build_id_map(_list_wavs(clean_dir))
        noisy_map = _build_id_map(_list_wavs(noisy_dir))
        if fileid not in clean_map or fileid not in noisy_map:
            avail = sorted(clean_map.keys(), key=lambda x: int(x))
            hint = ""
            if avail:
                hint = f" (available fileid range: {avail[0]}..{avail[-1]}, total={len(avail)})"
            raise FileNotFoundError(f"fileid={fileid} not found in clean/noisy dirs{hint}")

        clean_path = os.path.join(clean_dir, clean_map[fileid])
        noisy_path = os.path.join(noisy_dir, noisy_map[fileid])

    clean = _read_wav(clean_path, expected_sr=sr)
    noisy = _read_wav(noisy_path, expected_sr=sr)

    max_len = int(max_sec * sr) if max_sec > 0 else None
    if max_len is not None:
        clean, noisy = _trim_pairwise(clean, noisy)
        clean = clean[:max_len]
        noisy = noisy[:max_len]

    official_model = _try_build_official_zipenhancer_from_modelscope(ckpt_path=official_ckpt)
    official_model.to(device)
    official_model.eval()

    ours_ckpt_path = _resolve_ckpt(ours_run_dir, ours_ckpt)
    ours_model, _ = _build_ours_model(
        run_dir=ours_run_dir,
        ckpt_path=ours_ckpt_path,
        device=device,
        override_backbone=override_backbone,
        override_cfg=override_cfg,
        override_official_ckpt=override_official_ckpt_for_ours,
    )

    off = enhance_official(official_model, noisy, sr=sr, device=device)
    ours = enhance_ours(ours_model, noisy, sr=sr, device=device, core_sec=core_sec, context_sec=context_sec)

    noisy, off, ours = _trim_pairwise(noisy, off, ours)

    os.makedirs(out_dir, exist_ok=True)
    out_png = os.path.join(out_dir, f"spectrogram_fileid_{fileid}.png")
    plot_spectrogram_triplet(
        out_png=out_png,
        noisy_wav=noisy,
        official_wav=off,
        ours_wav=ours,
        sr=sr,
        title=f"Spectrogram comparison (fileid={fileid})",
    )

    out_json = os.path.join(out_dir, f"spectrogram_fileid_{fileid}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fileid": fileid,
                "clean_path": clean_path,
                "noisy_path": noisy_path,
                "sr": sr,
                "max_sec": max_sec,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_bins = sub.add_parser("export_bins")
    p_bins.add_argument("--val_official_report", required=True)
    p_bins.add_argument("--val_ours_report", required=True)
    p_bins.add_argument("--test_official_report", required=True)
    p_bins.add_argument("--test_ours_report", required=True)
    p_bins.add_argument("--out_json", required=True)

    p_bins_plot = sub.add_parser("plot_bins")
    p_bins_plot.add_argument("--in_json", required=True)
    p_bins_plot.add_argument("--out_png", required=True)
    p_bins_plot.add_argument("--title", default="SI-SDR improvement by noisy SI-SDR bins")

    p_spec = sub.add_parser("export_spectrogram")
    p_spec.add_argument("--out_dir", required=True)
    p_spec.add_argument("--fileid", default="")
    p_spec.add_argument("--clean_dir", default="")
    p_spec.add_argument("--noisy_dir", default="")
    p_spec.add_argument("--clean_wav", default="")
    p_spec.add_argument("--noisy_wav", default="")
    p_spec.add_argument("--ours_run_dir", required=True)
    p_spec.add_argument("--ours_ckpt", default="")
    p_spec.add_argument(
        "--official_ckpt",
        default=os.path.join(
            os.path.dirname(__file__),
            "model_online",
            "speech_zipenhancer_ans_multiloss_16k_base",
            "pytorch_model.bin",
        ),
    )
    p_spec.add_argument("--sr", type=int, default=16000)
    p_spec.add_argument("--max_sec", type=float, default=4.0)
    p_spec.add_argument("--core_sec", type=float, default=2.0)
    p_spec.add_argument("--context_sec", type=float, default=0.3)
    p_spec.add_argument("--device", default="cpu")
    p_spec.add_argument("--override_backbone", default="")
    p_spec.add_argument("--override_cfg", default="")
    p_spec.add_argument("--override_official_ckpt_for_ours", default="")

    return p


def main():
    args = build_argparser().parse_args()

    if args.cmd == "export_bins":
        export_bins_data(
            out_path=args.out_json,
            val_official_report=args.val_official_report,
            val_ours_report=args.val_ours_report,
            test_official_report=args.test_official_report,
            test_ours_report=args.test_ours_report,
        )
        return

    if args.cmd == "plot_bins":
        plot_bins_figure(json_path=args.in_json, out_png=args.out_png, title=args.title)
        return

    if args.cmd == "export_spectrogram":
        export_spectrogram_example(
            out_dir=args.out_dir,
            fileid=str(args.fileid),
            clean_dir=str(args.clean_dir),
            noisy_dir=str(args.noisy_dir),
            clean_wav=str(args.clean_wav),
            noisy_wav=str(args.noisy_wav),
            ours_run_dir=args.ours_run_dir,
            ours_ckpt=str(args.ours_ckpt),
            official_ckpt=str(args.official_ckpt),
            sr=int(args.sr),
            max_sec=float(args.max_sec),
            core_sec=float(args.core_sec),
            context_sec=float(args.context_sec),
            device_str=str(args.device),
            override_backbone=str(args.override_backbone),
            override_cfg=str(args.override_cfg),
            override_official_ckpt_for_ours=str(args.override_official_ckpt_for_ours),
        )
        return

    raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()
