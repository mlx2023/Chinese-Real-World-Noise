import argparse
import os

import soundfile as sf
from tqdm import tqdm

from experiment_utils import make_group, resolve_dataset, write_csv


FIELDS = [
    "utt_id",
    "clean_path",
    "noisy_path",
    "noise_path",
    "split",
    "snr",
    "noise_scene",
    "noise_source",
    "duration",
    "target_level",
    "seen_status",
    "group",
]


def _duration(path: str) -> str:
    try:
        info = sf.info(path)
        if info.samplerate:
            return f"{float(info.frames) / float(info.samplerate):.6f}"
    except Exception:
        pass
    return ""


def write_one(dataset_dir: str, split: str, seen_status: str, out_csv: str) -> None:
    print(f"Resolving dataset: {dataset_dir}")
    rows = resolve_dataset(dataset_dir)
    base = os.path.abspath(dataset_dir)
    desc = f"metadata_{split or os.path.basename(base)}"
    for r in tqdm(rows, desc=desc, unit="utt", dynamic_ncols=True):
        if split:
            r["split"] = split
        if seen_status:
            r["seen_status"] = seen_status
        if not r.get("duration") and r.get("clean_path"):
            r["duration"] = _duration(str(r.get("clean_path")))
        r["group"] = make_group(r.get("noise_scene"), r.get("snr"))
        for key in ["clean_path", "noisy_path", "noise_path"]:
            val = str(r.get(key, "") or "")
            if val and os.path.isabs(val):
                try:
                    r[key] = os.path.relpath(val, base)
                except Exception:
                    pass
        r.setdefault("noise_source", "")
    write_csv(out_csv, rows, fieldnames=FIELDS)
    print(f"Wrote: {out_csv}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--out_dir", default="")
    p.add_argument("--split", default="")
    p.add_argument("--seen_status", default="")
    p.add_argument("--out_csv", default="")
    args = p.parse_args()

    base_name = os.path.basename(os.path.abspath(args.dataset_dir)).lower()
    if base_name == "dataset" and not args.out_csv:
        out_dir = args.out_dir or args.dataset_dir
        mapping = [
            ("training_set", "train", "train_metadata.csv"),
            ("validation_set", "validation", "val_metadata.csv"),
            ("testing_set", "test", "test_metadata.csv"),
        ]
        for folder, split, out_name in tqdm(mapping, desc="metadata_splits", unit="split", dynamic_ncols=True):
            d = os.path.join(args.dataset_dir, folder)
            if os.path.isdir(d):
                write_one(d, split, args.seen_status or "seen", os.path.join(out_dir, out_name))
        return 0

    split = args.split or base_name.replace("_set", "")
    out = args.out_csv or os.path.join(args.dataset_dir, "metadata.csv")
    write_one(args.dataset_dir, split, args.seen_status, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
