import csv
import json
import os
from typing import Dict, Iterable, List, Sequence

import torch
from torch.utils.data import WeightedRandomSampler


def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _load_failure_groups(path: str) -> set:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return set(str(x) for x in obj.get("failure_groups", []))


def _metadata_by_utt(metadata_csv: str) -> Dict[str, Dict[str, str]]:
    out = {}
    for row in _read_csv(metadata_csv):
        utt_id = str(row.get("utt_id", "")).strip()
        if utt_id:
            out[utt_id] = row
    return out


def build_failure_aware_sampler(
    dataset,
    train_metadata_csv: str,
    failure_groups_json: str,
    failure_ratio: float = 0.5,
    seed: int = 2026,
):
    """Return a WeightedRandomSampler that allocates mass to failure groups.

    The dataset is expected to expose pairs as (fileid, clean_path, noisy_path).
    The total sampling mass is split as failure_ratio vs 1-failure_ratio.
    """
    if not train_metadata_csv or not os.path.exists(train_metadata_csv):
        raise FileNotFoundError(f"train_metadata_csv not found: {train_metadata_csv}")
    if not failure_groups_json or not os.path.exists(failure_groups_json):
        raise FileNotFoundError(f"failure_groups_json not found: {failure_groups_json}")

    failure_groups = _load_failure_groups(failure_groups_json)
    meta = _metadata_by_utt(train_metadata_csv)
    failure_idx: List[int] = []
    normal_idx: List[int] = []

    for i, pair in enumerate(getattr(dataset, "pairs", [])):
        utt_id = str(pair[0])
        group = str(meta.get(utt_id, {}).get("group", ""))
        if group in failure_groups:
            failure_idx.append(i)
        else:
            normal_idx.append(i)

    if not failure_idx:
        raise ValueError("No training samples matched failure_groups; check train_metadata.csv group values.")
    if not normal_idx:
        raise ValueError("No normal training samples left; lower failure group coverage or inspect metadata.")

    fr = min(max(float(failure_ratio), 0.0), 1.0)
    weights = torch.zeros(len(dataset), dtype=torch.double)
    wf = fr / float(len(failure_idx))
    wn = (1.0 - fr) / float(len(normal_idx))
    for i in failure_idx:
        weights[i] = wf
    for i in normal_idx:
        weights[i] = wn

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(weights=weights, num_samples=len(dataset), replacement=True, generator=generator), {
        "num_failure_samples": len(failure_idx),
        "num_normal_samples": len(normal_idx),
        "failure_ratio": fr,
        "num_failure_groups": len(failure_groups),
    }

