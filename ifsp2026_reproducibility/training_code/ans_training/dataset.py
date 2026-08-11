import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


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


def resolve_pairs(clean_dir: str, noisy_dir: str) -> List[Tuple[str, str, str]]:
    clean_files = _list_wavs(clean_dir)
    noisy_files = _list_wavs(noisy_dir)

    clean_map = _build_id_map(clean_files)
    noisy_map = _build_id_map(noisy_files)

    clean_ids = set(clean_map.keys())
    noisy_ids = set(noisy_map.keys())
    if clean_ids != noisy_ids:
        raise ValueError("clean/noisy fileid sets mismatch")

    ids = sorted(list(clean_ids), key=lambda x: int(x))
    pairs = []
    for fid in ids:
        pairs.append(
            (
                fid,
                os.path.join(clean_dir, clean_map[fid]),
                os.path.join(noisy_dir, noisy_map[fid]),
            )
        )
    return pairs


@dataclass
class DnsSample:
    fileid: str
    noisy_wav: torch.Tensor
    clean_wav: torch.Tensor
    length: int


class DnsMagPhaDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str,
        sample_rate: int = 16000,
        min_sec: float = 2.0,
        max_sec: float = 10.0,
        seed: int = 0,
        cache_dir: Optional[str] = None,
    ):
        self.sample_rate = sample_rate
        self.min_len = int(round(min_sec * sample_rate))
        self.max_len = int(round(max_sec * sample_rate))
        self.rng = random.Random(seed)

        clean_dir = os.path.join(root_dir, "clean")
        noisy_dir = os.path.join(root_dir, "noisy")
        if not os.path.isdir(clean_dir) or not os.path.isdir(noisy_dir):
            raise FileNotFoundError(f"Expect clean/ and noisy/ under: {root_dir}")

        self.pairs = resolve_pairs(clean_dir, noisy_dir)
        self.split = split
        self.cache_dir = cache_dir

        self._cache_clean_dir = None
        self._cache_noisy_dir = None
        if cache_dir is not None:
            self._cache_clean_dir = os.path.join(cache_dir, "clean")
            self._cache_noisy_dir = os.path.join(cache_dir, "noisy")

    def __len__(self):
        return len(self.pairs)

    def _read_wav(self, path: str) -> torch.Tensor:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = np.mean(wav, axis=1)
        if sr != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate}Hz, got {sr} for {path}")
        wav = np.asarray(wav, dtype=np.float32)
        wav = np.clip(wav, -1.0, 1.0)
        return torch.from_numpy(wav)

    def _read_cached(self, npy_path: str) -> torch.Tensor:
        wav = np.load(npy_path)
        if wav.ndim != 1:
            raise ValueError(f"Cached wav must be 1-D float32 array: {npy_path}")
        wav = wav.astype(np.float32, copy=False)
        wav = np.clip(wav, -1.0, 1.0)
        return torch.from_numpy(wav)

    def _load_wav_pair(self, fileid: str, clean_path: str, noisy_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cache_clean_dir is not None and self._cache_noisy_dir is not None:
            c_npy = os.path.join(self._cache_clean_dir, f"fileid_{fileid}.npy")
            n_npy = os.path.join(self._cache_noisy_dir, f"fileid_{fileid}.npy")
            if os.path.exists(c_npy) and os.path.exists(n_npy):
                return self._read_cached(c_npy), self._read_cached(n_npy)
        return self._read_wav(clean_path), self._read_wav(noisy_path)

    def _random_crop(self, clean: torch.Tensor, noisy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = min(clean.numel(), noisy.numel())
        clean = clean[:n]
        noisy = noisy[:n]

        if self.min_len <= 0 or self.max_len <= 0:
            return clean, noisy

        max_len = min(self.max_len, n)
        min_len = min(self.min_len, max_len)
        seg_len = self.rng.randint(min_len, max_len)

        if n == seg_len:
            start = 0
        else:
            start = self.rng.randint(0, n - seg_len)

        return clean[start : start + seg_len], noisy[start : start + seg_len]

    def __getitem__(self, idx: int) -> DnsSample:
        fileid, clean_path, noisy_path = self.pairs[idx]
        clean_wav, noisy_wav = self._load_wav_pair(fileid, clean_path, noisy_path)

        clean_wav, noisy_wav = self._random_crop(clean_wav, noisy_wav)

        length = int(min(clean_wav.numel(), noisy_wav.numel()))
        return DnsSample(
            fileid=fileid,
            noisy_wav=noisy_wav,
            clean_wav=clean_wav,
            length=length,
        )


def collate_dns(batch: List[DnsSample]):
    fileids = [b.fileid for b in batch]

    lengths = torch.tensor([b.length for b in batch], dtype=torch.long)

    def pad_1d(x_list: List[torch.Tensor]) -> torch.Tensor:
        t_max = max([x.numel() for x in x_list])
        out = torch.zeros(len(x_list), t_max, dtype=x_list[0].dtype)
        for i, x in enumerate(x_list):
            t = x.numel()
            out[i, :t] = x
        return out

    noisy_wav = pad_1d([b.noisy_wav for b in batch])
    clean_wav = pad_1d([b.clean_wav for b in batch])

    return {
        "fileid": fileids,
        "noisy_wav": noisy_wav,
        "clean_wav": clean_wav,
        "lengths": lengths,
    }
