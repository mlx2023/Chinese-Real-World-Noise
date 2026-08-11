from __future__ import annotations

import numpy as np
from typing import Optional


def si_sdr_db(clean: np.ndarray, est: np.ndarray, eps: float = 1e-12) -> float:
    clean = clean.astype(np.float64)
    est = est.astype(np.float64)
    n = min(clean.shape[0], est.shape[0])
    clean = clean[:n]
    est = est[:n]

    clean = clean - np.mean(clean)
    est = est - np.mean(est)

    denom = float(np.dot(est, est)) + eps
    alpha = float(np.dot(clean, est) / denom)

    s_target = alpha * est
    e_noise = clean - s_target

    p_target = float(np.mean(s_target**2))
    p_noise = float(np.mean(e_noise**2))

    return 10.0 * np.log10((p_target + eps) / (p_noise + eps))


def try_stoi(clean: np.ndarray, est: np.ndarray, sr: int) -> Optional[float]:
    try:
        from pystoi.stoi import stoi

        return float(stoi(clean, est, sr, extended=False))
    except Exception:
        return None


def try_pesq(clean: np.ndarray, est: np.ndarray, sr: int) -> Optional[float]:
    try:
        from pesq import pesq

        if sr == 16000:
            mode = "wb"
        else:
            mode = "nb"
        return float(pesq(sr, clean, est, mode))
    except Exception:
        return None
