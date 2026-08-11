import torch
from typing import Optional


def mag_pha_stft(
    wav: torch.Tensor,
    n_fft: int = 400,
    hop_size: int = 100,
    win_size: int = 400,
    compress_factor: float = 0.3,
    center: bool = True,
):
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if wav.dim() != 2:
        raise ValueError(f"wav must be [B,T] or [T], got {tuple(wav.shape)}")

    window = torch.hann_window(win_size, device=wav.device, dtype=wav.dtype)
    spec = torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=center,
        return_complex=True,
        pad_mode="reflect",
    )
    mag = torch.abs(spec)
    pha = torch.angle(spec)

    if compress_factor is not None:
        mag = torch.pow(mag + 1e-12, compress_factor)

    return mag, pha


def mag_pha_istft(
    mag: torch.Tensor,
    pha: torch.Tensor,
    n_fft: int = 400,
    hop_size: int = 100,
    win_size: int = 400,
    compress_factor: float = 0.3,
    center: bool = True,
    length: Optional[int] = None,
):
    if mag.dim() == 2:
        mag = mag.unsqueeze(0)
    if pha.dim() == 2:
        pha = pha.unsqueeze(0)

    if mag.dim() != 3 or pha.dim() != 3:
        raise ValueError(f"mag/pha must be [B,F,T], got {tuple(mag.shape)} / {tuple(pha.shape)}")

    if compress_factor is not None:
        mag = torch.pow(torch.clamp(mag, min=0.0) + 1e-12, 1.0 / compress_factor)

    # Under AMP/autocast, mag and pha may end up in different dtypes (e.g., mag float32 after pow,
    # pha float16). torch.polar requires matching dtype.
    if pha.device != mag.device:
        pha = pha.to(device=mag.device)
    if pha.dtype != mag.dtype:
        pha = pha.to(dtype=mag.dtype)

    spec = torch.polar(mag, pha)
    window = torch.hann_window(win_size, device=mag.device, dtype=mag.dtype)
    wav = torch.istft(
        spec,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=center,
        length=length,
    )
    return wav
