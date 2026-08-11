import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _wrap_phase(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


class DepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class DualPathTFBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        ff_dim: int,
        cnn_kernel: int,
        t_down: int,
        f_down: int,
    ):
        super().__init__()
        self.t_down = t_down
        self.f_down = f_down

        self.ln_f = nn.LayerNorm(channels)
        self.ln_t = nn.LayerNorm(channels)
        self.mha_f = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.mha_t = nn.MultiheadAttention(channels, num_heads, batch_first=True)

        self.ff = nn.Sequential(
            nn.Linear(channels, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, channels),
        )

        self.cnn_f = DepthwiseConv1d(channels, cnn_kernel)
        self.cnn_t = DepthwiseConv1d(channels, cnn_kernel)

    def _maybe_down(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        b, c, f, t = x.shape
        size = (f, t)
        if self.f_down > 1 or self.t_down > 1:
            x = F.avg_pool2d(x, kernel_size=(self.f_down, self.t_down), stride=(self.f_down, self.t_down))
        return x, size

    def _maybe_up(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if x.shape[-2] != size[0] or x.shape[-1] != size[1]:
            x = F.interpolate(x, size=size, mode="nearest")
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        x, size = self._maybe_down(x)

        b, c, f, t = x.shape

        xf = x.permute(0, 3, 2, 1).contiguous().view(b * t, f, c)
        xf = self.ln_f(xf)
        xf2, _ = self.mha_f(xf, xf, xf, need_weights=False)
        xf = xf + xf2
        xf = xf + self.ff(xf)
        xf_cnn = self.cnn_f(xf.transpose(1, 2)).transpose(1, 2)
        xf = xf + xf_cnn
        x = xf.view(b, t, f, c).permute(0, 3, 2, 1).contiguous()

        xt = x.permute(0, 2, 3, 1).contiguous().view(b * f, t, c)
        xt = self.ln_t(xt)
        xt2, _ = self.mha_t(xt, xt, xt, need_weights=False)
        xt = xt + xt2
        xt = xt + self.ff(xt)
        xt_cnn = self.cnn_t(xt.transpose(1, 2)).transpose(1, 2)
        xt = xt + xt_cnn
        x = xt.view(b, f, t, c).permute(0, 3, 1, 2).contiguous()

        x = self._maybe_up(x, size)
        return x + x_in


@dataclass
class ZipEnhancerConfig:
    dense_channel: int = 64
    num_tsconformers: int = 4
    num_encoder_layers: List[int] = None
    downsampling_factor: List[int] = None
    f_downsampling_factor: List[int] = None
    num_heads: int = 4
    feedforward_dim: int = 256
    cnn_module_kernel: int = 15


class ZipEnhancerLike(nn.Module):
    def __init__(self, cfg: ZipEnhancerConfig):
        super().__init__()
        if cfg.num_encoder_layers is None:
            cfg.num_encoder_layers = [1, 1, 1, 1]
        if cfg.downsampling_factor is None:
            cfg.downsampling_factor = [1, 2, 2, 1]
        if cfg.f_downsampling_factor is None:
            cfg.f_downsampling_factor = [1, 2, 2, 1]

        c = cfg.dense_channel

        self.enc_mag = nn.Conv2d(1, c, kernel_size=1)
        self.enc_pha = nn.Conv2d(1, c, kernel_size=1)

        blocks = []
        for i in range(cfg.num_tsconformers):
            t_down = cfg.downsampling_factor[i] if i < len(cfg.downsampling_factor) else 1
            f_down = cfg.f_downsampling_factor[i] if i < len(cfg.f_downsampling_factor) else 1
            blocks.append(
                DualPathTFBlock(
                    channels=c,
                    num_heads=cfg.num_heads,
                    ff_dim=cfg.feedforward_dim,
                    cnn_kernel=cfg.cnn_module_kernel,
                    t_down=t_down,
                    f_down=f_down,
                )
            )
        self.blocks = nn.ModuleList(blocks)

        self.dec_mag = nn.Conv2d(c, 1, kernel_size=1)
        self.dec_pha = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, noisy_mag: torch.Tensor, noisy_pha: torch.Tensor, mask: Optional[torch.Tensor] = None):
        if noisy_mag.dim() != 3:
            raise ValueError(f"noisy_mag must be [B,F,T], got {tuple(noisy_mag.shape)}")
        if noisy_pha.dim() != 3:
            raise ValueError(f"noisy_pha must be [B,F,T], got {tuple(noisy_pha.shape)}")

        x_mag = self.enc_mag(noisy_mag.unsqueeze(1))
        x_pha = self.enc_pha(noisy_pha.unsqueeze(1))
        x = x_mag + x_pha

        for blk in self.blocks:
            x = blk(x)

        mag_delta = self.dec_mag(x).squeeze(1)
        pha_delta = self.dec_pha(x).squeeze(1)

        amp_g = torch.relu(noisy_mag + mag_delta)
        pha_g = _wrap_phase(noisy_pha + pha_delta)

        if mask is not None:
            m = mask.unsqueeze(1).to(amp_g.dtype)
            amp_g = amp_g * m
            pha_g = pha_g * m

        return amp_g, pha_g
