import torch
import torch.nn as nn
from typing import Optional

from .audio_tf import mag_pha_istft


class MultiLoss(nn.Module):
    def __init__(
        self,
        lambda_phase: float = 0.2,
        lambda_sisdr: float = 0.25,
        enable_sisdr: bool = True,
        sisdr_zero_mean: bool = True,
        sisdr_eps: float = 1e-8,
    ):
        super().__init__()
        self.lambda_phase = lambda_phase
        self.lambda_sisdr = float(lambda_sisdr)
        self.enable_sisdr = bool(enable_sisdr)
        self.sisdr_zero_mean = bool(sisdr_zero_mean)
        self.sisdr_eps = float(sisdr_eps)
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def _sisdr_db(
        self,
        est_bt: torch.Tensor,
        ref_bt: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if est_bt.dim() != 2 or ref_bt.dim() != 2:
            raise ValueError(f"Expected est/ref as [B,T], got {tuple(est_bt.shape)} / {tuple(ref_bt.shape)}")

        b, t = est_bt.shape
        t2 = int(ref_bt.shape[1])
        if t2 != t:
            m = min(t, t2)
            est_bt = est_bt[:, :m]
            ref_bt = ref_bt[:, :m]
            t = m

        if lengths is not None:
            lengths = lengths.to(device=est_bt.device)
            lengths = torch.clamp(lengths.to(torch.long), min=1, max=t)
            idx = torch.arange(t, device=est_bt.device).unsqueeze(0)
            m = (idx < lengths.unsqueeze(1)).to(est_bt.dtype)
        else:
            m = torch.ones((b, t), device=est_bt.device, dtype=est_bt.dtype)

        if bool(self.sisdr_zero_mean):
            denom = torch.clamp(m.sum(dim=1, keepdim=True), min=1.0)
            est_mean = (est_bt * m).sum(dim=1, keepdim=True) / denom
            ref_mean = (ref_bt * m).sum(dim=1, keepdim=True) / denom
            est_bt = (est_bt - est_mean) * m
            ref_bt = (ref_bt - ref_mean) * m
        else:
            est_bt = est_bt * m
            ref_bt = ref_bt * m

        eps = float(self.sisdr_eps)
        s_energy = torch.clamp((ref_bt**2.0).sum(dim=1), min=eps)
        dot = (est_bt * ref_bt).sum(dim=1)
        proj = (dot / s_energy).unsqueeze(1) * ref_bt
        e_noise = est_bt - proj

        p_target = (proj**2.0).sum(dim=1)
        p_noise = torch.clamp((e_noise**2.0).sum(dim=1), min=eps)

        ratio = (p_target + eps) / (p_noise + eps)
        sisdr = 10.0 * torch.log10(ratio)
        return sisdr

    def forward(
        self,
        amp_g: torch.Tensor,
        pha_g: torch.Tensor,
        clean_mag: torch.Tensor,
        clean_pha: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        clean_wav: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ):
        if mask is not None:
            m = mask.unsqueeze(1).to(amp_g.dtype)
            amp_g = amp_g * m
            pha_g = pha_g * m
            clean_mag = clean_mag * m
            clean_pha = clean_pha * m

        amp_mse = self.mse(amp_g, clean_mag)
        amp_l1 = self.l1(amp_g, clean_mag)
        amp_loss = amp_mse + amp_l1

        phase_loss = (1.0 - torch.cos(pha_g - clean_pha)).mean()

        total = amp_loss + self.lambda_phase * phase_loss

        raw_sisdr_db = None
        sisdr_loss = None
        if bool(self.enable_sisdr) and float(self.lambda_sisdr) > 0.0:
            t_max = int(clean_wav.shape[1]) if clean_wav is not None else None
            enh_wav = mag_pha_istft(amp_g, pha_g, length=t_max)
            if clean_wav is None:
                clean_wav = mag_pha_istft(clean_mag, clean_pha, length=t_max)

            if enh_wav.dim() != 2:
                enh_wav = enh_wav.view(enh_wav.shape[0], -1)
            if clean_wav.dim() != 2:
                clean_wav = clean_wav.view(clean_wav.shape[0], -1)

            mlen = min(int(enh_wav.shape[1]), int(clean_wav.shape[1]))
            enh_wav = enh_wav[:, :mlen]
            clean_wav = clean_wav[:, :mlen]

            sisdr_bt = self._sisdr_db(enh_wav, clean_wav.detach(), lengths=lengths)
            raw_sisdr_db = sisdr_bt.mean()
            sisdr_loss = -raw_sisdr_db
            total = total + float(self.lambda_sisdr) * sisdr_loss

        out = {
            "total": total,
            "amp_loss": amp_loss.detach(),
            "phase_loss": phase_loss.detach(),
        }
        if raw_sisdr_db is not None:
            weighted = float(self.lambda_sisdr) * sisdr_loss
            # Monitoring keys (requested names)
            out["raw_sisdr"] = raw_sisdr_db.detach()
            out["weighted_sisdr"] = weighted.detach()
            # Backward/alias keys
            out["raw_sisdr_db"] = raw_sisdr_db.detach()
            out["sisdr_loss"] = sisdr_loss.detach()
        return out
